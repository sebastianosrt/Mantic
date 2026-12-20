"""The dashboard on ./mantic.sh's screen once the service runs (cli/tui.py): the numbers of the server's GET /metrics,
read once a second - the throughput, where the experts live, the GPUs, the hardware and the recent requests. While the
model loads, a box of its own instead: how far the load is (the engine log's warm-up of the expert tiers), how long.

Adapted from Project Maya's tools/setup_dash.py (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
contributors, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Center, Horizontal, VerticalScroll
from textual.widgets import Static

from cli.tui_bridge import LoadWatch
from cli.tui_look import (ACCENT, ACCENT2, ACCENT_TEXT, DANGER, FAINT, INFO_TEXT, INK, INK_SOFT, MUTED, OK, QUADRANTS,
                          WARN, Card, bar, clock, gradient, mix, title)

# font8x8's digits (public domain, as the logo's letters), for the throughput in big
DIGITS = {"0": (0x3E, 0x63, 0x73, 0x7B, 0x6F, 0x67, 0x3E, 0x00), "1": (0x0C, 0x0E, 0x0C, 0x0C, 0x0C, 0x0C, 0x3F, 0x00),
          "2": (0x1E, 0x33, 0x30, 0x1C, 0x06, 0x33, 0x3F, 0x00), "3": (0x1E, 0x33, 0x30, 0x1C, 0x30, 0x33, 0x1E, 0x00),
          "4": (0x38, 0x3C, 0x36, 0x33, 0x7F, 0x30, 0x78, 0x00), "5": (0x3F, 0x03, 0x1F, 0x30, 0x30, 0x33, 0x1E, 0x00),
          "6": (0x1C, 0x06, 0x03, 0x1F, 0x33, 0x33, 0x1E, 0x00), "7": (0x3F, 0x33, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x00),
          "8": (0x1E, 0x33, 0x33, 0x1E, 0x33, 0x33, 0x1E, 0x00), "9": (0x1E, 0x33, 0x33, 0x3E, 0x30, 0x18, 0x0E, 0x00),
          ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00), "-": (0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00),
          "%": (0x00, 0x63, 0x33, 0x18, 0x0C, 0x66, 0x63, 0x00)}
BLOCKS = "▁▂▃▄▅▆▇█"
# what a token takes beyond the experts the 3090 holds (the engine's STAT lines): the ones the CPU and Radeon lane
# computed from RAM, the reads from the SSD, the experts moved into VRAM
TIERS = (("lane", "CPU / Radeon lane", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
         ("promo", "Promoted", ACCENT, "/tok"))
TIPS = {   # advice under the tiers, said shorter as the box narrows (one line: the longest that fits)
    "disk": ("Many experts are read from the SSD for every token: a larger RAM tier, a smaller quant or a shorter "
             "context makes answers faster.", "Many experts come from the SSD: more RAM or a smaller quant is faster.",
             "Experts come from the SSD: more RAM helps."),
    "lane": ("Most experts run on the CPU and Radeon lane: a smaller context pool leaves the 3090 more room for them.",
             "Most experts run on the lane: a smaller context pool keeps more on the GPU.",
             "Lane-bound: more VRAM for experts helps.")}
FINISH = {"stop": ("Done", OK), "length": ("Max tokens", INK_SOFT), "cancel": ("Stopped", WARN),
          "disconnect": ("Closed", WARN), "error": ("Error", DANGER)}
API = {"openai": "OpenAI", "anthropic": "Anthropic"}


def num(n):
    """A number from /metrics - the engine's INFO facts come as text ("107.8") - else None."""
    try:
        return None if n is None or isinstance(n, bool) else float(n)
    except (TypeError, ValueError):
        return None


def fmt(n, d: int = 0) -> str:
    n = num(n)
    return "–" if n is None else f"{n:,.{d}f}"


def rate_text(mb) -> str:
    """A transfer rate in MB/s (GB/s from 1000)."""
    return "–" if mb is None else f"{mb / 1024:.1f} GB/s" if mb >= 1000 else f"{mb:,.{1 if mb < 10 else 0}f} MB/s"


def kfmt(n) -> str:
    return "–" if n is None else f"{n / 1000:,.{0 if n >= 10000 else 1}f}k" if n >= 1000 else fmt(n)


def ctxfmt(n) -> str:
    return f"{n // 1024}K" if n and n % 1024 == 0 else kfmt(n)


def gb(b, d: int = 1) -> str:                           # binary GB
    return "–" if b is None else fmt(b / 2**30, d)


def big(s: str) -> list:
    """`s` (digits, ".", "-") in font8x8, 2 x 2 pixels to a character; a "." keeps only its own two columns."""
    rows = [""] * 4
    for c in s:
        px = [[DIGITS[c][r] >> b & 1 for b in range(8)] for r in range(8)]
        cells = range(1, 2) if c == "." else range(4)
        for i, r in enumerate(range(0, 8, 2)):
            rows[i] += "".join(QUADRANTS[px[r][2 * x] | px[r][2 * x + 1] << 1 | px[r + 1][2 * x] << 2 |
                                         px[r + 1][2 * x + 1] << 3] for x in cells)
    return rows


def spark(values, width: int, top=None, color: str | None = None) -> Text:
    """A sparkline of the last minute, one character a column (the newest on the right); nothing to draw: a faint
    baseline."""
    v = [0.0 if x is None else float(x) for x in (values or [])]
    if len(v) > width:                                  # (more samples than columns: each column's peak)
        step = len(v) / width
        v = [max(v[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) for i in range(width)]
    hi = max([top or 0.0, *v, 1e-9])
    t = Text(" " * (width - len(v)))
    for i, x in enumerate(v):
        level = min(len(BLOCKS) - 1, int(x / hi * (len(BLOCKS) - 1) + 0.5)) if x > 0 else -1
        t.append(BLOCKS[max(level, 0)], FAINT if level < 0 else color or mix(ACCENT, ACCENT2, i / max(1, len(v) - 1)))
    return t


def prefill_rate(r: dict):
    """A request's prefill: the server's figure, else the tokens it read over its prompt time."""
    if r.get("prefill_tok_s") is not None:
        return r["prefill_tok_s"]
    read = (r.get("prompt_tokens") or 0) - (r.get("reused") or 0)
    return read / (r["prompt_ms"] / 1000) if (r.get("prompt_ms") or 0) > 0 and read > 0 else None


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[:max(0, width - 1)] + "…"


def label(k: str, v, unit: str = "", width: int = 0) -> Text:
    return Text.assemble((f"{k}  ".ljust(width), MUTED), (v if isinstance(v, str) else fmt(v), f"bold {INK}"),
                         (unit if unit == "%" else f" {unit}" if unit else "", MUTED))


def shape(content):
    """What decides a box's height, without drawing it: the lines of a text, the rows of a table, the parts of a group
    (None: not known - the box is laid out)."""
    if isinstance(content, Text):
        return content.plain.count("\n")
    if isinstance(content, Table):
        return ("table", content.row_count)
    if isinstance(content, Group):
        parts = tuple(shape(r) for r in content.renderables)
        return None if None in parts else parts
    return None


def speed(m: dict, width: int):
    """The hero: the decode speed in big (now, else the last request's), the prefill, the last minute, what the model
    is doing, and four headline numbers."""
    live, h, eng, totals = m.get("live") or {}, m.get("history") or {}, m.get("engine") or {}, m.get("totals") or {}
    last = (m.get("requests") or [None])[0]
    tn, state = (m.get("tiers") or {}).get("now"), live.get("state")
    gen, reading = state == "generating", state == "reading"
    rate = live.get("tok_s") if gen else last and last.get("decode_tok_s")
    prefill = live.get("prefill_tok_s_mean") if state != "idle" else last and prefill_rate(last)
    flights = live.get("in_flight") or 0
    side = [Text("tok/s", f"bold {MUTED}"),
            Text("decode · " + (f"{flights} answers at once" if gen and flights > 1 else "writing now" if gen else
                                "reading the prompt" if reading else "last request" if last else
                                "waiting for a request"), MUTED),
            Text.assemble(("prefill ", MUTED), (fmt(prefill), f"bold {INK}"), (" tok/s", MUTED)), Text("")]
    digits = big(fmt(rate, 1).replace(",", "") if rate is not None else "-")
    lines = [Text.assemble(gradient(row, "bold"), "   ", s) for row, s in zip(digits, side)]
    lines.append(spark(h.get("tok_s"), width))
    if state == "reading":
        what = (f"{fmt(live.get('prompt_read'))} / {fmt(live.get('prompt_total'))} prompt tokens"
                if live.get("prompt_total") else f"{fmt(live.get('prompt_tokens'))} prompt tokens")
        badge, tone, frac = "Reading", INFO_TEXT, (live.get("prompt_read") or 0) / max(1, live.get("prompt_total") or 1)
    elif gen:
        phase = live.get("phase") or "writing"
        what = f"{fmt(live.get('generated'))} tokens · {clock(live.get('elapsed_s') or 0)}"
        badge, tone = phase[:1].upper() + phase[1:], ACCENT_TEXT
        frac = (live.get("generated") or 0) / max(1, live.get("max_tokens") or 1)
    else:
        what = f"last answer: {fmt(last.get('output_tokens'))} tokens · {clock(last.get('duration_s') or 0)}" \
            if last else "waiting for a request"
        badge, tone, frac = "Idle", MUTED, 0.0
    if live.get("queued"):
        badge += f" · {live['queued']} queued"
    lines.append(Text.assemble(("● ", tone), (badge, f"bold {tone}"), ("  " + what, MUTED)))
    lines.append(bar(frac, width))
    ms = tn.get("ms_tok") if gen and tn else 1000 / rate if rate else None
    fresh = tn and tn.get("time") and time.time() - tn["time"] <= 30
    hit = tn.get("vram_hit") if fresh else last and last.get("hit_rate")
    used = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0) if state != "idle" else \
        (last.get("prompt_tokens") or 0) + (last.get("output_tokens") or 0) if last else 0
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_row(label("Time per token", fmt(ms, 1), "ms"), label("VRAM hit", fmt(hit and 100 * hit, 1), "%"))
    grid.add_row(label("Context", f"{kfmt(used)} / {ctxfmt(eng.get('max_context'))}"),
                 label("Requests", totals.get("requests")))
    # the prefill calibration the service started with (the screen's first-run step makes it), and its sessions
    cal = eng.get("prefill_calibration")
    if isinstance(cal, dict) or live.get("capacity"):
        said = "–" if not isinstance(cal, dict) else f"{fmt(cal.get('pairs'))} type pairs" if cal.get("accepted") \
            else "not used"
        grid.add_row(label("Peak batch", (last or {}).get("peak_batch"))
                     if eng.get("family") == "nemochonk" else label("Calibration", said),
                     label("Answering", f"{flights} of {live['capacity']}") if live.get("capacity") else Text(""))
    return Group(*lines, grid)


def tiers(m: dict, width: int):
    """Where the experts live (the engine's STAT lines): the bar, how many each tier holds, what a token takes from
    the lane and the SSD - and advice when the numbers call for it."""
    t, eng = m.get("tiers") or {}, m.get("engine") or {}
    n, h = t.get("now"), t.get("history") or {}
    if not n:
        return Text("The engine tells where its experts live while it writes an answer.", f"italic {MUTED}")
    vu, ru = int(n.get("vram_used") or 0), int(n.get("ram_used") or 0)
    total = int(num(eng.get("experts")) or 0) or max(1, vu + ru)
    disk = max(0, total - vu - ru)
    whole = max(total, vu + ru)                         # (never wider than the box)
    cols = [round(width * vu / whole)]
    cols.append(min(width - cols[0], round(width * ru / whole)))
    line = Text.assemble(gradient("█" * cols[0]), ("█" * cols[1], INFO_TEXT), ("█" * max(0, width - sum(cols)), WARN))
    legend = Table.grid(padding=(0, 1))
    for color, what, k, extra in ((ACCENT, "VRAM", vu, f" · {fmt(n.get('vram_gb'), 1)} GB"),
                                  (INFO_TEXT, "Pinned RAM", ru, f" · {fmt(n.get('ram_gb'), 1)} GB"),
                                  (WARN, "SSD only", disk, "")):
        legend.add_row(Text("■", color), Text(what, MUTED), Text(fmt(k), f"bold {INK}"), Text("experts" + extra, MUTED))
    rows = Table.grid(padding=(0, 2))
    for key, name, color, unit in TIERS:
        rows.add_row(Text(name, MUTED), Text.assemble((fmt(n.get(key), 2), f"bold {INK}"), (unit, MUTED)),
                     spark(h.get(key), max(8, width - 34), color=color))
    offered = n.get("spec_offered") or 0
    if offered:
        rows.add_row(Text("Drafts kept", MUTED),
                     Text.assemble((fmt(100 * (n.get("spec_acc") or 0) / offered, 1), f"bold {INK}"), ("%", MUTED)),
                     Text(f"{fmt(n.get('spec_acc'))} of {fmt(offered)} drafted tokens", FAINT))
    stale = time.time() - (n.get("time") or 0) > 30
    tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
        TIPS["lane"] if (n.get("vram_hit") or 1) < 0.3 else ()
    tip = next((t for t in tips if len(t) <= width), tips[-1] if tips else "")   # (one line: the longest that fits)
    return Group(line, legend, Text(""), rows,
                 *([Text(tip, f"italic {INK_SOFT}", no_wrap=True, overflow="ellipsis")] if tip else []))


def tiers_sub(m: dict) -> Text:
    n, eng = (m.get("tiers") or {}).get("now"), m.get("engine") or {}
    if not n:
        return Text("")
    age = time.time() - (n.get("time") or 0)
    return Text(f"last reading {clock(age)} ago" if age > 30 else f"live · {fmt(eng.get('experts'))} routed experts",
                f"italic {FAINT}")


def gpus(m: dict) -> Table:
    """One row a GPU: its load, memory, power, temperature and PCIe link."""
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    cards = hw.get("gpus") or ([{"index": "", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}}]
                               if hw.get("gpu_mem_total") else [])   # (one card: the server sends its gpu_* only)
    names = (st.get("gpu_name") or "").split(" + ")
    names = names if len(names) == len(cards) else [""] * len(cards)
    t = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    # (PCIe, power and VRAM cells are padded to one width: a burst or a third digit must not push the columns about)
    for col, right in (("GPU", False), ("Load", False), ("VRAM", True), ("Power", True), ("Temp", True),
                       ("PCIe", True)):
        t.add_column(col, justify="right" if right else "left", no_wrap=True)
    for i, g in enumerate(cards):
        name = (g.get("name") or names[i]).replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", "")
        util, temp = g.get("util"), g.get("temp")
        gen = g.get("pcie_gen_max") or g.get("pcie_gen")
        rx = g.get("pcie_rx_mb")
        # the Radeon the expert lane computes on is no card: it has no number, its memory is the PC's, no PCIe link
        lane = g.get("role") == "igpu" or bool(g.get("shared_memory"))
        number = "" if g.get("index") in (None, "") else f"{g.get('index')} "
        t.add_row(Text.assemble((number, f"bold {INK}"), (name, MUTED), (" · the expert lane" if lane else "", FAINT)),
                  Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK)),
                  Text.assemble((gb(g.get("mem_used")).rjust(4), INK),
                                (" GB of the RAM" if lane else f" / {gb(g.get('mem_total'), 0)} GB", MUTED)),
                  Text.assemble((fmt(g.get("power")).rjust(3), INK),
                                (f" / {fmt(g.get('power_limit')).rjust(3)} W" if g.get("power_limit") else " W", MUTED)),
                  Text(f"{fmt(temp).rjust(2)} °C", DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
                  Text("–", MUTED) if lane else
                  Text.assemble((f"Gen{gen}" if gen else "–", INK),
                                (f" x{g.get('pcie_width')}" if g.get("pcie_width") else "", MUTED),
                                (f" · {rate_text(rx).rjust(10)}" if rx is not None else "", MUTED)))
    if not cards:
        t.add_row(Text("no GPU readings (nvidia-smi / NVML did not answer)", MUTED), "", "", "", "", "")
    return t


def hardware(m: dict, width: int) -> Table:
    """The hardware tiles: the GPU (load, memory, temperature, power, PCIe), then the CPU, RAM and disk - each with
    its last minute."""
    hw, st, h, eng = (m.get(k) or {} for k in ("hardware", "hardware_static", "history", "engine"))
    n = sum(1 for g in hw.get("gpus") or [] if g.get("role") != "igpu")   # (the cards: not the lane's Radeon)
    slots = num(eng.get("vram_slots")) or num(eng.get("expert_slots"))
    tiles = [("GPU load", fmt(hw.get("gpu_util")), "%", f"mean of {n} cards" if n > 1 else "", h.get("gpu_util"), 100),
             ("VRAM", gb(hw.get("gpu_mem_used")), f"/ {gb(hw.get('gpu_mem_total'), 0)} GB",
              f"{fmt(slots)} expert slots" if slots else "", h.get("gpu_mem_used"), hw.get("gpu_mem_total")),
             ("Temperature", fmt(hw.get("gpu_temp")), "°C", "the hottest card" if n > 1 else "", h.get("gpu_temp"), 90),
             ("Power", fmt(hw.get("gpu_power")), "W", f"of {fmt(hw.get('gpu_power_limit'))} W" if
              hw.get("gpu_power_limit") else "", h.get("gpu_power"), hw.get("gpu_power_limit")),
             ("PCIe", f"Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen') or '?'}",
              f"x{hw.get('gpu_pcie_width')}" if hw.get("gpu_pcie_width") else "",
              f"to GPU {rate_text(hw.get('gpu_pcie_rx_mb'))}", h.get("gpu_pcie_rx_mb"), None),
             ("CPU", fmt(hw.get("cpu")), "%", f"{st.get('cores')} cores · {st.get('threads')} threads"
              if st.get("threads") else "", h.get("cpu"), 100),
             ("CPU temp", fmt(hw.get("cpu_temp")), "°C", "the hottest sensor" if hw.get("cpu_temp") is not None
              else "no CPU sensor", h.get("cpu_temp"), 100),
             ("RAM", gb(hw.get("ram_used")), f"/ {gb(hw.get('ram_total'), 0)} GB",
              f"{fmt(eng.get('ram_gb'), 1)} GB pinned for experts" if num(eng.get("ram_gb")) else "", h.get("ram_used"),
              hw.get("ram_total")),
             ("Disk read", rate_text(hw.get("disk_read_mb")), "", f"write {fmt(hw.get('disk_write_mb'), 1)} MB/s"
              if hw.get("disk_write_mb") is not None else "", h.get("disk_read_mb"), None)]
    per_row = 4 if width >= 96 else 2
    cell = max(10, width // per_row - 3)
    grid = Table.grid(expand=True, padding=(0, 3))
    for _ in range(per_row):
        grid.add_column(ratio=1)
    cells = [Text("\n").join([Text(k, MUTED), label("", v, u)[2:], Text(clip(sub or " ", cell), FAINT),
                              spark(hist, cell, top)]) for k, v, u, sub, hist, top in tiles]
    for i in range(0, len(cells), per_row):
        grid.add_row(*cells[i:i + per_row])
        if i + per_row < len(cells):
            grid.add_row(*([Text("")] * per_row))
    return grid


def requests(m: dict, width: int, rows: int = 8):
    """The last requests, the newest first, and the totals since the start."""
    reqs, t = m.get("requests") or [], m.get("totals") or {}
    if not reqs:
        return Text("No requests yet: they show here as the API's clients send them.", MUTED)
    table = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    wide = width >= 90
    for col in ("Time", "Status", *(("API",) if wide else ()), "Prompt", *(("Reused",) if wide else ()), "Prefill",
                "Output", "Decode", "VRAM hit", "Duration"):
        table.add_column(col, justify="left" if col in ("Time", "Status", "API") else "right", no_wrap=True)
    for r in reqs[:rows]:
        status, tone = FINISH.get(r.get("finish"), (r.get("finish") or "–", INK))
        pre = prefill_rate(r)
        hit = r.get("hit_rate")
        table.add_row(Text(datetime.fromtimestamp(r.get("time") or 0).strftime("%H:%M:%S"), MUTED), Text(status, tone),
                      *((Text(API.get(r.get("api"), r.get("api") or ""), MUTED),) if wide else ()),
                      fmt(r.get("prompt_tokens")), *((fmt(r.get("reused")),) if wide else ()), fmt(pre),
                      fmt(r.get("output_tokens")), Text(fmt(r.get("decode_tok_s"), 1), f"bold {INK}"),
                      "–" if hit is None else f"{100 * hit:.1f}%", f"{fmt(r.get('duration_s'), 1)} s")
    out = [table]
    if t.get("requests"):
        read = (t.get("prompt_tokens") or 0) - (t.get("reused") or 0)
        p = f" at {fmt(read / (t['prompt_ms'] / 1000))} tok/s" if t.get("prompt_ms") and read > 0 else ""
        intervals = t.get("decoded_intervals", t.get("output_tokens"))  # older servers timed all outputs
        o = f" at {fmt(intervals / (t['decode_ms'] / 1000), 1)} tok/s" if intervals and t.get("decode_ms") else ""
        since = datetime.fromtimestamp(t.get("since") or 0).strftime("%a %H:%M")
        out.append(Text(f"Since {since}: {fmt(t['requests'])} requests · {fmt(read)} prompt tokens read{p} "
                        f"({fmt(t.get('reused'))} reused) · {fmt(t.get('output_tokens'))} written{o}", MUTED))
    return Group(*out)


def banners(m: dict, fails: int) -> Text:
    """What goes above everything: a reload, a hot GPU, a server that stopped answering."""
    out = []
    rl = m.get("reload") or {}
    if rl.get("state") in ("waiting", "running"):
        out.append((f"Reloading the model with a {ctxfmt(rl.get('to'))} context: requests wait until it is back.",
                    INFO_TEXT))
    hw = m.get("hardware") or {}
    for g in hw.get("gpus") or ([{"index": 0, "temp": hw.get("gpu_temp")}] if hw.get("gpu_temp") is not None else []):
        if (g.get("temp") or 0) >= 87:
            out.append((f"GPU {g.get('index')} is at {fmt(g['temp'])} °C: it may slow itself down to cool off.", WARN))
    if (hw.get("cpu_temp") or 0) >= 95:
        out.append((f"The CPU is at {fmt(hw['cpu_temp'])} °C: it may slow itself down to cool off.", WARN))
    if fails >= 3:
        out.append(("The server does not answer: these numbers are from before.", DANGER))
    return Text("\n").join(Text.assemble(("! ", f"bold {tone}"), (msg, tone)) for msg, tone in out)


def loading(w: LoadWatch, width: int):
    """The box while the model loads: the share in big, what the engine does now, the time, and the GPU's part."""
    frac, took = w.fraction(), time.monotonic() - w.t0
    n, parts = len(w.gpus), w.parts

    def gpu(k):
        return f"GPU {w.gpus[k]}" if k < n else f"part {k + 1}"
    now = [k for k in sorted(parts) if parts[k][0] < parts[k][1]]   # (the GPU warming now; before it starts: the next)
    if not parts:
        what = "reading the model's weights"
    elif len(parts) >= n and not now:
        what = "the engine's last checks - almost ready"
    else:
        k = now[-1] if now else max(parts) + 1
        what = f"warming the experts on {gpu(k)}" + (f" (part {k + 1} of {n})" if n > 1 else "")
    left = f" · about {clock(took * (1 - frac) / frac)} left" if frac and 0.03 < frac < 1 and took > 10 else ""
    if w.blocks:
        done, total = w.blocks
        return Group(Text(f"NemoChonk Nano · {done} of {total} blocks loaded", f"bold {INK}"),
                     bar(frac, width), Text(f"{clock(took)} so far{left}", MUTED))
    warm, (total, known) = sum(done for done, _ in parts.values()), w.total()
    of = f"{fmt(total, 1)}" if known else f"about {fmt(total)}"
    side = [Text(f"{fmt(warm, 1)} of {of} GB of experts warm" if total else "Starting the engine",
                 f"bold {INK}"), Text(what[:1].upper() + what[1:], INK_SOFT),
            Text(f"{clock(took)} so far{left}", MUTED), Text("")]
    if frac is None:                                    # (no engine log: the time only)
        return Group(*side[:3])
    lines = [Text.assemble(gradient(row, "bold"), "    ", s) for row, s in zip(big(f"{round(frac * 100)}%"), side)]
    rows = Table.grid(padding=(0, 2))
    for k in range(max(n, len(parts))):
        done, whole = parts.get(k, (0.0, 0.0))
        state = Text("waiting", FAINT) if k not in parts else \
            Text.assemble(("✓ ", OK), (f"{fmt(whole, 1)} GB", INK)) if done >= whole else \
            Text(f"{fmt(done, 1)} of {fmt(whole, 1)} GB", INK)
        rows.add_row(Text(gpu(k), INK if k in parts else MUTED), bar(done / whole if whole else 0.0, 24), state)
    return Group(*lines, Text(""), bar(frac, width), Text(""), rows, Text(""),
                 Text("The engine reads the experts into RAM and VRAM: the PC can be slow until the model is ready.",
                      f"italic {MUTED}"))


class Dashboard(VerticalScroll):
    """The boxes above, filled from GET /metrics once a second while they show."""

    SCOPED_CSS = False                                  # (.narrow is the screen's: the top boxes stack on 80 columns)
    DEFAULT_CSS = """
    Dashboard { height: 1fr; scrollbar-size-vertical: 1; scrollbar-color: $mantic-edge;
                scrollbar-background: $background; }
    Dashboard Static { height: auto; }
    #dash-banner { margin-bottom: 1; }
    #dash-load { width: 90; max-width: 100%; border: solid $mantic-line; padding: 1 2; margin-bottom: 1;
                 border-title-align: center; }
    #dash-card { width: 76; max-width: 100%; height: auto; border: solid $mantic-line; padding: 0 1; margin-bottom: 1; }
    #dash-row { height: auto; }
    #dash-speed, #dash-tiers, #dash-gpus, #dash-hw, #dash-reqs { border: solid $mantic-line; padding: 0 1;
                 margin-bottom: 1; border-title-align: center; border-subtitle-align: right; }
    #dash-speed, #dash-tiers { width: 1fr; }
    #dash-speed { margin-right: 1; }
    .narrow #dash-row { layout: vertical; }
    .narrow #dash-speed { margin-right: 0; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="dash-banner")
        with Center():
            yield Card(id="dash-card")
        with Center():
            yield Static(id="dash-load")
        with Horizontal(id="dash-row"):
            yield Static(id="dash-speed")
            yield Static(id="dash-tiers")
        yield Static(id="dash-gpus")
        yield Static(id="dash-hw")
        yield Static(id="dash-reqs")

    def on_mount(self) -> None:
        self.metrics, self.fails, self.drawn, self.load = None, 0, None, LoadWatch(None, [])
        self.following = 0                              # the service being read (a new one: the reader before ends)
        self.noted = None                               # the banner's notes as drawn
        self.shapes, self.puts = {}, {}                 # each box's shape as drawn (put), and how often it was drawn
        for box, name in (("load", "Loading the model"), ("speed", "Throughput"), ("tiers", "Where the experts live"),
                          ("gpus", "GPUs"), ("hw", "Hardware"), ("reqs", "Recent requests")):
            self.query_one(f"#dash-{box}").border_title = title(name)
        self.query_one("#dash-banner").display = False
        self.set_interval(1.0, self.draw)

    def follow(self, url: str, key: str = "", log=None, gpus=(), vram=None) -> None:
        """GET /metrics once a second from now on, in a thread: the screen never waits for the server.  log, gpus, vram:
        the engine log, the start's GPUs and their VRAM, for the loading box (LoadWatch)."""
        self.load = LoadWatch(log, gpus, vram)
        self.metrics, self.fails, self.drawn = None, 0, None
        self.following += 1
        mine = self.following

        def poll():
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
            while self.following == mine:
                try:
                    with urllib.request.urlopen(req, timeout=3) as r:
                        got = json.loads(r.read())
                    if self.following == mine:
                        self.metrics, self.fails = got, 0
                except (OSError, ValueError):
                    self.fails += 1
                time.sleep(1)
        threading.Thread(target=poll, name="dashboard", daemon=True).start()

    def unfollow(self) -> None:
        """The service ended: its reader ends, its numbers go."""
        self.following += 1
        self.metrics, self.drawn = None, None

    def draw(self) -> None:
        if not self.display:
            return
        starting = (getattr(self.app, "serving", None) or {}).get("state") != "ready"   # (no numbers before it is)
        for box in ("#dash-row", "#dash-gpus", "#dash-hw", "#dash-reqs"):
            self.query_one(box).display = not starting
        self.query_one("#dash-load").display = starting
        if starting:
            self.load.read()
            self.query_one("#dash-banner").display = False
            width = min(84, self.size.width - 12)
            self.query_one("#dash-load", Static).update(loading(self.load, width))
            return
        m = self.metrics
        if m is None or (m is self.drawn and self.fails < 3):
            return
        self.drawn = m
        try:
            self.fill(m)
        except Exception as e:                         # noqa: BLE001 - numbers it cannot show never stop the screen
            self.noted = None
            self.query_one("#dash-banner", Static).update(Text(f"! the dashboard could not show these numbers ({e})",
                                                               DANGER))
            self.query_one("#dash-banner").display = True

    def fill(self, m: dict) -> None:
        half = (self.size.width - 1) // (1 if self.screen.has_class("narrow") else 2) - 4
        full = self.size.width - 5
        note = banners(m, self.fails)
        if note != self.noted:                          # (the same notes, or none, every second: nothing to lay out)
            self.noted = note
            self.query_one("#dash-banner", Static).update(note)
            self.query_one("#dash-banner").display = bool(note.plain)
        self.put("#dash-speed", speed(m, half))
        self.put("#dash-tiers", tiers(m, half))
        self.query_one("#dash-tiers").border_subtitle = tiers_sub(m)
        self.put("#dash-gpus", gpus(m))
        self.put("#dash-hw", hardware(m, full))
        self.put("#dash-reqs", requests(m, full))

    def put(self, box: str, content) -> None:
        """A box's new numbers.  The screen is laid out again only when the box's shape changed (the lines of its text,
        the rows of its table, its width): a new reading of the same boxes - once a second, all day - only draws them.
        Every tenth reading is laid out all the same, so a line that wrapped differently never stays wrong for long."""
        w = self.query_one(box, Static)
        key = (shape(content), w.content_size.width)
        n = self.puts.get(box, 0) + 1
        self.puts[box] = n
        same = key[0] is not None and self.shapes.get(box) == key and n % 10 != 0
        self.shapes[box] = key
        w.update(content, layout=not same)
