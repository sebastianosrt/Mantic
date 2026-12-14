"""How ./mantic.sh's screen (cli/tui.py) looks: the palette, the logo, the pieces of text the screen draws, its layout,
the stop question, the text question and the output box. Nothing here runs a command or waits for one.

Adapted from Project Maya's tools/setup_look.py (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
contributors, Copyright (c) 2026 Niko1221 and the Strata contributors): binsider's layout
(github.com/orhun/binsider) in Maya's dashboard colours.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.suggester import Suggester
from textual.theme import Theme
from textual.widgets import Input, OptionList, RichLog, Static

STEP_LINE = re.compile(r"=== Step (\d+): (.*) ===$")   # (Bridge.step's line)
BG, SURFACE3, LINE, EDGE = "#090a14", "#1e2240", "#252a4a", "#3d4373"
INK, INK_SOFT, MUTED, FAINT = "#eceefe", "#c3c7e6", "#8a8fb4", "#555b88"
ACCENT, ACCENT2, ACCENT_TEXT, INFO_TEXT = "#8b7cff", "#38bdf8", "#b4aaff", "#7dd3fc"
OK, OK_TEXT, WARN, DANGER, TINT = "#34d399", "#6ee7b7", "#fbbf24", "#fb7185", "#1d1b37"
THEME = Theme(name="mantic", primary=ACCENT, secondary=ACCENT2, accent=ACCENT, foreground=INK, background=BG,
              surface="#11132a", panel="#171a34", success=OK, warning=WARN, error=DANGER, dark=True)
# "mantic." in font8x8 (public domain: the IBM PC BIOS font), 2 x 2 of its pixels to a character cell
FONT = {"m": (0x00, 0x00, 0x33, 0x7F, 0x7F, 0x6B, 0x63, 0x00), "a": (0x00, 0x00, 0x1E, 0x30, 0x3E, 0x33, 0x6E, 0x00),
        "n": (0x00, 0x00, 0x1F, 0x33, 0x33, 0x33, 0x33, 0x00), "t": (0x08, 0x0C, 0x3E, 0x0C, 0x0C, 0x2C, 0x18, 0x00),
        "i": (0x0C, 0x00, 0x0E, 0x0C, 0x0C, 0x0C, 0x1E, 0x00), "c": (0x00, 0x00, 0x1E, 0x33, 0x03, 0x33, 0x1E, 0x00),
        ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00)}
QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"


def big(word: str) -> list:
    """`word` in FONT: its rows of quadrant characters, the blank ones left out, all as wide as the widest."""
    px = [[FONT[c][r] >> b & 1 for c in word for b in range(8)] for r in range(8)]
    rows = ["".join(QUADRANTS[px[r][x] | px[r][x + 1] << 1 | px[r + 1][x] << 2 | px[r + 1][x + 1] << 3]
                    for x in range(0, len(px[0]), 2)) for r in range(0, 8, 2)]
    width = max(len(row.rstrip()) for row in rows)
    return [row[:width] for row in rows if row.strip()]


def mix(a: str, b: str, t: float) -> str:
    """The colour `t` of the way from `a` to `b`."""
    pa, pb = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def gradient(s: str, style: str = "") -> Text:
    """`s` in the brand gradient (violet to sky), column by column."""
    return Text.assemble(*((ch, f"{style} {mix(ACCENT, ACCENT2, i / max(1, len(s) - 1))}") for i, ch in enumerate(s)))


def bar(frac: float, width: int = 24) -> Text:
    done = round(min(max(frac, 0.0), 1.0) * width)
    return Text.assemble(gradient("━" * width)[:done], ("━" * (width - done), SURFACE3))


def title(text: str, style: str = f"bold {INK}") -> Text:
    """A box title the way binsider sets it into the border: │text│."""
    return Text.assemble(("│", EDGE), (text, style), ("│", EDGE))


def hints(*keys) -> Text:
    """The keys for the bottom border: [Key→ what it does] ..."""
    t = Text()
    for i, (key, what) in enumerate(keys):
        t.append_text(Text.assemble((" [" if i else "[", FAINT), (key, INFO_TEXT), ("→ ", FAINT), (what, INK),
                                    ("]", FAINT)))
    return t


def splash(model: str | None = None) -> Text:
    """The logo and the line under it, which names the model once one is chosen."""
    tagline = Text.assemble((f"Serve {model or 'DeepSeek V4.1 Flash'} ", INK), ("on this PC.", f"italic {ACCENT_TEXT}"))
    lines = [gradient(row, "bold") for row in big("mantic.")] + [tagline, Text("─" * tagline.cell_len, LINE)]
    return Text("\n", justify="center").join(lines)


def clock(s: float) -> str:
    s = int(s)
    return f"{s}s" if s < 60 else f"{s // 60}m {s % 60:02d}s" if s < 3600 else f"{s // 3600}h {s % 3600 // 60:02d}m"


def styled(kind: str, text: str) -> Text:
    """A line of the output box from a Bridge entry (the text a plain run prints), or the server's ("live")."""
    if kind == "step":
        name = STEP_LINE.match(text).group(2)
        return Text(f"── {name[:1].upper() + name[1:]}", f"bold {ACCENT_TEXT}")
    line = text[2:] if text.startswith("  ") else text
    if kind == "ok":                                    # "[ok] ..."
        return Text.assemble(("✓ ", OK), (line[5:], INK))
    if kind == "warn":                                  # "[!]  ..."
        return Text.assemble(("! ", f"bold {WARN}"), (line[5:], WARN))
    if kind == "answer":
        return Text.assemble(("› ", ACCENT_TEXT), (line, ACCENT_TEXT))
    if kind == "out":
        return Text.from_ansi(text, style=MUTED)
    if kind == "live":                                  # the server: "ready:", warnings, errors stand out
        return Text.from_ansi(text, style=f"bold {OK}" if text.startswith("ready:") else WARN if "WARNING" in text
                              else DANGER if re.search(r"\berror\b|Traceback", text, re.I) else INK_SOFT)
    if line.startswith("> "):                           # a command as it runs
        return Text(line, f"italic {FAINT}")
    return Text.from_ansi(line, style=DANGER if line.lstrip().startswith("[X]") else INK_SOFT)


def card(rows: list) -> Text:
    """The card's lines: Label: value (binsider's info box)."""
    return Text("\n").join(Text.assemble((f"{k}: ", ACCENT_TEXT), v) for k, v in rows)


class Card(Vertical):
    """The card on the screen: a line each, drawn again only when it changes - a terminal underlines a URL it finds,
    and one written anew with the spinner's line at every tick flashed."""
    DEFAULT_CSS = """
    Card { height: auto; }
    Card > Static { height: auto; text-wrap: nowrap; text-overflow: ellipsis; }
    """
    LINES = 6

    def compose(self) -> ComposeResult:
        self.shown: list = [None] * self.LINES
        for _ in range(self.LINES):
            row = Static()
            row.display = False                         # (until it has a line)
            row.auto_links = False                      # (no links: else the mouse over a line draws it again)
            yield row

    def show(self, text: Text) -> None:
        lines = (list(text.split("\n")) + [None] * self.LINES)[:self.LINES]
        for k, (row, line) in enumerate(zip(self.query(Static), lines)):
            if line != self.shown[k]:
                came_or_went = (line is None) != (self.shown[k] is None)
                self.shown[k] = line
                row.display = line is not None
                # (a line replaced by another is one row either way: no new layout)
                row.update(line or "", layout=came_or_went)

    @property
    def plain(self) -> str:
        return "\n".join(line.plain for line in self.shown if line is not None)


def setup_card(app, spin: str) -> Text:
    """The card while a model is picked and set up (cli.tui.ManticApp): its step, what runs now, the progress."""
    n = app.cur
    name = app.titles.get(n, "Starting")
    if app.pending is not None:
        now = Text("Stopped (below)", f"bold {DANGER}") if app.pending[2] == "fail" else \
            Text("Waiting for your answer (below)", f"bold {WARN}")
    else:
        took = f" · {clock(time.monotonic() - app.doing_since)}" if app.doing and time.monotonic() - app.doing_since > 5 else ""
        now = Text.assemble((spin + " ", ACCENT), (app.doing, INK) if app.doing else (app.last, MUTED), (took, MUTED))
    if app.bar:
        progress = Text.assemble(bar(app.bar[0]), (f" {app.bar[0] * 100:3.0f}%  ", INK), (app.bar[1], MUTED))
    else:
        progress = Text("–", MUTED)
    return card([("Step", Text(name, INK)), ("Now", now), ("Progress", progress)])


def serving_card(s: dict, spin: str) -> Text:
    """The card while the service runs: `s` is what the screen knows of it (cli.tui, ev_serve)."""
    took = clock(time.monotonic() - s["since"])
    if s["state"] == "ready":
        status = Text.assemble(("● ", OK), ("Ready", f"bold {OK}"), (f" for {took}", MUTED),
                               (f" · last answer {s['speed']}", MUTED) if s["speed"] else "")
    elif s["state"].startswith("Stopped"):
        status = Text(s["state"], f"bold {DANGER}")
    else:
        status = Text.assemble((spin + " ", ACCENT), (s["state"], INK), (f" · {took}", MUTED))
    model = " · ".join(x for x in (s["model"], s.get("quant"), s.get("engram") and f"Engram {s['engram']}",
                                   s.get("context") and f"{int(s['context']) // 1024}K context") if x)
    return card([("Model", Text(model, INK)),
                 ("API", Text.assemble((s["api"], f"bold {INFO_TEXT}"), (" (OpenAI) · ", MUTED), ("/v1/messages", INK),
                                       (" (Anthropic)", MUTED))),
                 ("Status", status)])


# the screen's layout: the top bar (tabs), the main box (logo, card, output, a question), the keys in its border
SETUP_CSS = """
    Screen { background: $background; }
    #top { height: 3; border: solid $mantic-edge; border-title-align: center; padding: 0 1; }
    #tabs { width: 1fr; text-wrap: nowrap; text-overflow: ellipsis; }
    #where { width: auto; max-width: 40%; padding-left: 2; color: $mantic-muted; text-style: italic; text-wrap: nowrap; }
    .narrow #where { display: none; }
    #main { height: 1fr; border: solid $mantic-edge; border-subtitle-align: center; padding: 1 2 0 2; }
    #page { height: 1fr; }
    #splash { width: 100%; height: auto; margin-bottom: 1; text-align: center; }
    .short #splash, .tight.asking #splash, .short.asking #card { display: none; }
    #lower { height: 1fr; align-horizontal: center; }
    #card { width: 76; max-width: 100%; height: auto; border: solid $mantic-line; padding: 0 1; margin-bottom: 1; }
    #output { width: 100%; max-width: 120; height: 1fr; min-height: 3; border: solid $mantic-line; padding: 0 1;
              border-title-align: center; border-subtitle-align: right; background: $background;
              scrollbar-size-vertical: 1; scrollbar-color: $mantic-edge; scrollbar-background: $background; }
    #ask { width: 100%; max-width: 120; height: auto; max-height: 75%; margin-top: 1; border: solid $mantic-edge;
           border-title-align: center; padding: 0 1; display: none; overflow-y: auto; scrollbar-size-vertical: 1;
           scrollbar-color: $mantic-edge; scrollbar-background: $background; }
    #ask.on { display: block; }
    #ask.fail { border: solid $error; }
    #intro { margin-bottom: 1; }
    #options, #options:focus { height: auto; max-height: 14; border: none; padding: 0; background: $background;
                               background-tint: $background 0%; }
    #options > .option-list--option-highlighted,
    #options:focus > .option-list--option-highlighted { background: $mantic-tint; color: $mantic-accent-text;
                                                        text-style: bold; }
    #about { margin-top: 1; color: $mantic-muted; text-style: italic; }
"""
MODAL_CSS = """
    StopScreen, EntryScreen { align: center middle; background: $background 60%; }
    #box { width: 72; max-width: 100%; height: auto; border: solid $mantic-edge; border-title-align: center;
           border-subtitle-align: center; background: $background; padding: 1 2; }
    #box OptionList, #box OptionList:focus { height: auto; margin-top: 1; border: none; padding: 0;
                                             background: $background; background-tint: $background 0%; }
    #box OptionList > .option-list--option-highlighted,
    #box OptionList:focus > .option-list--option-highlighted { background: $mantic-tint; color: $mantic-accent-text;
                                                               text-style: bold; }
    EntryScreen #box { width: 100; }
    #entry, #entry:focus { margin-top: 1; border: solid $mantic-line; background: $background; }
    #problem { margin-top: 1; color: $error; height: auto; }
"""


class StopScreen(ModalScreen):
    """Ctrl+C: stop the setup - or, once the service runs, Mantic itself?  (Ctrl+C again: yes.)"""

    CSS = MODAL_CSS
    BINDINGS = [Binding("escape", "dismiss(False)", show=False)]

    def __init__(self, serving: bool):
        super().__init__()
        self.serving = serving

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(Text("The API closes and the model leaves the GPUs. ./mantic.sh starts a model again."
                              if self.serving else "What is finished is kept: ./mantic.sh continues from there. "
                              "The command running now ends.", INK_SOFT))
            yield OptionList(*(("Keep running", "Stop Mantic") if self.serving else ("Keep going", "Stop the setup")))

    def on_mount(self) -> None:
        box = self.query_one("#box")
        box.border_title = title("Stop Mantic?" if self.serving else "Stop the setup?")
        box.border_subtitle = hints(("Enter", "Choose"), ("Esc", "Back"))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option_index == 1)


class Folders(Suggester):
    """The folder a path being typed could become: the first one that begins as its last part does."""

    def __init__(self):
        super().__init__(use_cache=False, case_sensitive=True)

    async def get_suggestion(self, value: str) -> str | None:
        return complete_folder(value)


def complete_folder(value: str) -> str | None:
    """`value` completed to the first folder its last part begins (hidden ones only when it starts with a dot)."""
    if not value or value.endswith("/") and not Path(value).expanduser().is_dir():
        return None
    head, _, tail = value.rpartition("/")
    folder = Path(head + "/" if "/" in value else ".").expanduser()
    try:
        names = sorted(e.name for e in os.scandir(folder) if e.is_dir() and e.name.startswith(tail)
                       and (tail.startswith(".") or not e.name.startswith(".")))
    except OSError:
        return None
    if not names or names == [tail]:
        return None
    return (head + "/" if "/" in value else "") + names[0] + "/"


class EntryScreen(ModalScreen):
    """A question answered by typing: a folder (Tab completes it) or a name. `check(text)` says what is wrong with an
    answer (a string), or nothing; Esc gives the question up (None)."""

    CSS = MODAL_CSS
    BINDINGS = [Binding("escape", "dismiss(None)", show=False)]

    def __init__(self, question: str, intro: str, default: str, check, folders: bool):
        super().__init__()
        self.question, self.intro, self.default, self.check, self.folders = question, intro, default, check, folders

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(Text(self.intro, INK_SOFT))
            yield Input(self.default, id="entry", suggester=Folders() if self.folders else None)
            yield Static(id="problem")

    def on_mount(self) -> None:
        box = self.query_one("#box")
        box.border_title = title(self.question)
        box.border_subtitle = hints(("Enter", "OK"), *([("Tab", "Complete")] if self.folders else []), ("Esc", "Back"))
        self.query_one("#problem").display = False
        entry = self.query_one(Input)
        entry.focus()
        entry.cursor_position = len(entry.value)

    def complete(self) -> None:
        """Tab: the suggested folder into the field."""
        entry = self.query_one(Input)
        if self.folders and (more := complete_folder(entry.value)):
            entry.value = more
            entry.cursor_position = len(more)

    def on_input_changed(self, event: Input.Changed) -> None:
        self.query_one("#problem").display = False

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        try:
            problem = self.check(value) if self.check else None
        except Exception as e:                          # noqa: BLE001 - whatever is wrong with it is the answer
            problem = str(e)
        if problem:
            note = self.query_one("#problem", Static)
            note.update(Text(str(problem), DANGER))
            note.display = True
        else:
            self.dismiss(value)


class Output(RichLog):
    """The output box: back at its last line when its size changes (a question opens or closes below it).  No links in
    it: the mouse over a line would draw it again (and a terminal that underlines URLs blinks them)."""

    def on_mount(self) -> None:
        self.auto_links = False

    def on_resize(self, event: events.Resize) -> None:
        super().on_resize(event)
        if getattr(self.app, "view", None) is None:
            self.scroll_end(animate=False)
