"""Time first-to-last generated tokens on identical Preview prompts in Mantic and ncx."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from mantic_config import ROOT, load, validate_assets
from serve.nemochonk import Tekken, NemoTemplate
from tools import launch
from tools.setup_model import gpu

EXTRA = [
    ("logic", "Design a three-phase experiment distinguishing measurement bias from selection bias. Explain the controls."),
    ("math", "Derive the sum of the first n squares using induction and an independent combinatorial argument."),
    ("prose", "Write a travel essay describing the journey from Milan to Palermo by train, including the ferry."),
    ("tools", "Give a JSON array with 12 distinct examples of function calls to a calendar API. Show names and arguments."),
]


def cases(cfg, path, extra):
    rows = json.loads(path.read_text())
    if extra:
        tok = Tekken(Path(cfg["model_dir"]) / "tekken.json")
        tpl = NemoTemplate(Path(cfg["nemo_template"]))
        for name, question in EXTRA:
            rendered = tpl.render([dict(role="user", content=question)], enable_thinking=False)
            rows.append(dict(name=name, ids=tok.encode(rendered, True)))
    return rows


def receive(proc):
    line = proc.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line or "Engine exited before DONE, check engine.log")
    return line.split()


def measure(proc, row, options, limit):
    inputs = row["ids"]
    t0 = time.monotonic()
    proc.stdin.write(f"GEN {limit} temperature=0 {options} {','.join(map(str, inputs))}\n")
    proc.stdin.flush()
    times, ids = [], []
    while True:
        f = receive(proc)
        if f[0] == "T":
            times.append(time.monotonic())
            ids.append(int(f[1]))
        if f[0] == "DONE":
            break
    if int(f[1]) != len(ids) or int(f[2]) != len(inputs) or not ids or f[5] not in ("stop", "length"):
        raise RuntimeError(f"Invalid completion {f}")
    def digest(x):
        return hashlib.sha256(json.dumps(x).encode()).hexdigest()
    result = dict(name=row["name"], prompt=digest(inputs), output=digest(ids), finish=f[5],
                  length=len(inputs), reused=int(f[8]), prefill_ms=float(f[3]), first_ms=1000*(times[0]-t0),
                  n=len(ids)-1, seconds=times[-1]-times[0], accepted=int(f[6]), offered=int(f[7]))
    if len(f) >= 19:
        result.update(rounds=int(f[11]), draft_ms=float(f[12]), verify_ms=float(f[13]),
                      hits=int(f[9]), routes=int(f[10]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--binary-dir", type=Path, default=ROOT / "build")
    p.add_argument("--ncx", type=Path)
    p.add_argument("--pack-dir", type=Path)
    p.add_argument("--ncx-cpu-experts", type=int, help="override ncx CPU worker count and enable CPU misses during speculation")
    p.add_argument("--spec", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--dmtp", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--cached", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--sessions", type=int, default=1)
    args = p.parse_args()
    if args.ncx_cpu_experts is not None and (not args.ncx or args.ncx_cpu_experts < 1):
        p.error("--ncx-cpu-experts requires ncx and a positive worker count")
    if args.tokens < 2 or args.repeats < 1 or args.sessions not in range(1, 5):
        p.error("Expected at least two tokens, one pass and one to four sessions")
    cfg = load(model="nemochonk", quantize=args.quantize)
    if args.dmtp:
        from tools.nemo_calibration import select
        cfg = select(cfg, "dmtp5")
    validate_assets(cfg, binary=False)
    rows = cases(cfg, args.cases, args.extra)
    if args.ncx:
        if not args.pack_dir or args.dmtp or args.quantize or args.sessions != 1:
            p.error("ncx requires --pack-dir and a single session")
        pack = args.pack_dir.resolve()
        cfg["draft_dir"] = str(pack)
        base = "NemoChonk-Nano-95B-A7B-"
        native = [args.ncx.resolve(), "serve", "--model", pack / (base+"Ultra.strata"),
                  "--ctx", 131072, "--prefix-cache", int(args.cached)]
        if args.ncx_cpu_experts:
            native.extend(["--cpu-experts", args.ncx_cpu_experts])
            cfg["env"]["NCX_SPEC_CPU"] = "1"
        if args.spec != "off":
            native.extend(["--dmtp5", pack / (base+"DMTP5.strata")])
        if args.spec != "auto":
            native.extend(["--spec", int(args.spec == "on")])
        options = ""
    else:
        native = [args.binary_dir.resolve() / "mantic-nemochonk", *cfg["args"], "--benchmark"]
        native[native.index("--parallel")+1] = args.sessions
        native[native.index("--max-context")+1] = 131072
        options = ("mode=off" if args.spec == "off" else "mode=auto") + f" fresh={int(not args.cached)}"
    cmd = launch.tool_command(cfg, "mantic-validation", ["env", *(f"{k}={v}" for k, v in cfg["env"].items()), *native])
    cmd.insert(2, "-i")
    out = args.out.resolve()
    out.mkdir(parents=True)
    identity = [Path(native[0])]
    if not args.ncx:
        identity.append(identity[0].with_name("libmantic_nemo_hip.so"))
    plan = dict(cached=args.cached, tokens=args.tokens, repeats=args.repeats, env=cfg["env"],
                native=list(map(str, native)), hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in identity])
    with gpu(), (out/"engine.log").open("w") as log, (out/"results.jsonl").open("w") as results:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            while True:
                line = receive(proc)
                if line[0] == "INFO":
                    plan["info"] = line
                if line[0] == "READY":
                    break
            measure(proc, dict(name="warmup", ids=rows[0]["ids"][:512]), options, 32)
            for rep in range(args.repeats):
                elapsed = tokens = 0
                for row in rows:
                    if args.cached:
                        measure(proc, row, options, 1)
                    record = measure(proc, row, options, args.tokens)
                    if record["n"] < 1 or bool(record["reused"]) != args.cached:
                        raise RuntimeError(f"Incomparable request {record}")
                    print(json.dumps(dict(record, rep=rep)), file=results, flush=True)
                    tokens += record["n"]
                    elapsed += record["seconds"]
                    print(rep, row["name"], round(record["n"]/record["seconds"], 2), record["reused"], flush=True)
                print("overall", rep, tokens/elapsed, flush=True)
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
        if proc.returncode:
            raise RuntimeError("Engine failed")
        (out/"run.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
