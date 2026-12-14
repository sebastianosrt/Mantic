import argparse
import json
import sys
from mantic_config import load


def main():
    p = argparse.ArgumentParser(prog="mantic", description="DS4.1 on RTX 3090 and Strix Halo")
    p.add_argument("--config")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("serve", "check"):
        q = sub.add_parser(name)
        q.add_argument("--ablate", action="store_true")
        q.add_argument("--port", type=int)
        q.add_argument("--dry-run", action="store_true")
        which = q.add_mutually_exclusive_group()
        which.add_argument("--small", dest="model", action="store_const", const="small", default="base",
                           help="serve the IQ1_M build (small_dir): smaller experts, the same 384 a layer")
        which.add_argument("--coder", dest="model", action="store_const", const="coder",
                           help="serve the Coder build (coder_dir): 192 of 384 experts a layer, kept for code")
        which.add_argument("--model", dest="model", metavar="NAME",
                           help="serve a model of mantic.yaml's `models:` (a name: the folder with its shards; "
                                "./mantic.sh adds one), or base, small, coder")
        q.add_argument("--engram", metavar="NAME",
                       help="read these Engram tables: iq4_nl (the checkpoint's own) or one of mantic.yaml's "
                            "`engrams:` (default: the file's `engram:`, else iq4_nl)")
        if name == "serve":
            q.add_argument("--mock", action="store_true")
            q.add_argument("--detach", action="store_true")
            q.add_argument("--no-wait", action="store_true",
                           help="with --detach: return once the container runs, before the model is loaded "
                                "(GET /health says how far it is)")
    q = sub.add_parser("chat")
    q.add_argument("--port", type=int)
    q.add_argument("-p", "--prompt")
    a = p.parse_args()
    try:
        cfg = load(a.config, ablate=getattr(a, "ablate", False), port=a.port, model=getattr(a, "model", "base"),
                   engram=getattr(a, "engram", None))
        if a.command == "chat":
            from cli.chat import chat
            return chat(cfg, a.prompt)
        from tools.launch import check, launch
        if a.command == "check":
            report = check(cfg)
            print(json.dumps(report, indent=2))
            return 0 if report["ready"] else 1
        return launch(cfg, mock=a.mock, detach=a.detach, dry_run=a.dry_run, wait=not a.no_wait)
    except KeyboardInterrupt:
        print("mantic: interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as e:
        print(f"mantic: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
