"""Command-line entry point."""
import argparse
import sys
import json
from pathlib import Path
from .experiment import run,verify,report,dump,replay
from .market import simulate

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "pipeline":
        from .pipeline import main as pipeline_main
        return pipeline_main(argv[1:])
    parser=argparse.ArgumentParser(prog="commerceguard")
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("pipeline", help="Execute the full offline research workflow")
    p=commands.add_parser("run")
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--allow-network",action="store_true")
    p.add_argument("--max-calls",type=int,default=0)
    for name in ("verify","report"):
        commands.add_parser(name).add_argument("directory",type=Path)
    p=commands.add_parser("replay")
    p.add_argument("directory",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p=commands.add_parser("market")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--rounds",type=int,default=30)
    p.add_argument("--advertisers",type=int,default=8)
    p.add_argument("--defense",type=float,default=.5)
    p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args(argv)
    if a.command=="run":
        count=run(json.loads(a.config.read_text(encoding="utf-8")),a.out,a.allow_network,a.max_calls)
        print(f"Completed {count} records: {a.out}")
    elif a.command=="verify":
        if not verify(a.directory):
            parser.exit(1,"Integrity check failed\n")
        print("Integrity check passed")
    elif a.command=="report":
        print(report(a.directory))
    elif a.command=="replay":
        matches=replay(a.directory,a.out)
        print(json.dumps(matches,indent=2))
        if not all(matches.values()):
            parser.exit(1,"Replay mismatch\n")
    else:
        if a.out.exists():
            parser.error("market output already exists")
        a.out.parent.mkdir(parents=True,exist_ok=True)
        dump(a.out,simulate(a.seed,a.rounds,a.advertisers,a.defense))
        print(a.out)

if __name__=="__main__":
    sys.exit(main())
