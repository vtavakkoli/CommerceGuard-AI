"""One-command, offline container research pipeline with stage logs and status."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import uuid

from . import __version__


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_status(path, status):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(status, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    temp.replace(path)


def execute(stage, arguments, root):
    log_path = root / "logs" / (stage + ".log")
    print(f"\n=== {stage} ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [sys.executable, *map(str, arguments)], cwd=Path.cwd(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            code = child.wait()
    if code:
        raise subprocess.CalledProcessError(code, stage)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="commerceguard pipeline")
    parser.add_argument("--profile", choices=("smoke", "research"), default="research")
    parser.add_argument("--out", type=Path, default=Path("/runs"))
    parser.add_argument("--skip-research-replay", action="store_true",
                        help="Save disk and time by omitting only the full-study replay.")
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 13):
        parser.error("the container pipeline requires Python 3.13")
    project = Path.cwd()
    for required in ("configs/smoke.json", "configs/research.json", "tests"):
        if not (project / required).exists():
            parser.error(f"run from repository root; missing {required}")
    output = args.out.resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    root = output / f"{args.profile}-{run_id}"
    (root / "logs").mkdir(parents=True, exist_ok=False)
    state_path = root / "pipeline.json"
    status = {
        "schema": 1, "version": __version__, "profile": args.profile,
        "python": sys.version, "platform": platform.platform(),
        "started": timestamp(), "status": "running", "stages": [],
        "research_replay": args.profile == "research" and not args.skip_research_replay,
        "network_model_calls": 0,
    }
    save_status(state_path, status)
    print(f"Results directory: {root}", flush=True)

    def stage(name, *command):
        entry = {"name": name, "status": "running", "started": timestamp(),
                 "log": f"logs/{name}.log"}
        status["stages"].append(entry)
        save_status(state_path, status)
        try:
            execute(name, command, root)
        except BaseException:
            entry.update(status="failed", finished=timestamp())
            save_status(state_path, status)
            raise
        entry.update(status="passed", finished=timestamp())
        save_status(state_path, status)

    def cli(name, *command):
        stage(name, "-m", "commerceguard", *command)

    def study(name, replay_enabled):
        directory = root / name
        cli(name + "-run", "run", "--config", project / "configs" / (name + ".json"),
            "--out", directory)
        cli(name + "-verify", "verify", directory)
        cli(name + "-report", "report", directory)
        if replay_enabled:
            replay_dir = root / (name + "-replay")
            cli(name + "-replay", "replay", directory, "--out", replay_dir)
            cli(name + "-replay-verify", "verify", replay_dir)

    try:
        stage("compile", "-m", "compileall", "-q", "src", "tests")
        stage("unit-tests", "-m", "unittest", "discover", "-s", "tests", "-v")
        study("smoke", True)
        if args.profile == "research":
            study("research", not args.skip_research_replay)
        for label, defense in (("unprotected", 0.0), ("partial", 0.5), ("strong", 1.0)):
            cli("market-" + label, "market", "--rounds", 30, "--seed", 42,
                "--defense", defense, "--out", root / "market" / (label + ".json"))
    except BaseException as error:
        status.update(status="failed", finished=timestamp(), error=type(error).__name__)
        save_status(state_path, status)
        print(f"Pipeline failed; inspect {state_path}", file=sys.stderr, flush=True)
        if isinstance(error, subprocess.CalledProcessError):
            return error.returncode or 1
        if isinstance(error, KeyboardInterrupt):
            return 130
        raise

    status.update(status="passed", finished=timestamp())
    save_status(state_path, status)
    print(f"Pipeline passed. All outputs: {root}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
