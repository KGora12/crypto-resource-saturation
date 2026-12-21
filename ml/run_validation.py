"""Validation measurements according to validation_plan.json.

Create the plan with:  python validation_table.py --template

For every configuration of the plan (as in the main experiment):
  1. start a NEW container with the limits:
     docker run --cpus <docker_cpus> --memory <docker_memory>
  2. wait until the Flask server responds,
  3. send <runs> POST /files requests (file + algorithm) and read the
     encryption and decryption times from the response,
  4. append EVERY run immediately to validation_runs.csv in data.csv format:
     CPU (nominal MHz), RAM, file, algorithm, run number, runtime = encryption +
     decryption; additionally t_enc(s) and t_dec(s) separately,
  5. stop the container.
An interruption (Ctrl+C, crash) loses no data: a rerun skips the finished
configurations and resumes the started one from the next run.

Examples:
  python run_validation.py --image crypto-app --files-dir ./files --dry-run   # show only
  python run_validation.py --image crypto-app --files-dir ./files             # measure
  python run_validation.py --image crypto-app --files-dir ./files --role optimum
  python run_validation.py --no-docker --url http://localhost:5000 --files-dir ./files

IMPORTANT - use the settings of the main experiment: the same host, the same
image and the same extra docker run options (e.g. --memory-swap,
--cpuset-cpus), passed with --docker-args.
Requires: pip install requests
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from config import RAW_COLUMNS, VALIDATION_PLAN_FILE, VALIDATION_RAW_FILE

# Column names of data.csv (internal name -> raw name)
RAW = {internal: raw for raw, internal in RAW_COLUMNS.items()}
COLUMNS = [RAW["cpu"], RAW["ram"], RAW["file"], RAW["algorithm"], RAW["trial"],
           RAW["runtime_s"], "t_enc(s)", "t_dec(s)"]

# Patterns matching the timing lines of the server's HTML response.
ENC = re.compile(r"Czas szyfrowania:\s*</strong>\s*([0-9]+(?:\.[0-9]+)?)\s*s")
DEC = re.compile(r"Czas deszyfrowania:\s*</strong>\s*([0-9]+(?:\.[0-9]+)?)\s*s")


def load_done(path: Path) -> dict:
    """Number of saved runs per configuration (algorithm, file, CPU MHz, RAM)."""
    done = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row[RAW["algorithm"]], row[RAW["file"]], round(float(row[RAW["cpu"]]), 3),
                       int(float(row[RAW["ram"]])))
                done[key] = max(done.get(key, 0), int(row[RAW["trial"]]))
    return done


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def wait_ready(session, url: str, timeout: float) -> bool:
    """The server is ready when it responds with anything (the status is irrelevant)."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            session.get(url, timeout=5)
            return True
        except Exception:
            time.sleep(1)
    return False


def measure_once(session, url: str, file_path: Path, algorithm: str,
                 timeout: float) -> tuple[float, float]:
    """One request; returns (encryption time, decryption time) [s]."""
    with file_path.open("rb") as f:
        resp = session.post(url, files={"file": (file_path.name, f)},
                            data={"algorithm": algorithm}, timeout=timeout)
    enc, dec = ENC.search(resp.text), DEC.search(resp.text)
    if resp.status_code != 200 or not enc or not dec:
        raise RuntimeError(f"Unexpected response (HTTP {resp.status_code}): "
                           f"{resp.text[:300]!r}")
    return float(enc.group(1)), float(dec.group(1))


def docker_run_cmd(args, conf: dict, image: str | None = None) -> list[str]:
    return (["docker", "run", "-d", "--rm", "--name", args.container_name,
             "--cpus", conf["docker_cpus"], "--memory", conf["docker_memory"]]
            + shlex.split(args.docker_args)
            + ["-p", f"{args.port}:{args.container_port}", image or args.image])


def parse_args():
    p = argparse.ArgumentParser(description=f"Validation measurements according to "
                                            f"{VALIDATION_PLAN_FILE.name}.")
    p.add_argument("--plan", default=VALIDATION_PLAN_FILE, type=Path)
    p.add_argument("--out", default=VALIDATION_RAW_FILE, type=Path)
    p.add_argument("--files-dir", default=".", type=Path, help="folder with 1kB.txt ... 10MB.txt")
    p.add_argument("--image", help="Docker image of the Flask application")
    p.add_argument("--docker-args", default="",
                   help='extra docker run options, as in the main experiment, '
                        'e.g. "--memory-swap 256m --cpuset-cpus 0-3"')
    p.add_argument("--port", type=int, default=5000, help="host port")
    p.add_argument("--container-port", type=int, default=5000, help="Flask port in the container")
    p.add_argument("--container-name", default="crypto-validation")
    p.add_argument("--endpoint", default="/files")
    p.add_argument("--no-docker", action="store_true",
                   help="no Docker: the server already runs at --url (limits are NOT set)")
    p.add_argument("--url", default=None, help="server address with --no-docker")
    p.add_argument("--role", choices=["optimum", "below", "reference"], action="append",
                   help="only the given roles (may be repeated)")
    p.add_argument("--algorithm", action="append", help="only the given algorithms")
    p.add_argument("--runs", type=int, help="override the number of runs of the plan (e.g. for a test)")
    p.add_argument("--warmup", type=int, default=0,
                   help="warm-up requests (not saved) after the container starts; "
                        "0 = as in the main experiment, if it had none")
    p.add_argument("--timeout", type=float, default=3600, help="time limit of one request [s]")
    p.add_argument("--ready-timeout", type=float, default=180, help="wait for the server [s]")
    p.add_argument("--dry-run", action="store_true", help="only print the plan and the commands")
    args = p.parse_args()
    if not args.no_docker and not args.image and not args.dry_run:
        p.error("give --image (or --no-docker --url ...)")
    return args


def main() -> None:
    args = parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))["configurations"]
    plan = [c for c in plan if (not args.role or c["role"] in args.role)
            and (not args.algorithm or c["algorithm"] in args.algorithm)]
    base_url = (args.url or f"http://localhost:{args.port}").rstrip("/")
    done = load_done(args.out)

    todo = []
    for c in plan:
        runs = args.runs or c["runs"]
        key = (c["algorithm"], c["file"], round(float(c["cpu_mhz_nominal"]), 3), int(c["ram_mb"]))
        if done.get(key, 0) < runs:
            todo.append((c, runs, done.get(key, 0)))
    est = sum((c["estimated_crypto_minutes"] or 0) * (r - d) / c["runs"]
              for c, r, d in todo)
    print(f"Plan: {len(plan)} configurations, {len(todo)} to do "
          f"(crypto alone about {est:.0f} min + container start and HTTP)")

    if args.dry_run:
        for c, runs, start in todo:
            cmd = "(--no-docker)" if args.no_docker else " ".join(
                docker_run_cmd(args, c, image=args.image or "<image>"))
            print(f"[{c['role']:9s}] {c['algorithm']:16s} {c['file']:10s} runs {start + 1}-{runs}"
                  f"\n    {cmd}\n    POST {base_url}{args.endpoint}  algorithm={c['algorithm']}")
        return

    try:
        import requests
    except ImportError:
        sys.exit("[ERROR] requests is not installed: pip install requests")
    if args.no_docker:
        print("[WARNING] --no-docker: the CPU/RAM limits of the plan are NOT set by this script")

    for i, (c, runs, start) in enumerate(todo, 1):
        file_path = args.files_dir / c["file"]
        if not file_path.exists():
            sys.exit(f"[ERROR] File not found: {file_path}")
        print(f"\n[{i}/{len(todo)}] {c['role']} {c['algorithm']} {c['file']} "
              f"--cpus {c['docker_cpus']} --memory {c['docker_memory']}  (runs {start + 1}-{runs})")
        container = None
        try:
            if not args.no_docker:
                subprocess.run(["docker", "rm", "-f", args.container_name],
                               capture_output=True)                  # after a possible crash
                out = subprocess.run(docker_run_cmd(args, c), capture_output=True, text=True)
                if out.returncode != 0:
                    sys.exit(f"[ERROR] docker run: {out.stderr.strip()}")
                container = out.stdout.strip()
            with requests.Session() as s:
                if not wait_ready(s, base_url + "/", args.ready_timeout):
                    sys.exit(f"[ERROR] The server does not respond at {base_url}")
                for _ in range(args.warmup):
                    measure_once(s, base_url + args.endpoint, file_path, c["algorithm"],
                                 args.timeout)
                t0 = time.time()
                for trial in range(start + 1, runs + 1):
                    enc, dec = measure_once(s, base_url + args.endpoint, file_path,
                                            c["algorithm"], args.timeout)
                    append_row(args.out, {
                        RAW["cpu"]: c["cpu_mhz_nominal"], RAW["ram"]: c["ram_mb"],
                        RAW["file"]: c["file"], RAW["algorithm"]: c["algorithm"],
                        RAW["trial"]: trial, RAW["runtime_s"]: f"{enc + dec:.6f}",
                        "t_enc(s)": f"{enc:.6f}", "t_dec(s)": f"{dec:.6f}"})
                    if trial == runs or trial % 10 == 0:
                        print(f"    run {trial}/{runs}  ({time.time() - t0:.0f} s)")
        finally:
            if container:
                subprocess.run(["docker", "stop", container], capture_output=True)
    print(f"\n[OK] Done. Results: {args.out.name}. Next: python validation_table.py --table")


if __name__ == "__main__":
    main()
