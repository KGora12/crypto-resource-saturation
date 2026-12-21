"""Benchmark controller.

Builds the server image once and, for every combination of RAM limit,
CPU limit and algorithm, starts a fresh container with the given limits,
sends one unrecorded warm-up request, runs client.py (all input files,
100 trials each) and stops the container.

Loop order (as in the measurements): RAM limit (outer) -> CPU limit -> algorithm.

Usage:
    python run_benchmark.py --algorithms AES-128 AES-192 AES-256
    python run_benchmark.py --algorithms RSA-2048 --cpus 0.2 0.3 0.4 --ram 128 256

Docker is called through `sudo docker`; set DOCKER="docker" to change this.
Input files are created by generate_inputs.py.
"""

import argparse
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

BENCH_DIR = Path(__file__).resolve().parent
SERVER_DIR = BENCH_DIR.parent / "server"
LOG_DIR = BENCH_DIR / "logs"

DOCKER = shlex.split(os.environ.get("DOCKER", "sudo docker"))
IMAGE = "crypto-bench"
CONTAINER = "crypto-bench-server"
SERVER_URL = "http://127.0.0.1:5000/"

# Resource grid used in the paper
RAM_LIMITS_MB = [128, 256, 512, 1024, 4096]
CPU_LIMITS = [0.01, 0.02, 0.04, 0.1, 0.2, 0.3, 0.4, 0.64, 1.0, 1.4, 2.0, 3.0]
ALL_FILES = ["1kB.txt", "10kB.txt", "100kB.txt", "1MB.txt", "10MB.txt"]
WARMUP_FILE = "1kB.txt"
NOMINAL_MHZ_PER_CPU = 2500  # used only for log file names

# Waiting for the server to start
STARTUP_WAIT_LOW_CPU_S = 120   # CPU limit < 0.2
STARTUP_WAIT_HIGH_CPU_S = 10   # CPU limit >= 0.2
STARTUP_EXTRA_WAIT_S = 600
POLL_INTERVAL_S = 5
MAX_ATTEMPTS = 3


def files_for(algorithm, cpu):
    """Input files measured for a configuration.

    Chunk-based RSA uses a reduced set at low CPU limits, because large
    files would take too long to process there.
    """
    if algorithm.startswith("RSA-"):
        if cpu <= 0.1:
            return ALL_FILES[:3]
        if cpu <= 1.4:
            return ALL_FILES[:4]
    return ALL_FILES


def docker(*args, **kwargs):
    return subprocess.run([*DOCKER, *args], **kwargs)


def stop_container():
    """Stop the container and wait until it is removed (port 5000 free)."""
    docker("stop", "-t", "60", CONTAINER,
           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        running = docker("ps", "-q", "-f", f"name={CONTAINER}",
                         capture_output=True, text=True).stdout.strip()
        if not running:
            return
        time.sleep(2)


def start_container(cpu, ram_mb):
    return subprocess.Popen(
        [*DOCKER, "run", "--rm", "--name", CONTAINER, "-p", "5000:5000",
         "-m", f"{ram_mb}m", f"--cpus={cpu}", IMAGE],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def drain_logs(process, log_path):
    """Continuously copy container output to a file.

    Without this, the stdout pipe fills up and the server blocks after a few
    hundred requests.
    """
    with open(log_path, "a") as f:
        for line in process.stdout:
            f.write(line)
            f.flush()


def wait_for_server(process, cpu):
    """Poll the server until it responds; False if the container exits or times out."""
    limit = (STARTUP_WAIT_LOW_CPU_S if cpu < 0.2 else STARTUP_WAIT_HIGH_CPU_S) + STARTUP_EXTRA_WAIT_S
    print(f"  waiting for the server (max {limit} s)")
    start = time.time()
    while time.time() - start < limit:
        if process.poll() is not None:
            print(f"  container exited (code {process.returncode}), e.g. out of memory")
            return False
        try:
            if requests.get(SERVER_URL, timeout=60).status_code == 200:
                print(f"  server ready after {time.time() - start:.0f} s")
                return True
        except requests.RequestException:
            pass
        time.sleep(POLL_INTERVAL_S)
    print("  server did not respond")
    return False


def warm_up(algorithm):
    """Send one unrecorded request so that the first measured trial is not inflated."""
    try:
        with open(BENCH_DIR / WARMUP_FILE, "rb") as f:
            requests.post(SERVER_URL + "files",
                          files={"file": (WARMUP_FILE, f), "algorithm": (None, algorithm)},
                          timeout=3600)
    except requests.RequestException as e:
        print(f"  warm-up failed: {e}")


def run_configuration(cpu, ram_mb, algorithm):
    """Measure one configuration; retry up to MAX_ATTEMPTS times. Returns success."""
    log_path = LOG_DIR / f"docker_{int(cpu * NOMINAL_MHZ_PER_CPU)}MHz_{ram_mb}MB.log"
    files = files_for(algorithm, cpu)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[cpus={cpu}, memory={ram_mb} MB, {algorithm}] attempt {attempt}/{MAX_ATTEMPTS}")
        process = start_container(cpu, ram_mb)
        threading.Thread(target=drain_logs, args=(process, log_path), daemon=True).start()

        if not wait_for_server(process, cpu):
            stop_container()
            time.sleep(10)
            continue

        warm_up(algorithm)
        result = subprocess.run(
            [sys.executable, "client.py", str(cpu), str(ram_mb), algorithm, "--files", *files],
            cwd=BENCH_DIR,
        )
        alive = process.poll() is None
        stop_container()

        if result.returncode == 0 and alive:
            return True
        print(f"  client exit code {result.returncode}, container alive: {alive}; retrying")
        time.sleep(10)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithms", nargs="+", required=True,
                        help="e.g. AES-256 RSA-2048 HYBRID-RSA-2048 ECC-secp256r1")
    parser.add_argument("--cpus", nargs="+", type=float, default=CPU_LIMITS)
    parser.add_argument("--ram", nargs="+", type=int, default=RAM_LIMITS_MB)
    args = parser.parse_args()

    missing = [f for f in ALL_FILES if not (BENCH_DIR / f).exists()]
    if missing:
        sys.exit(f"Missing input files {missing}; run generate_inputs.py first.")
    LOG_DIR.mkdir(exist_ok=True)

    # One image for all configurations
    docker("build", "-t", IMAGE, str(SERVER_DIR), check=True)
    stop_container()

    failed = []
    for ram_mb in args.ram:
        for cpu in args.cpus:
            for algorithm in args.algorithms:
                if not run_configuration(cpu, ram_mb, algorithm):
                    failed.append((cpu, ram_mb, algorithm))
                    print(f"  skipped: cpus={cpu}, memory={ram_mb} MB, {algorithm}")

    print("All configurations processed.")
    if failed:
        print("Failed configurations (cpus, memory MB, algorithm):")
        for item in failed:
            print("  ", item)


if __name__ == "__main__":
    main()