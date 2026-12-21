"""Benchmark client.

Sends each input file to the benchmark server repeatedly and stores the
encryption and decryption times reported by the server in a CSV file
(one row per algorithm and file, one column per trial).

Usage:
    python client.py <CPU_LIMIT> <RAM_MB> [ALGORITHM] [--files F ...] [--trials N]

    CPU_LIMIT  value passed to `docker run --cpus` (e.g. 0.4)
    RAM_MB     value passed to `docker run --memory` in MB (e.g. 1024)
    ALGORITHM  e.g. AES-256, RSA-2048, HYBRID-RSA-2048, ECC-secp256r1
               (default: the three ECC curves)

Chunk-based RSA was measured on a reduced file set:
    CPU limit 0.01-0.1  -> --files 1kB.txt 10kB.txt 100kB.txt
    CPU limit 0.2-1.4   -> --files 1kB.txt 10kB.txt 100kB.txt 1MB.txt
    CPU limit 2-3       -> all files (default)

Output: <ALGORITHM>_<CPU_MHz>_<RAM_MB>.csv, where CPU_MHz = CPU_LIMIT * 2500
(the naming used for the published dataset). If several algorithms are
measured in one call, the file is named after the last one.
"""

import argparse
import time

import pandas as pd
import requests

SERVER_URL = "http://127.0.0.1:5000/files"
NOMINAL_MHZ_PER_CPU = 2500  # used only for output file names
PAUSE_S = 0.1               # pause between consecutive requests

DEFAULT_FILES = ["1kB.txt", "10kB.txt", "100kB.txt", "1MB.txt", "10MB.txt"]
DEFAULT_ALGORITHMS = ["ECC-secp256k1", "ECC-secp256r1", "ECC-secp384r1"]
MISSING = "N/A"


def run_trial(file_name, algorithm):
    """Send one request; return (encryption_time, decryption_time) as strings."""
    with open(file_name, "rb") as f:
        response = requests.post(
            SERVER_URL,
            files={"file": (file_name, f), "algorithm": (None, algorithm)},
        )
    if response.status_code != 200:
        print(f"  HTTP {response.status_code}: {response.text[:200]}")
        return MISSING, MISSING

    body = response.json()
    enc = body.get("encryption_time_s")
    dec = body.get("decryption_time_s")
    return (f"{enc:.6f}" if enc is not None else MISSING,
            f"{dec:.6f}" if dec is not None else MISSING)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cpu", help="CPU limit (docker --cpus)")
    parser.add_argument("ram", help="RAM limit in MB (docker --memory)")
    parser.add_argument("algorithm", nargs="?", help="algorithm to measure")
    parser.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    algorithms = [args.algorithm] if args.algorithm else DEFAULT_ALGORITHMS
    cpu_mhz = int(float(args.cpu) * NOMINAL_MHZ_PER_CPU)

    rows = []
    for file_name in args.files:
        for algorithm in algorithms:
            enc_times, dec_times = [], []
            for i in range(1, args.trials + 1):
                print(f"{file_name} | {algorithm} | trial {i}/{args.trials}")
                try:
                    enc, dec = run_trial(file_name, algorithm)
                except Exception as e:  # noqa: BLE001 - any failure = missing trial
                    print(f"  request failed: {e}")
                    enc, dec = MISSING, MISSING
                enc_times.append(enc)
                dec_times.append(dec)
                print(f"  enc={enc} s  dec={dec} s")
                time.sleep(PAUSE_S)
            rows.append([args.cpu, args.ram, file_name, algorithm] + enc_times + dec_times)

    columns = (["CPU", "RAM", "File", "Algorithm"]
               + [f"Encryption time {i}" for i in range(1, args.trials + 1)]
               + [f"Decryption time {i}" for i in range(1, args.trials + 1)])
    out_file = f"{algorithms[-1]}_{cpu_mhz}_{args.ram}.csv"
    pd.DataFrame(rows, columns=columns).to_csv(out_file, index=False)
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()