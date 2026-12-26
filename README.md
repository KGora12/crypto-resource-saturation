# Cryptographic Workloads under Container CPU and RAM Limits

Code and data accompanying the paper:

> K. Góra, J. Zięba, P. Rydz, A. Pashkevich, M. Niemiec, J. Derkacz,
> *Performance Analysis of Cryptographic Algorithms and Machine Learning-Based
> Resource Allocation for Secure Data Processing*, Electronics.

The repository contains three parts:

1. **Benchmark** (`server/`, `benchmark/`) – measures the encryption and
   decryption time of AES, RSA and ECC-based schemes inside a Docker container
   whose CPU and memory limits are varied with `docker run --cpus` and `--memory`.
2. **Dataset** (`data/`) – the measurements used in the paper.
3. **ML analysis** (`ml/`) – regression models that predict the runtime from
   the file size and the resource limits, and the resulting optimal CPU and
   RAM limits for each algorithm.

## Repository structure

```
server/
  app.py              Flask server performing the timed encryption/decryption
  Dockerfile
  requirements.txt
benchmark/
  run_benchmark.py    controller: containers, resource limits, warm-up
  client.py           sends the requests and writes the results to CSV
  generate_inputs.py  creates the input files (1 kB - 10 MB)
  requirements.txt
data/
  data.csv            measurements used in the paper (one row per trial)
ml/
  run_all.py          full analysis: data split, model comparison, optimal resources
  validation_table.py comparison of the recommendations with new measurements
  data.csv            copy of data/data.csv read by the scripts
  validation_1MB.csv  new measurements of the recommended limits (1 MB file)
  ...                 see ml/README.md
```

## Evaluated schemes

| Name | Scheme | Library |
|---|---|---|
| `AES-128`, `AES-192`, `AES-256` | AES-GCM, 96-bit random nonce, 128-bit tag | `cryptography` (OpenSSL) |
| `ECC-secp256k1`, `ECC-secp256r1`, `ECC-secp384r1` | ECIES: ephemeral ECDH, HKDF-SHA256, AES-256-GCM | `cryptography` (OpenSSL) |
| `HYBRID-RSA-2048` | RSA-OAEP (SHA-256) key wrapping + AES-256-GCM | `cryptography` (OpenSSL) |
| `RSA-1024`, `RSA-2048`, `RSA-4096` | RSA-OAEP (SHA-256) applied to consecutive chunks of the file | PyCryptodome |

Chunk-based RSA is not a practical encryption scheme; it is included only to
examine the cost of applying public-key encryption directly to the data.

## Benchmark

### Requirements

- Linux with Docker (cgroup v2)
- Python 3.10+ on the host

Measurement environment used in the paper: Intel Core i5-10300H host,
VirtualBox 7.2.2 VM (4 vCPUs, 10 GB RAM), Kali Linux 2024.3, kernel 6.8.11,
Docker 27.3.1 (`runc`, cgroup v2, `systemd` driver), image `python:3.10-slim`.

### Usage

```bash
cd benchmark
pip install -r requirements.txt
python generate_inputs.py

# full grid (12 CPU limits x 5 RAM limits) for the selected algorithms
python run_benchmark.py --algorithms AES-128 AES-192 AES-256

# a single configuration
python run_benchmark.py --algorithms ECC-secp256r1 --cpus 1.0 --ram 1024
```

Docker is called as `sudo docker`; use `DOCKER=docker python run_benchmark.py ...`
if your user can run Docker directly.

Default resource grid:

- CPU limits (`--cpus`): 0.01, 0.02, 0.04, 0.1, 0.2, 0.3, 0.4, 0.64, 1, 1.4, 2, 3
- RAM limits (`--memory`, MB): 128, 256, 512, 1024, 4096

For chunk-based RSA, the 1 MB file is measured only for CPU limits of at least
0.2 and the 10 MB file only for limits of at least 2, because of the long
processing times.

### Measurement procedure

For every combination of RAM limit (outer loop), CPU limit and algorithm:

1. a new container is started with the given limits;
2. one unrecorded warm-up request (1 kB file) is sent;
3. each input file is sent 100 times, with a 0.1 s pause between requests;
4. the container is stopped.

For each request, the server creates a new cipher object (new long-term key,
generated outside the timed interval) and measures

```
t_enc = time of encrypt(file)
t_dec = time of decrypt(ciphertext)
```

with `time.time()` around the library calls, reported with 1 µs resolution.
Decryption verifies the GCM tag or the OAEP padding; a failed verification
ends the request with HTTP 500 and the trial is recorded as `N/A`.
Container start-up and HTTP communication are not included in the times.

### Output

`client.py` writes one CSV file per configuration:
`<ALGORITHM>_<CPU_MHz>_<RAM_MB>.csv`, where `CPU_MHz = cpus x 2500` is a
nominal label kept for compatibility with the original dataset.

Columns: `CPU`, `RAM`, `File`, `Algorithm`, `Encryption time 1..100`,
`Decryption time 1..100` (seconds).

## Dataset

`data/data.csv` contains the measurements analysed in the paper: 279,000
trials = 2,790 configurations (algorithm × file × CPU limit × RAM limit) × 100
trials, for the 10 schemes above, the 5 input files (1 kB – 10 MB) and the
default resource grid. It is in long format, with one row per trial:

| Column | Meaning |
|---|---|
| `CPU` | CPU limit as nominal MHz (`--cpus` × 2500) |
| `RAM` | memory limit [MB] |
| `PLIK` | input file (`1kB.txt` … `10MB.txt`) |
| `Algorytm` | scheme name, as in the table above |
| `Próba` | trial number (1–100) |
| `Opóźnienie(s)` | runtime of the trial [s] = `t_enc + t_dec` |

The column names are kept as recorded; the ML code maps them to English names
on loading.

`ml/validation_1MB.csv` contains the validation measurements for the 1 MB file:
3,000 trials = 10 schemes × 3 CPU limits (recommended, next lower level and 3
cores) × 100 trials, at the recommended RAM limit. The columns are the same,
but `CPU` is given in cores (the `--cpus` value), not in nominal MHz.

## ML analysis

For each scheme, seven regression models (nearest-CPU lookup baseline, Ridge,
Random Forest, LightGBM, SVR, kNN, MLP) predict the mean and the 95th
percentile of the runtime from the file size, CPU limit and RAM limit. The
best model is selected on a validation set and confirmed on a held-out test
set. Its curves give the **optimal CPU limit**: the smallest allocation at
which a further increase no longer improves the mean runtime or its 95th
percentile by more than the measurement-based threshold. The optimal RAM limit
is determined the same way.

```bash
cd ml
pip install -r requirements.txt
python run_all.py                                        # all results in ml/results/ (about 3-4 min)
python validation_table.py --table                       # predictions vs. validation_1MB.csv
```

Details of the method, the scripts and the outputs: [`ml/README.md`](ml/README.md).
