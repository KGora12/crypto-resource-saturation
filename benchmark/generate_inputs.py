"""Create the input files used in the benchmark.
 
Each file consists of a single repeated ASCII character; the processing time
of the evaluated schemes does not depend on the content of the plaintext.
"""
 
from pathlib import Path
 
FILES = {
    "1kB.txt": (b"A", 1024),
    "10kB.txt": (b"B", 10 * 1024),
    "100kB.txt": (b"A", 100 * 1024),
    "1MB.txt": (b"A", 1024 * 1024),
    "10MB.txt": (b"B", 10 * 1024 * 1024),
}
 
if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    for name, (char, size) in FILES.items():
        (out_dir / name).write_bytes(char * size)
        print(f"{name}: {size} bytes")
 