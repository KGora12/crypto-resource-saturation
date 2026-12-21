"""Benchmark server.

A Flask application that runs inside a resource-limited Docker container.
For every request it creates a new cipher object (new long-term key, generated
outside the timed interval), encrypts the uploaded file, decrypts the result
and returns the encryption and decryption times.

Evaluated schemes
-----------------
AES-128/192/256      AES-GCM (cryptography / OpenSSL)
ECC-<curve>          ECIES: ECDH -> HKDF-SHA256 -> AES-256-GCM (cryptography / OpenSSL)
HYBRID-RSA-2048      RSA-OAEP(SHA-256) key wrapping + AES-256-GCM (cryptography / OpenSSL)
RSA-1024/2048/4096   chunk-based RSA-OAEP(SHA-256) applied to the whole file (PyCryptodome)

The timed operations are identical to those used to collect the data reported
in the paper; only names, comments and the response format were changed.
"""

import os
import time

# matplotlib is not used for the measurements. It is imported because it was
# loaded in the server process during the measurements, so it contributes to the
# memory footprint of the container and to the files watched by the reloader.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot  # noqa: E402,F401

from Crypto.Cipher import PKCS1_OAEP  # noqa: E402
from Crypto.Hash import SHA256  # noqa: E402
from Crypto.PublicKey import RSA  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402
from werkzeug.utils import secure_filename  # noqa: E402

NONCE_LEN = 12  # 96-bit GCM nonce

UPLOAD_DIR = "uploads"
ENCRYPTED_DIR = "encrypted"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ENCRYPTED_DIR, exist_ok=True)

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Cipher classes
# Common interface:
#   encrypt(plaintext)              -> (ciphertext, key_material)
#   decrypt(ciphertext, key_material) -> plaintext
# The constructor generates the long-term key and is not timed.
# ---------------------------------------------------------------------------

class AESGCMCipher:
    """AES-GCM. Output layout: [nonce | ciphertext | tag]."""

    def __init__(self, key_size):
        self.key = AESGCM.generate_key(bit_length=key_size)

    def encrypt(self, plaintext):
        nonce = os.urandom(NONCE_LEN)
        ct = AESGCM(self.key).encrypt(nonce, plaintext, None)  # 128-bit tag appended
        return nonce + ct, self.key.hex()

    def decrypt(self, ciphertext, key_hex):
        key = bytes.fromhex(key_hex)
        return AESGCM(key).decrypt(ciphertext[:NONCE_LEN], ciphertext[NONCE_LEN:], None)


class ChunkedRSACipher:
    """RSA-OAEP (SHA-256, MGF1-SHA-256) applied to consecutive chunks of the file.

    Chunk size: k - 2*hLen - 2 bytes (62/190/446 B for RSA-1024/2048/4096).
    Each chunk is encrypted independently into a k-byte block.
    Note: encrypt() also exports the private key in PEM format, so this export
    is included in the measured encryption time.
    """

    def __init__(self, key_size):
        self.key = RSA.generate(key_size)
        self.public_key = self.key.publickey()
        self.enc = PKCS1_OAEP.new(self.public_key, hashAlgo=SHA256)
        self.dec = PKCS1_OAEP.new(self.key, hashAlgo=SHA256)

    def encrypt(self, plaintext):
        chunk = self.public_key.size_in_bytes() - 2 * SHA256.digest_size - 2
        chunks = [plaintext[i:i + chunk] for i in range(0, len(plaintext), chunk)]
        ciphertext = b"".join(self.enc.encrypt(c) for c in chunks)
        return ciphertext, self.key.export_key(format="PEM").decode("utf-8")

    def decrypt(self, ciphertext, _key_material=None):
        block = self.public_key.size_in_bytes()
        blocks = [ciphertext[i:i + block] for i in range(0, len(ciphertext), block)]
        return b"".join(self.dec.decrypt(b) for b in blocks)


ECC_CURVES = {
    "secp256k1": ec.SECP256K1(),
    "secp256r1": ec.SECP256R1(),
    "secp384r1": ec.SECP384R1(),
}


def _ecies_kdf(eph_pub_bytes, shared_secret):
    """HKDF-SHA256 over [ephemeral public key | shared secret], no salt, empty info."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=None).derive(eph_pub_bytes + shared_secret)


class ECIESCipher:
    """ECIES with a new ephemeral key per file.

    Output layout: [ephemeral public key (uncompressed X9.62) | nonce | ciphertext | tag].
    """

    def __init__(self, curve):
        self.curve = ECC_CURVES[curve]
        self.key = ec.generate_private_key(self.curve)
        self.public_key = self.key.public_key()
        self.private_key_hex = hex(self.key.private_numbers().private_value)
        self.point_len = 1 + 2 * ((self.curve.key_size + 7) // 8)

    def encrypt(self, plaintext):
        eph = ec.generate_private_key(self.curve)
        shared = eph.exchange(ec.ECDH(), self.public_key)
        eph_bytes = eph.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        nonce = os.urandom(NONCE_LEN)
        ct = AESGCM(_ecies_kdf(eph_bytes, shared)).encrypt(nonce, plaintext, None)
        return eph_bytes + nonce + ct, self.private_key_hex

    def decrypt(self, ciphertext, _key_material=None):
        n = self.point_len
        eph_bytes = ciphertext[:n]
        nonce = ciphertext[n:n + NONCE_LEN]
        ct = ciphertext[n + NONCE_LEN:]
        eph_pub = ec.EllipticCurvePublicKey.from_encoded_point(self.curve, eph_bytes)
        shared = self.key.exchange(ec.ECDH(), eph_pub)
        return AESGCM(_ecies_kdf(eph_bytes, shared)).decrypt(nonce, ct, None)


_OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                     algorithm=hashes.SHA256(), label=None)


class HybridRSACipher:
    """RSA-OAEP(SHA-256) wraps a random 256-bit key; AES-256-GCM encrypts the data.

    Output layout: [wrapped key (k bytes) | nonce | ciphertext | tag].
    """

    def __init__(self, key_size):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
        self.public_key = self.key.public_key()
        self.wrapped_len = (key_size + 7) // 8

    def encrypt(self, plaintext):
        sym_key = AESGCM.generate_key(bit_length=256)
        nonce = os.urandom(NONCE_LEN)
        ct = AESGCM(sym_key).encrypt(nonce, plaintext, None)
        wrapped = self.public_key.encrypt(sym_key, _OAEP)
        return wrapped + nonce + ct, None

    def decrypt(self, ciphertext, _key_material=None):
        n = self.wrapped_len
        wrapped = ciphertext[:n]
        nonce = ciphertext[n:n + NONCE_LEN]
        ct = ciphertext[n + NONCE_LEN:]
        sym_key = self.key.decrypt(wrapped, _OAEP)
        return AESGCM(sym_key).decrypt(nonce, ct, None)


def make_cipher(algorithm):
    """Create a cipher object for names such as AES-256, RSA-2048,
    HYBRID-RSA-2048 or ECC-secp256r1."""
    if algorithm.startswith("HYBRID-RSA-"):  # must be checked before "RSA-"
        return HybridRSACipher(int(algorithm.split("-")[2]))
    if algorithm.startswith("AES-"):
        return AESGCMCipher(int(algorithm.split("-")[1]))
    if algorithm.startswith("RSA-"):
        return ChunkedRSACipher(int(algorithm.split("-")[1]))
    if algorithm.startswith("ECC-"):
        return ECIESCipher(algorithm.split("-")[1])
    raise ValueError(f"unknown algorithm: {algorithm}")


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.route("/")
def health():
    """Readiness check used by the benchmark controller."""
    return jsonify(status="ok")


@app.route("/files", methods=["POST"])
def benchmark_file():
    """Encrypt and decrypt the uploaded file once and return both times [s]."""
    file = request.files.get("file")
    algorithm = request.form.get("algorithm", "")
    if not file:
        return jsonify(error="no file uploaded"), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_DIR, filename)
    file.save(path)
    with open(path, "rb") as f:
        data = f.read()

    try:
        cipher = make_cipher(algorithm)  # key generation: not timed
    except (ValueError, KeyError, IndexError):
        return jsonify(error=f"unknown algorithm: {algorithm}"), 400

    try:
        start = time.time()
        ciphertext, key_material = cipher.encrypt(data)
        enc_time = time.time() - start

        # Decryption verifies the GCM tag / OAEP padding; a failure raises
        # an exception and the request ends with HTTP 500.
        start = time.time()
        cipher.decrypt(ciphertext, key_material)
        dec_time = time.time() - start
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"{type(e).__name__}: {e}"), 500

    # Store the ciphertext, as during the measurements (outside the timed interval)
    out_name = f"{filename}_{int(time.time() * 1000)}.enc"
    with open(os.path.join(ENCRYPTED_DIR, out_name), "wb") as f:
        f.write(ciphertext)

    return jsonify(
        algorithm=algorithm,
        encryption_time_s=round(enc_time, 6),  # 1 us resolution, as in the dataset
        decryption_time_s=round(dec_time, 6),
    )


if __name__ == "__main__":
    # The measurements were performed with debug=True (development reloader
    # active). Set FLASK_DEBUG=0 to run without the reloader.
    app.run(host="0.0.0.0", port=5000, debug=os.environ.get("FLASK_DEBUG", "1") == "1")