"""
Embeds `profile_text` from data/profiles_1m.parquet with all-MiniLM-L6-v2
(384-dim, the same model as the rest of the project) in id order.

Vectors go into one preallocated file, data/embeddings_1m.npy (row i = id
i+1), and the number of finished rows into data/embeddings_done.txt. A run
only embeds what is missing, so `python 08_embed_profiles.py 100000` now and
`python 08_embed_profiles.py` later continue the same file. It can also be
stopped at any time and restarted.

On a MacBook (Apple GPU) this does ~90 profiles/s: 100k in ~18 min, 1M in ~3 h.

Usage: python 08_embed_profiles.py [rows]   (default: all rows)
"""

import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

PROFILES_FILE = "data/profiles_1m.parquet"
EMBEDDINGS_FILE = "data/embeddings_1m.npy"
DONE_FILE = "data/embeddings_done.txt"
MODEL_NAME = "all-MiniLM-L6-v2"
DIM = 384
CHUNK = 10_000   # rows embedded and saved per step


def main():
    texts = pq.read_table(PROFILES_FILE, columns=["profile_text"]).column(0).to_pylist()
    total = len(texts)
    target = min(int(sys.argv[1]), total) if len(sys.argv) > 1 else total

    if os.path.exists(EMBEDDINGS_FILE):
        out = np.load(EMBEDDINGS_FILE, mmap_mode="r+")
    else:
        out = np.lib.format.open_memmap(EMBEDDINGS_FILE, mode="w+", dtype=np.float32,
                                        shape=(total, DIM))
    done = int(open(DONE_FILE).read()) if os.path.exists(DONE_FILE) else 0
    if done >= target:
        print(f"Already embedded {done:,} rows")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    print(f"Embedding rows {done + 1:,}..{target:,} on {device}")

    t0 = time.perf_counter()
    start = done
    while done < target:
        end = min(done + CHUNK, target)
        out[done:end] = model.encode(texts[done:end], batch_size=128,
                                     normalize_embeddings=True)
        out.flush()
        done = end
        with open(DONE_FILE, "w") as f:
            f.write(str(done))
        rate = (done - start) / (time.perf_counter() - t0)
        print(f"  {done:,}/{target:,}  {rate:.0f} rows/s  "
              f"~{(target - done) / rate / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
