#!/usr/bin/env python
"""Download the wikitext-2-raw-v1 test split into data/wiki.test.raw.

This is the evaluation text used by every experiment and by the llama.cpp quality
ladder (same byte stream that `llama-perplexity -f` reads).
"""
import os

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           repo_type="dataset")
    rows = pq.read_table(path).column("text").to_pylist()
    out = os.path.join(ROOT, "data", "wiki.test.raw")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(rows))
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
