#!/usr/bin/env python
"""tokenize / detokenize via the HF tokenizer of a model dir.

  python tok.py tokenize   --model DIR --in text.txt  --out ids.bin
  python tok.py detokenize --model DIR --in ids.bin   --out text.txt
ids are int32 little-endian (no BOS added; Qwen3 has no BOS in the chat template).
"""
import argparse, numpy as np
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenize", "detokenize"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--add-special", action="store_true")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.cmd == "tokenize":
        text = open(args.inp, encoding="utf-8").read()
        ids = tok(text, add_special_tokens=args.add_special).input_ids
        np.asarray(ids, dtype=np.int32).tofile(args.out)
        print(f"tokenize: {len(ids)} ids -> {args.out}")
    else:
        ids = np.fromfile(args.inp, dtype=np.int32)
        text = tok.decode(ids.tolist(), skip_special_tokens=False)
        open(args.out, "w", encoding="utf-8").write(text)
        print(f"detokenize: {len(ids)} ids -> {args.out}")


if __name__ == "__main__":
    main()
