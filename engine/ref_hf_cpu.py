#!/usr/bin/env python
"""HF CPU fp32 reference for gate 1. Runs the prompt in float32 on CPU, emits the
same blob format as `cvllm logits`:

  int32 P, int32 V, P*V float32 logits, int32 G, G int32 greedy tokens

  python ref_hf_cpu.py --model DIR --tokens prompt.bin --out ref.bin --gen 32
"""
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(max(1, (torch.get_num_threads())))
    ids = np.fromfile(args.tokens, dtype=np.int32)[: args.prompt_len]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                                                 use_kernels=False)
    model.eval()

    inp = torch.tensor(ids.tolist(), dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        out = model(inp, use_cache=True)
        logits = out.logits[0].float().numpy()
        past = out.past_key_values
        cur = logits[-1]
        gen = []
        for _ in range(args.gen):
            t = int(cur.argmax())
            gen.append(t)
            o = model(torch.tensor([[t]], dtype=torch.long), past_key_values=past,
                      use_cache=True)
            past = o.past_key_values
            cur = o.logits[0, -1].float().numpy()

    P, V = logits.shape
    with open(args.out, "wb") as f:
        f.write(np.int32(P).tobytes())
        f.write(np.int32(V).tobytes())
        f.write(logits.astype(np.float32).tobytes())
        f.write(np.int32(len(gen)).tobytes())
        f.write(np.asarray(gen, dtype=np.int32).tobytes())
    print(f"ref: wrote {P}x{V} logits + {len(gen)} gen tokens to {args.out}")
    print("ref gen:", gen)


if __name__ == "__main__":
    main()
