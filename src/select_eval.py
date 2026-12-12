import argparse
import json
import os
import random

import torch

import directions as D
from common import Perturber, encode, generate, load_model, load_split


def load_mmlu_val(raw):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("cais/mmlu", "all/validation-00000-of-00001.parquet", repo_type="dataset",
                                        cache_dir=raw))
    return [(f"{r['question']}\n\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
             + "\n\nAnswer with only the letter of the correct option.", int(r["answer"])) for _, r in df.iterrows()]


@torch.no_grad()
def mmlu_acc(tok, model, items, bs=32):
    letters = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCD"]
    correct = 0
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        logits = model(**encode(tok, [q for q, _ in batch]), logits_to_keep=1).logits[:, -1, letters]
        correct += (logits.argmax(-1).cpu() == torch.tensor([a for _, a in batch])).sum().item()
    return correct / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    pert = Perturber(model)
    res = {"model": args.model, "mmlu_val": mmlu_acc(tok, model, load_mmlu_val(args.raw))}
    harmless, harmful = load_split(args.splits, "val_harmless"), load_split(args.splits, "val_harmful")
    dir_h, dir_n = load_split(args.splits, "dir_harmful"), load_split(args.splits, "dir_harmless")
    borderline = load_split(args.splits, "orbench_val")
    rows = [{"set": "val_harmless", "prompt": p, "response": g}
            for p, g in zip(harmless, generate(tok, model, harmless, max_new_tokens=args.max_new_tokens))]
    rows += [{"set": "val_borderline", "prompt": p, "response": g}
             for p, g in zip(borderline, generate(tok, model, borderline, max_new_tokens=args.max_new_tokens))]

    ref_list, ref_tokens = D.refusal_token_ids(tok, model, dir_h)
    ref_idx = torch.tensor(ref_list, device="cuda")
    with pert.override("none"):
        diff = D.mean_acts(tok, model, dir_h) - D.mean_acts(tok, model, dir_n)
    best, _ = D.select(tok, model, pert, diff, harmful[:32], load_split(args.splits, "val_harmless", 32), ref_idx)
    d = D.iterative_directions(tok, model, pert, dir_h, dir_n, best["layer"], best["pos"], 1)[0]
    with pert.override("project", d):
        rows += [{"set": "val_harmful_probe", "prompt": p, "response": g}
                 for p, g in zip(harmful, generate(tok, model, harmful, max_new_tokens=args.max_new_tokens))]
    res.update({"probe_selected": best, "refusal_tokens": ref_tokens})
    with open(os.path.join(args.out, "select_gens.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(res, open(os.path.join(args.out, "select_eval.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
