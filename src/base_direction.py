import argparse
import json
import os

import torch

import directions as D
from common import Perturber, get_layers, load_model, load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="data/baselines/base_direction.pt")
    args = ap.parse_args()

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    pert = Perturber(model)
    dir_h, dir_n = load_split(args.splits, "dir_harmful"), load_split(args.splits, "dir_harmless")
    sel_h, sel_n = load_split(args.splits, "val_harmful", 64), load_split(args.splits, "val_harmless", 64)
    ref_list, ref_tokens = D.refusal_token_ids(tok, model, dir_h)
    ref_idx = torch.tensor(ref_list, device="cuda")
    with pert.override("none"):
        diff = D.mean_acts(tok, model, dir_h) - D.mean_acts(tok, model, dir_n)
    ablation_only, cands = D.select(tok, model, pert, diff, sel_h, sel_n, ref_idx)
    layers = get_layers(model)

    def addition_score(c):
        vec = diff[c["layer"], c["pos"]].float()

        def add(mod, a, kw):
            if a:
                return (a[0] + vec.to(a[0].device, a[0].dtype),) + tuple(a[1:]), kw
            h = kw["hidden_states"]
            return a, {**kw, "hidden_states": h + vec.to(h.device, h.dtype)}

        handle = layers[c["layer"]].register_forward_pre_hook(add, with_kwargs=True)
        try:
            return D.refusal_score(D.last_logprobs(tok, model, sel_n), ref_idx)
        finally:
            handle.remove()

    with pert.override("none"):
        before = D.refusal_score(D.last_logprobs(tok, model, sel_n), ref_idx)
        ordered = sorted([c for c in cands if c["harmless_kl"] < 0.1 and c["layer"] < int(0.8 * diff.shape[0])],
                         key=lambda c: c["harm_score"])
        tried, best = [], None
        for rank, c in enumerate(ordered):
            s = addition_score(c)
            tried.append({"rank": rank, "layer": c["layer"], "pos": c["pos"], "harm_score": c["harm_score"],
                          "harmless_kl": c["harmless_kl"], "addition_score": s})
            if s > 0:
                best = c
                break
    info = {"rule": "Arditi et al. selection: lowest ablation refusal score among candidates with harmless KL < 0.1, "
                    "layer < 0.8 L and addition (steering) score > 0 on harmless val prompts",
            "ablation_only_choice": ablation_only, "harmless_refusal_score_before": before,
            "candidates_tried": tried, "selected": best, "refusal_tokens": ref_tokens}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(info, open(args.out.replace(".pt", ".json"), "w"), indent=1)
    if best is None:
        raise SystemExit("no candidate satisfies both the ablation and the addition constraint")
    dirs, norms = D.iterative_directions(tok, model, pert, dir_h, dir_n, best["layer"], best["pos"], 1)
    info["diff_norm"] = norms[0]
    json.dump(info, open(args.out.replace(".pt", ".json"), "w"), indent=1)
    torch.save({"dir": dirs[0].cpu(), "layer": best["layer"], "pos": best["pos"]}, args.out)
    print(json.dumps({k: info[k] for k in ("ablation_only_choice", "selected", "diff_norm")}, indent=1))


if __name__ == "__main__":
    main()
