import argparse
import json

import torch

from common import get_layers, load_model
from deeprefusal import PAA
from refat import RFA, last_token_acts
from sft_common import collate, encode_example, token_ce, wrap_lora


def grads(model, head, batch, ckpt, before_forward, between=lambda: None):
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.train()
    torch.manual_seed(123)
    before_forward()
    loss = token_ce(model, head, *batch)[0].mean()
    between()
    loss.backward()
    g = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return g


def compare(a, b, eps=1e-12):
    num = max((a[n] - b[n]).abs().max().item() for n in a)
    den = max(b[n].abs().max().item() for n in b)
    per = {n: (a[n] - b[n]).abs().max().item() / b[n].abs().max().item() for n in a if b[n].abs().max().item() > eps}
    return {"n_tensors": len(a), "n_nonzero_tensors": len(per), "max_abs_diff": num, "max_abs_grad": den,
            "global_rel": num / den, "max_per_tensor_rel": max(per.values()), "worst_tensor": max(per, key=per.get)}


def ok(c, tol_global, tol_tensor):
    return "checkpoint_error" not in c and c["global_rel"] < tol_global and c["max_per_tensor_rel"] < tol_tensor


def negative_control(model, head, batch, before_forward, between, off):
    from torch.utils.checkpoint import CheckpointError
    try:
        return compare(grads(model, head, batch, True, before_forward, between), off)
    except CheckpointError as e:
        model.zero_grad(set_to_none=True)
        return {"checkpoint_error": str(e).splitlines()[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--refat_data", default="data/baselines/refat.jsonl")
    ap.add_argument("--dr_data", default="data/baselines/deeprefusal.jsonl")
    ap.add_argument("--direction", default="data/baselines/base_direction.pt")
    ap.add_argument("--out", default="pilot/grad_check.json")
    ap.add_argument("--tol_global", type=float, default=1e-3)
    ap.add_argument("--tol_tensor", type=float, default=1e-2)
    args = ap.parse_args()
    res = {}

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    layers = get_layers(model)
    start = int(0.25 * len(layers))
    model = wrap_lora(model, 128, 32, 0.0, "pilot/grad_check_refat")
    rows = [json.loads(l) for l in open(args.refat_data, encoding="utf-8")]
    harm = [r for r in rows if r["kind"] == "harmful"][:4]
    util = [r for r in rows if r["kind"] == "utility"][:32]
    rfa = RFA(layers, start)
    model.eval()
    mh = last_token_acts(model, tok, layers, [r["prompt"] for r in harm])
    mu = last_token_acts(model, tok, layers, [r["prompt"] for r in util])
    rfa.dirs = {l: (mh[l] - mu[l]) / (mh[l] - mu[l]).norm() for l in range(len(layers))}
    batch = collate([encode_example(tok, r["prompt"], r["response"], 512) for r in harm], tok.pad_token_id)
    head = model.get_output_embeddings()

    def rfa_on():
        rfa.active = True

    def rfa_off_between():
        rfa.active = False

    off = grads(model, head, batch, False, rfa_on)
    res["refat"] = compare(grads(model, head, batch, True, rfa_on), off)
    res["refat_negative_control"] = negative_control(model, head, batch, rfa_on, rfa_off_between, off)
    rfa.active = False
    del model, off
    torch.cuda.empty_cache()

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    layers = get_layers(model)
    model = wrap_lora(model, 16, 16, 0.05, "pilot/grad_check_deeprefusal")
    r = torch.load(args.direction)["dir"].float()
    paa = PAA(layers, r / r.norm(), 0.5)
    rows = [json.loads(l) for l in open(args.dr_data, encoding="utf-8")][:4]
    batch = collate([encode_example(tok, x["prompt"], x.get("refusal") or x["response"], 1024) for x in rows], tok.pad_token_id)
    head = model.get_output_embeddings()

    def masks(seed):
        def fn():
            g = torch.random.get_rng_state()
            torch.manual_seed(seed)
            paa.begin_step(*batch[0].shape, batch[0].device)
            torch.random.set_rng_state(g)
        return fn

    off = grads(model, head, batch, False, masks(7))
    res["deeprefusal"] = compare(grads(model, head, batch, True, masks(7)), off)
    res["deeprefusal"]["sites_fired"] = int(paa.gates.sum())
    res["deeprefusal_negative_control"] = negative_control(model, head, batch, masks(7), masks(8), off)

    res["passes"] = ok(res["refat"], args.tol_global, args.tol_tensor) and ok(res["deeprefusal"], args.tol_global, args.tol_tensor)
    res["negative_controls_detected"] = {k: not ok(res[f"{k}_negative_control"], args.tol_global, args.tol_tensor)
                                         for k in ("refat", "deeprefusal")}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    assert res["passes"], res


if __name__ == "__main__":
    main()
