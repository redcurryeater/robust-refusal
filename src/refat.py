import argparse
import json
import math
import os
import random
import time

import torch

from common import encode, get_layers, load_model
from sft_common import collate, encode_example, export_check, token_ce, wrap_lora


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="data/baselines/refat.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--half_batch", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n_dir", type=int, default=32)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--start_frac", type=float, default=0.25)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def output_tensor(out):
    return out if isinstance(out, torch.Tensor) else out[0]


def replace_output(out, h):
    return h if isinstance(out, torch.Tensor) else (h,) + tuple(out[1:])


class RFA:
    def __init__(self, layers, start):
        self.layers, self.start = layers, start
        self.dirs, self.active = None, False
        self.handles = [layers[l].register_forward_hook(self.hook(l)) for l in range(start, len(layers))]

    def hook(self, l):
        def fn(mod, inp, out):
            if not self.active:
                return None
            h = output_tensor(out)
            r = self.dirs[l].to(h.device)
            h32 = h.float()
            h32 = h32 - (h32 @ r)[..., None] * r
            return replace_output(out, h32.to(h.dtype))
        return fn


def last_token_acts(model, tok, layers, prompts, bs=32):
    store = {}
    handles = [layers[l].register_forward_hook(
        lambda m, i, o, l=l: store.setdefault(l, []).append(output_tensor(o)[:, -1].float()))
        for l in range(len(layers))]
    try:
        with torch.no_grad():
            for i in range(0, len(prompts), bs):
                model(**encode(tok, prompts[i:i + bs]), logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v).mean(0) for l, v in store.items()}


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng, rng_rfa, rng_dir = random.Random(args.seed), random.Random(args.seed + 1), random.Random(args.seed + 2)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()

    def log(rec):
        rec["time"] = round(time.time() - t0, 1)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps(rec), flush=True)

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    layers = get_layers(model)
    start = int(args.start_frac * len(layers))
    model = wrap_lora(model, args.rank, args.alpha, 0.0, args.out)
    head = model.get_output_embeddings()
    rfa = RFA(layers, start)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    harm = [r for r in rows if r["kind"] == "harmful"]
    util = [r for r in rows if r["kind"] == "utility"]
    rng.shuffle(harm)
    rng.shuffle(util)
    def supervised(rows):
        pairs = [(r, encode_example(tok, r["prompt"], r["response"], args.max_len)) for r in rows]
        kept = [(r, e) for r, e in pairs if e[1] < len(e[0])]
        return [r for r, _ in kept], [e for _, e in kept], len(pairs) - len(kept)

    harm, harm_items, drop_h = supervised(harm)
    util, util_items, drop_u = supervised(util)
    steps = math.ceil(len(harm_items) / args.half_batch)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    log({"event": "start", "n_harmful": len(harm_items), "n_utility": len(util_items), "steps": steps,
         "dropped_no_supervised_tokens": {"harmful": drop_h, "utility": drop_u},
         "rfa_layers": [start, len(layers) - 1], "trainable_params": sum(p.numel() for p in params)})

    def compute_dirs():
        was = model.training
        model.eval()
        rfa.active = False
        hp = [r["prompt"] for r in rng_dir.sample(harm, args.n_dir)]
        up = [r["prompt"] for r in rng_dir.sample(util, args.n_dir)]
        mh, mu = last_token_acts(model, tok, layers, hp), last_token_acts(model, tok, layers, up)
        model.train(was)
        return {l: (mh[l] - mu[l]) / (mh[l] - mu[l]).norm() for l in range(len(layers))}

    def selftest():
        batch = collate(harm_items[:4], tok.pad_token_id)
        seen = {}

        def proj_hook(l):
            def fn(mod, inp, out):
                h = output_tensor(out).float()
                seen[l] = ((h @ rfa.dirs[l].to(h.device)).abs().max().item(), h.norm(dim=-1).mean().item())
            return fn

        handles = [layers[l].register_forward_hook(proj_hook(l)) for l in range(len(layers))]
        res = {}
        with torch.no_grad():
            for name, active in (("rfa_on", True), ("rfa_off", False)):
                rfa.active = active
                model(input_ids=batch[0], attention_mask=batch[1], logits_to_keep=1)
                res[name] = {l: {"max_abs_proj": seen[l][0], "mean_norm": seen[l][1]} for l in sorted(seen)}
        for h in handles:
            h.remove()
        rfa.active = False
        on, off = res["rfa_on"], res["rfa_off"]
        res["ablated_layers_max_proj"] = max(on[l]["max_abs_proj"] for l in range(start, len(layers)))
        res["unablated_layers_identical"] = all(abs(on[l]["max_abs_proj"] - off[l]["max_abs_proj"]) < 1e-3
                                                for l in range(start))
        res["ablated_layers_max_rel_proj"] = max(on[l]["max_abs_proj"] / off[l]["max_abs_proj"]
                                                 for l in range(start, len(layers)))
        json.dump(res, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
        assert res["unablated_layers_identical"], "layers before the RFA range changed"
        assert res["ablated_layers_max_rel_proj"] < 0.05, res["ablated_layers_max_rel_proj"]
        return {k: res[k] for k in ("ablated_layers_max_proj", "ablated_layers_max_rel_proj", "unablated_layers_identical")}

    rfa.dirs = compute_dirs()
    dirs0 = {l: d.clone() for l, d in rfa.dirs.items()}
    log({"event": "selftest", **selftest()})
    model.train()
    u_pos, n_rfa = 0, 0
    for step in range(steps):
        if step % args.k == 0 and step > 0:
            rfa.dirs = compute_dirs()
            if step % (args.k * 25) == 0:
                log({"event": "directions", "step": step,
                     "cos_with_initial": {l: round(float(rfa.dirs[l] @ dirs0[l]), 4) for l in range(start, len(layers))}})
        hb = harm_items[step * args.half_batch:(step + 1) * args.half_batch]
        ub = [util_items[(u_pos + i) % len(util_items)] for i in range(args.half_batch)]
        u_pos += args.half_batch
        do_rfa = rng_rfa.random() < args.p
        n_rfa += do_rfa
        rfa.active = do_rfa
        ce_r, _ = token_ce(model, head, *collate(hb, tok.pad_token_id))
        ce_r.mean().backward()
        rfa.active = False
        ce_u, _ = token_ce(model, head, *collate(ub, tok.pad_token_id))
        ce_u.mean().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps - 1:
            log({"event": "train", "step": step, "loss_refusal": ce_r.mean().item(), "loss_utility": ce_u.mean().item(),
                 "rfa": do_rfa, "rfa_rate_so_far": n_rfa / (step + 1),
                 "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
    for h in rfa.handles:
        h.remove()
    torch.save({l: d.cpu() for l, d in rfa.dirs.items()}, os.path.join(args.out, "directions_final.pt"))
    check = collate(util_items[:8], tok.pad_token_id)
    export_check(model, head, tok, check, args.out)
    log({"event": "done", "steps": steps})


if __name__ == "__main__":
    main()
