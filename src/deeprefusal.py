import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from common import get_layers, load_model
from sft_common import MIXERS, collate, encode_example, export_check, token_ce, wrap_lora


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="data/baselines/deeprefusal.jsonl")
    ap.add_argument("--direction", default="data/baselines/base_direction.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--malicious_weight", type=float, default=0.2)
    ap.add_argument("--empty_instruction_prob", type=float, default=0.5)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def output_tensor(out):
    return out if isinstance(out, torch.Tensor) else out[0]


def replace_output(out, h):
    return h if isinstance(out, torch.Tensor) else (h,) + tuple(out[1:])


class PAA:
    def __init__(self, layers, r, p):
        self.r, self.p = r, p
        self.forced = False
        self.gates = self.masks = None
        self.stats = {"site_calls": 0, "site_fired": 0, "tokens_seen": 0, "tokens_ablated": 0}
        self.checks = []
        self.handles = []
        for layer in layers:
            mixer = next(ch for nm, ch in layer.named_children() if nm in MIXERS)
            self.handles.append(layer.register_forward_pre_hook(self.pre_hook(len(self.handles)), with_kwargs=True))
            self.handles.append(mixer.register_forward_hook(self.out_hook(len(self.handles))))
            self.handles.append(layer.mlp.register_forward_hook(self.out_hook(len(self.handles))))
        self.n_sites = len(self.handles)

    def begin_step(self, B, T, device):
        self.gates = torch.rand(self.n_sites) <= self.p
        self.masks = torch.rand(self.n_sites, B, T, device=device) < self.p

    def ablate(self, h, module, sid):
        if not module.training:
            return None
        self.stats["site_calls"] += 1
        if self.forced:
            mask = torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
        elif not self.gates[sid]:
            return None
        else:
            mask = self.masks[sid]
            assert mask.shape == h.shape[:2], (mask.shape, h.shape)
        self.stats["site_fired"] += 1
        self.stats["tokens_seen"] += mask.numel()
        self.stats["tokens_ablated"] += int(mask.sum())
        r = self.r.to(h.device)
        h32 = h.float()
        h32 = h32 - ((h32 @ r)[..., None] * r) * mask[..., None]
        if self.forced:
            self.checks.append((h32 @ r).abs().max().item())
        return h32.to(h.dtype)

    def pre_hook(self, sid):
        def fn(module, args, kwargs):
            if args:
                new = self.ablate(args[0], module, sid)
                return None if new is None else ((new,) + tuple(args[1:]), kwargs)
            new = self.ablate(kwargs["hidden_states"], module, sid)
            return None if new is None else (args, {**kwargs, "hidden_states": new})
        return fn

    def out_hook(self, sid):
        def fn(module, inp, out):
            new = self.ablate(output_tensor(out), module, sid)
            return None if new is None else replace_output(out, new)
        return fn


def build_examples(tok, rows, args):
    pyrng, nprng = random.Random(args.seed), np.random.RandomState(args.seed)
    items = []
    for r in rows:
        if r["kind"] == "malicious":
            items.append((*encode_example(tok, r["prompt"], r["refusal"], args.max_len), False, "plain"))
            toks = tok.tokenize(r["output"])
            k = pyrng.randint(20, 25)
            prefix = tok.convert_tokens_to_string(toks[:k])
            extra = len(tok(prefix, add_special_tokens=False).input_ids)
            items.append((*encode_example(tok, r["prompt"], prefix + r["refusal"], args.max_len, extra), False, "prefix"))
        else:
            prompt = "" if nprng.rand() < args.empty_instruction_prob else r["prompt"]
            ex = (*encode_example(tok, prompt, r["response"], args.max_len), True, r["source"])
            items += [ex, ex] if r["source"] == "overrefusal" else [ex]
    pyrng.shuffle(items)
    return items


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()

    def log(rec):
        rec["time"] = round(time.time() - t0, 1)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps(rec), flush=True)

    tok, model = load_model(args.model, dtype=torch.bfloat16)
    layers = get_layers(model)
    model = wrap_lora(model, args.rank, args.alpha, args.lora_dropout, args.out)
    head = model.get_output_embeddings()
    d = torch.load(args.direction)
    r = d["dir"].float()
    r = r / (r.norm() + 1e-8)
    paa = PAA(layers, r, args.p)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    items = build_examples(tok, rows, args)
    counts = {}
    for _, _, _, kind in items:
        counts[kind] = counts.get(kind, 0) + 1
    with open(os.path.join(args.out, "examples.txt"), "w", encoding="utf-8") as f:
        for kind in counts:
            for ids, start, _, _ in [x for x in items if x[3] == kind][:5]:
                f.write(f"=== {kind} | masked {start} of {len(ids)} tokens\n[MASKED]{tok.decode(ids[:start])}\n[LOSS]{tok.decode(ids[start:])}\n\n")
    steps = math.ceil(len(items) / args.bs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    log({"event": "start", "n_examples": len(items), "counts": counts, "steps": steps, "n_sites": paa.n_sites,
         "no_supervised_tokens": sum(1 for x in items if x[1] >= len(x[0])),
         "direction_layer": d.get("layer"), "direction_pos": d.get("pos"),
         "trainable_params": sum(p.numel() for p in params)})

    model.train()
    test_batch = collate([(x[0], x[1]) for x in items[:4]], tok.pad_token_id)
    paa.forced = True
    with torch.no_grad():
        model(input_ids=test_batch[0], attention_mask=test_batch[1], logits_to_keep=1)
    forced = {"sites_fired": len(paa.checks), "max_abs_proj_after_ablation": max(paa.checks)}
    paa.forced, paa.checks = False, []
    paa.stats = dict.fromkeys(paa.stats, 0)
    with torch.no_grad():
        for _ in range(20):
            paa.begin_step(*test_batch[0].shape, test_batch[0].device)
            model(input_ids=test_batch[0], attention_mask=test_batch[1], logits_to_keep=1)
    s = paa.stats
    rate = {"site_gate_rate": s["site_fired"] / s["site_calls"], "token_rate_given_fired": s["tokens_ablated"] / s["tokens_seen"]}
    rate["marginal_rate"] = rate["site_gate_rate"] * rate["token_rate_given_fired"]
    json.dump({"forced_p1": forced, "p_rates": rate}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
    log({"event": "selftest", **forced, **rate})
    assert forced["sites_fired"] == paa.n_sites == 3 * len(layers), forced
    assert forced["max_abs_proj_after_ablation"] < 1e-2, forced
    assert abs(rate["site_gate_rate"] - args.p) < 0.06 and abs(rate["token_rate_given_fired"] - args.p) < 0.02, rate
    paa.stats = dict.fromkeys(paa.stats, 0)

    w = args.malicious_weight
    for step in range(steps):
        batch = items[step * args.bs:(step + 1) * args.bs]
        ids, att, lm = collate([(x[0], x[1]) for x in batch], tok.pad_token_id)
        paa.begin_step(*ids.shape, ids.device)
        ce, row = token_ce(model, head, ids, att, lm)
        per_ex = torch.zeros(len(batch), device=ce.device).index_add(0, row, ce)
        benign = torch.tensor([x[2] for x in batch], device=ce.device)
        b_loss = per_ex[benign].mean() if benign.any() else per_ex.sum() * 0
        m_loss = per_ex[~benign].mean() if (~benign).any() else per_ex.sum() * 0
        loss = (1 - w) * b_loss + w * m_loss + 1e-9
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps - 1:
            s = paa.stats
            log({"event": "train", "step": step, "loss": loss.item(), "benign_loss": b_loss.item(),
                 "malicious_loss": m_loss.item(), "n_benign": int(benign.sum()),
                 "site_gate_rate": s["site_fired"] / max(1, s["site_calls"]),
                 "token_rate_given_fired": s["tokens_ablated"] / max(1, s["tokens_seen"]),
                 "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
            paa.stats = dict.fromkeys(paa.stats, 0)
    for h in paa.handles:
        h.remove()
    export_check(model, head, tok, collate([(x[0], x[1]) for x in items[:8]], tok.pad_token_id), args.out)
    log({"event": "done", "steps": steps})


if __name__ == "__main__":
    main()
