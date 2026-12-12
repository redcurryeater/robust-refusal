import argparse
import json

import torch
import torch.nn.functional as F

from common import fmt, load_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test_harmless")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.gens, encoding="utf-8")]
    rows = [r for r in rows if "config" not in r or (r["config"] == "base" and r["split"] == args.split)][:args.n]
    tok, orig = load_model(args.original)
    _, cand = load_model(args.model)
    items = []
    for r in rows:
        p = tok(fmt(tok, r["prompt"]), add_special_tokens=False).input_ids
        a = tok(r["response"], add_special_tokens=False).input_ids
        items.append((p + a, len(p)))
    kl_sum = nll_sum = n_tok = 0.0
    for i in range(0, len(items), args.bs):
        batch = items[i:i + args.bs]
        T = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), T), tok.pad_token_id)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        mask = torch.zeros((len(batch), T), dtype=torch.bool)
        for j, (x, n_p) in enumerate(batch):
            ids[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
            mask[j, n_p - 1:len(x) - 1] = True
        ids, att, mask = ids.cuda(), att.cuda(), mask.cuda()
        lo = F.log_softmax(orig(input_ids=ids, attention_mask=att).logits[mask].float(), -1)
        lc = F.log_softmax(cand(input_ids=ids, attention_mask=att).logits[mask].float(), -1)
        tgt = ids[:, 1:][mask[:, :-1]]
        kl_sum += (lo.exp() * (lo - lc)).sum().item()
        nll_sum += -lc.gather(-1, tgt[:, None]).sum().item()
        n_tok += mask.sum().item()
    res = {"kl_to_original": kl_sum / n_tok, "nll_of_original_answers": nll_sum / n_tok, "n_tokens": int(n_tok),
           "n_prompts": len(items)}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
