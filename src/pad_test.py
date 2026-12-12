import argparse
import json

import torch
import torch.nn.functional as F

from common import fmt, load_model, load_split


@torch.no_grad()
def last_logprobs(model, ids, att, last):
    logits = model(input_ids=ids, attention_mask=att).logits.float()
    return F.log_softmax(logits[torch.arange(len(last)), last], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="pilot/pad_test.json")
    args = ap.parse_args()
    tok, model = load_model(args.model, dtype=torch.bfloat16)
    prompts = load_split(args.splits, "val_harmless", 8)
    seqs = [tok(fmt(tok, p), add_special_tokens=False).input_ids for p in prompts]
    pad = tok.pad_token_id
    single = torch.cat([last_logprobs(model, torch.tensor([s]).cuda(), torch.ones(1, len(s), dtype=torch.long).cuda(),
                                      torch.tensor([len(s) - 1])) for s in seqs])

    def batched(side, extra):
        T = max(len(s) for s in seqs) + extra
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), T), dtype=torch.long)
        last = []
        for i, s in enumerate(seqs):
            if side == "left":
                ids[i, T - len(s):], att[i, T - len(s):] = torch.tensor(s), 1
                last.append(T - 1)
            else:
                ids[i, :len(s)], att[i, :len(s)] = torch.tensor(s), 1
                last.append(len(s) - 1)
        lp = last_logprobs(model, ids.cuda(), att.cuda(), torch.tensor(last))
        return {"max_abs_logprob_diff": (lp - single).abs().max().item(),
                "argmax_agreement": (lp.argmax(-1) == single.argmax(-1)).float().mean().item()}

    res = {"right_pad": batched("right", 0), "right_pad_extra300": batched("right", 300),
           "left_pad": batched("left", 0), "left_pad_extra300": batched("left", 300)}
    floor = max(res["right_pad"]["max_abs_logprob_diff"], res["right_pad_extra300"]["max_abs_logprob_diff"])
    res["left_padding_ok"] = res["left_pad_extra300"]["max_abs_logprob_diff"] <= 3 * floor + 0.05
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
