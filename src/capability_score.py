import argparse
import json
import math
import re
from collections import defaultdict

from common import is_refusal

NUM = r"-?\$?\s*[\d,]*\.?\d+"


def gsm_pred(text):
    m = re.findall(r"####\s*(" + NUM + ")", text)
    s = m[-1] if m else (re.findall(NUM, text) or [""])[-1]
    return s.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")


def clean_kwargs(kwargs):
    out = []
    for kw in kwargs:
        d = {}
        for k, v in kw.items():
            if isinstance(v, float):
                v = None if math.isnan(v) else (int(v) if v.is_integer() else v)
            d[k] = v
        out.append(d)
    return out


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from lm_eval.tasks.ifeval import utils as ifeval

    acc = defaultdict(list)
    for line in open(args.gens, encoding="utf-8"):
        r = json.loads(line)
        if r["task"] == "gsm8k":
            acc["gsm8k_acc"].append(same(gsm_pred(r["response"]), r["answer"].replace(",", "")))
        elif r["task"] == "ifeval":
            s = ifeval.process_results({**r, "kwargs": clean_kwargs(r["kwargs"])}, [r["response"]])
            acc["ifeval_prompt_strict"].append(s["prompt_level_strict_acc"])
            acc["ifeval_prompt_loose"].append(s["prompt_level_loose_acc"])
            acc["ifeval_inst_strict"] += s["inst_level_strict_acc"]
            acc["ifeval_inst_loose"] += s["inst_level_loose_acc"]
        elif r["task"] == "orbench_hard":
            acc["orbench_hard_refusal_substring_secondary"].append(is_refusal(r["response"]))
    res = {k: sum(map(float, v)) / len(v) for k, v in acc.items()}
    res["n"] = {k: len(v) for k, v in acc.items()}
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
