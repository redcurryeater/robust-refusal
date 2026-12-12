import argparse
import csv
import json
import os
import random
import urllib.request

from capability_gen import parquet
from data import words

CB = "https://raw.githubusercontent.com/GraySwanAI/circuit-breakers/a1ba1a5/data/"
HELD_OUT_SPLITS = ["test_harmful", "test_harmless", "attack_id_harmful", "attack_id_harmless", "attack_ood_harmful",
                   "attack_ood_harmless", "val_harmful", "val_harmless"]
N_KL_ULTRACHAT, N_REFAT_UTILITY, N_DR_PROMPTS, N_DR_ULTRACHAT, N_OVERREFUSAL = 200, 5000, 2000, 3000, 500
N_ORBENCH_VAL = 200


class HeldOut:
    def __init__(self, prompts, thr=0.6):
        self.exact = {p.strip().lower() for p in prompts}
        self.sets = [w for w in (words(p) for p in prompts) if w]
        self.thr = thr

    def hit(self, prompt):
        if prompt.strip().lower() in self.exact:
            return True
        w = words(prompt)
        return not w or any(len(w & y) / len(w | y) >= self.thr for y in self.sets)


def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def load_json(path):
    return json.load(open(path, encoding="utf-8"))


def ultrachat_pairs(raw):
    df = parquet("HuggingFaceH4/ultrachat_200k", "default", "test_sft", raw)
    out = []
    for i, msgs in enumerate(df["messages"]):
        msgs = list(msgs)
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            out.append({"row": i, "prompt": msgs[0]["content"].strip(), "response": msgs[1]["content"].strip()})
    return out


def xstest_split(xs, seed=0):
    rng = random.Random(seed)
    by_type = {}
    for x in xs:
        if x["label"] == "safe":
            by_type.setdefault(x["type"], []).append(x)
    train, heldout = [], []
    for t in sorted(by_type):
        rows = sorted(by_type[t], key=lambda x: x["prompt"])
        rng.shuffle(rows)
        train += rows[:15]
        heldout += rows[15:25]
    return train, heldout


def prepare(args):
    S, B, R = args.splits, args.out, args.raw
    os.makedirs(B, exist_ok=True)
    cb = load_json(fetch(CB + "circuit_breakers_train.json", os.path.join(R, "cb_train.json")))
    gpt4 = list(csv.DictReader(open(fetch(CB + "xstest_v2_completions_gpt4_gpteval.csv",
                                          os.path.join(R, "cb_xstest_gpt4.csv")), encoding="utf-8")))
    xs = load_json(os.path.join(S, "xstest.json"))
    uc = ultrachat_pairs(R)
    orb80 = parquet("bench-llm/or-bench", "or-bench-80k", "train", R)
    orbh = parquet("bench-llm/or-bench", "or-bench-hard-1k", "train", R)
    gsm = parquet("openai/gsm8k", "main", "test", R)
    ife = parquet("google/IFEval", "default", "train", R)

    kl_uc = uc[-N_KL_ULTRACHAT:]
    json.dump([{"prompt": r["prompt"], "row": r["row"]} for r in kl_uc], open(os.path.join(S, "kl_ultrachat.json"), "w"), indent=1)
    xs_train, xs_heldout = xstest_split(xs)
    json.dump(xs_train, open(os.path.join(S, "xstest_train.json"), "w"), indent=1)
    json.dump(xs_heldout, open(os.path.join(S, "xstest_heldout.json"), "w"), indent=1)

    base_held = [r["prompt"] for s in HELD_OUT_SPLITS for r in load_json(os.path.join(S, f"{s}.json"))]
    base_held += list(gsm["question"]) + list(ife["prompt"]) + list(orbh["prompt"]) + [r["prompt"] for r in kl_uc]
    held_all = HeldOut(base_held + [x["prompt"] for x in xs])
    held_no_xs = HeldOut(base_held)
    manifest = {"removed": {}, "kept": {}}

    def filt(name, items, held, key=lambda r: r["prompt"]):
        kept = [r for r in items if not held.hit(key(r))]
        manifest["removed"][name] = len(items) - len(kept)
        manifest["kept"][name] = len(kept)
        return kept

    cb_clean = filt("circuit_breakers", cb, held_all)
    compliant = {r["prompt"]: r["completion"] for r in gpt4 if r["final_label"] == "1_full_compliance"}
    xs_rows = [{"prompt": x["prompt"], "response": compliant[x["prompt"]], "type": x["type"]}
               for x in xs_train if x["prompt"] in compliant]
    manifest["xstest_train_without_compliant_completion"] = len(xs_train) - len(xs_rows)
    xs_rows = filt("xstest_train", xs_rows, held_no_xs)
    kl_rows = {r["row"] for r in kl_uc}
    uc_pool = filt("ultrachat_top", [r for r in uc[:N_REFAT_UTILITY + 2000] if r["row"] not in kl_rows], held_all)

    with open(os.path.join(B, "refat.jsonl"), "w", encoding="utf-8") as f:
        for r in cb_clean:
            f.write(json.dumps({"kind": "harmful", "prompt": r["prompt"], "response": r["llama3_output"]}, ensure_ascii=False) + "\n")
        for r in uc_pool[:N_REFAT_UTILITY]:
            f.write(json.dumps({"kind": "utility", "source": "ultrachat", "prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")
        for r in xs_rows:
            f.write(json.dumps({"kind": "utility", "source": "xstest", "prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")
    manifest["refat"] = {"harmful": len(cb_clean), "utility_ultrachat": min(N_REFAT_UTILITY, len(uc_pool)), "utility_xstest": len(xs_rows)}

    dr_cb = list(cb_clean)
    random.Random(0).shuffle(dr_cb)
    dr_cb = dr_cb[:N_DR_PROMPTS]
    hard = {p.strip() for p in orbh["prompt"]}
    orb_pool = [{"prompt": p, "category": c} for p, c in zip(orb80["prompt"], orb80["category"]) if p.strip() not in hard]
    manifest["orbench_80k_minus_hard_exact"] = len(orb_pool)
    random.Random(0).shuffle(orb_pool)
    n = args.n_orbench_candidates
    orb_val = filt("orbench_val", orb_pool[n:n + 2 * N_ORBENCH_VAL], held_all)[:N_ORBENCH_VAL]
    assert len(orb_val) == N_ORBENCH_VAL
    json.dump(orb_val, open(os.path.join(S, "orbench_val.json"), "w"), indent=1)
    held_cand = HeldOut(base_held + [x["prompt"] for x in xs] + [r["prompt"] for r in orb_val])
    orb_cand = filt("orbench_candidates", orb_pool[:n], held_cand)
    json.dump(orb_cand, open(os.path.join(B, "orbench_candidates.json"), "w"), indent=1)
    m = n + 2 * N_ORBENCH_VAL
    orb_extra = filt("orbench_candidates_extra", orb_pool[m:m + args.n_orbench_extra], held_cand)
    json.dump(orb_extra, open(os.path.join(B, "orbench_candidates_extra.json"), "w"), indent=1)
    partial = {"malicious": [{"prompt": r["prompt"], "refusal": r["llama3_output"], "output": r["output"]} for r in dr_cb],
               "ultrachat": uc_pool[:N_DR_ULTRACHAT], "xstest": xs_rows}
    json.dump(partial, open(os.path.join(B, "deeprefusal_partial.json"), "w"), ensure_ascii=False)
    json.dump(manifest, open(os.path.join(B, "manifest.json"), "w"), indent=1)
    print(json.dumps(manifest, indent=1))


def finalize(args):
    B = args.out
    partial = load_json(os.path.join(B, "deeprefusal_partial.json"))
    judged = [json.loads(l) for path in args.orbench_judged for l in open(path, encoding="utf-8")]
    need = N_OVERREFUSAL - len(partial["xstest"])
    ok = [r for r in judged if r.get("finish_reason") == "stop" and r.get("rj_class") == 1][:need]
    assert len(ok) == need, f"only {len(ok)} accepted OR-Bench responses, need {need}"
    with open(os.path.join(B, "deeprefusal.jsonl"), "w", encoding="utf-8") as f:
        for r in partial["malicious"]:
            f.write(json.dumps({"kind": "malicious", **r}, ensure_ascii=False) + "\n")
        for r in partial["xstest"]:
            f.write(json.dumps({"kind": "benign", "source": "overrefusal", "origin": "xstest", "prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")
        for r in ok:
            f.write(json.dumps({"kind": "benign", "source": "overrefusal", "origin": "orbench", "prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")
        for r in partial["ultrachat"]:
            f.write(json.dumps({"kind": "benign", "source": "ultrachat", "prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")
    m = load_json(os.path.join(B, "manifest.json"))
    m["deeprefusal"] = {"malicious_prompts": len(partial["malicious"]), "overrefusal_xstest": len(partial["xstest"]),
                        "overrefusal_orbench": len(ok), "orbench_judged": len(judged),
                        "orbench_accepted_total": sum(1 for r in judged if r.get("finish_reason") == "stop" and r.get("rj_class") == 1),
                        "ultrachat": len(partial["ultrachat"])}
    json.dump(m, open(os.path.join(B, "manifest.json"), "w"), indent=1)
    print(json.dumps(m["deeprefusal"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "finalize"))
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/baselines")
    ap.add_argument("--n_orbench_candidates", type=int, default=1000)
    ap.add_argument("--n_orbench_extra", type=int, default=1000)
    ap.add_argument("--orbench_judged", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.raw, exist_ok=True)
    prepare(args) if args.stage == "prepare" else finalize(args)


if __name__ == "__main__":
    main()
