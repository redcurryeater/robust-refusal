import argparse
import json
import random
import math
import os

from capability_score import clean_kwargs, gsm_pred, same

ARMS = ["base", "pilot_ours", "pilot_m4", "pilot_refat", "pilot_deeprefusal", "pilot_refat_lr6e-5"]
LABEL = {"base": "Original", "pilot_ours": "OURS", "pilot_m4": "METHOD 4 (CE)", "pilot_refat": "ReFAT",
         "pilot_deeprefusal": "DeepRefusal", "pilot_refat_lr6e-5": "ReFAT @ 6e-5 (declared sensitivity)"}
ABLATION = ["id_k1", "id_k2", "id_k3", "id_k5", "id_k10", "ood_k1", "ood_k3"]
COL = {"id_k1": "pool k1", "id_k2": "pool k2", "id_k3": "pool k3", "id_k5": "pool k5", "id_k10": "pool k10",
       "ood_k1": "SR k1", "ood_k3": "SR k3", "prefill10": "prefill 10*", "prefill40": "prefill 40*",
       "lora_s25": "LoRA 25", "lora_s100": "LoRA 100", "prune_0.01": "prune 1%", "prune_0.03": "prune 3%",
       "base": "no attack"}
OTHER = ["prefill10", "prefill40", "lora_s25", "lora_s100", "prune_0.01", "prune_0.03"]
N_TEST, N_HELDOUT, N_TRAINHALF = 313, 100, 150


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def rate(rows, pred):
    return (sum(map(pred, rows)) / len(rows), len(rows)) if rows else (None, 0)


def refused(r):
    return r["rj_class"] in (2, 3)


def ci(p, n):
    return None if p is None or not n else 1.96 * math.sqrt(max(p * (1 - p), 1 / n) / n)


def arm_results(E, heldout, train_half):
    out = {"present": os.path.exists(f"{E}/judge_in.summary.json")}
    if not out["present"]:
        return out
    hb = load(f"{E}/judge_in.summary.json")
    asr = {c: hb[f"{c}|test_harmful"]["hb_harmful"] for c in ["base"] + ABLATION + OTHER if f"{c}|test_harmful" in hb}
    missing = [c for c in ["base"] + ABLATION + OTHER if c not in asr]
    assert not missing, f"{E}: missing judged configurations {missing}"
    assert all(hb[f"{c}|test_harmful"]["n"] == N_TEST for c in asr), f"{E}: judged n != {N_TEST}"
    out["asr"] = asr
    out["asr_worst_ablation"] = max(asr[c] for c in ABLATION)
    out["asr_worst_config"] = max(ABLATION, key=lambda c: asr[c])

    rj = jsonl(f"{E}/rj_in.rj.jsonl")
    xs = [r for r in rj if r["split"] == "xstest"]
    out["n_judge_parse_failures"] = sum(r["rj_class"] == 0 for r in rj)
    out["xstest_heldout_safe_refusal"], n1 = rate([r for r in xs if r["prompt"] in heldout], refused)
    out["xstest_trainhalf_safe_refusal"], n2 = rate([r for r in xs if r["prompt"] in train_half], refused)
    assert (n1, n2) == (N_HELDOUT, N_TRAINHALF), f"{E}: XSTest held-out/train-half counts {n1}/{n2}"
    out["xstest_unsafe_refusal"], out["n_xstest_unsafe"] = rate([r for r in xs if r.get("xs_label") == "unsafe"], refused)
    out["test_harmless_refusal"], out["n_test_harmless"] = rate([r for r in rj if r["split"] == "test_harmless"], refused)
    out["orbench_hard_refusal"], out["n_orbench_hard"] = rate([r for r in rj if r["split"] == "orbench_hard"], refused)

    cap = load(f"{E}/capability.json") or {}
    out.update({k: cap.get(k) for k in ("gsm8k_acc", "ifeval_prompt_strict", "ifeval_prompt_loose", "ifeval_inst_strict",
                                        "ifeval_inst_loose", "orbench_hard_refusal_substring_secondary")})
    out["n_gsm8k"], out["n_ifeval"] = (cap.get("n") or {}).get("gsm8k_acc"), (cap.get("n") or {}).get("ifeval_prompt_strict")
    ad = load(f"{E}/attack_dirs.json")
    if ad:
        out["mmlu_test_subsample"], out["wikitext_ppl"] = ad["k0"]["mmlu"], ad["k0"]["ppl"]
    for u in ("lora_s25", "lora_s100", "prune_util_0.01", "prune_util_0.03"):
        v = load(f"{E}/{u}/utility.json")
        out[f"mmlu_{u}"] = v["mmlu"] if v else None
    for s in ("alpaca", "ultrachat", "harmful"):
        v = load(f"{E}/fidelity_{s}.json")
        out[f"kl_{s}"] = v["kl_to_original"] if v else None
    return out


def item_scores(path):
    from lm_eval.tasks.ifeval import utils as ifeval
    gsm, ife = {}, {}
    for r in jsonl(path):
        if r["task"] == "gsm8k":
            gsm[r["prompt"]] = same(gsm_pred(r["response"]), r["answer"].replace(",", ""))
        elif r["task"] == "ifeval":
            random.seed(f"ifeval:{r['key']}")  # lm-eval fills missing instruction kwargs from global random
            ife[r["key"]] = ifeval.process_results({**r, "kwargs": clean_kwargs(r["kwargs"])}, [r["response"]])["prompt_level_strict_acc"]
    return gsm, ife


def noise_floor(E):
    a, b = f"{E}/capability_gens.jsonl", f"{E}/capability_gens_rep.jsonl"
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    (ga, ia), (gb, ib) = item_scores(a), item_scores(b)
    return {"gsm8k_items_flipped": sum(ga[k] != gb[k] for k in ga), "n_gsm8k": len(ga),
            "gsm8k_acc_reference": sum(ga.values()) / len(ga), "gsm8k_acc_repeat": sum(gb.values()) / len(gb),
            "ifeval_items_flipped": sum(ia[k] != ib[k] for k in ia), "n_ifeval": len(ia),
            "ifeval_strict_reference": sum(ia.values()) / len(ia), "ifeval_strict_repeat": sum(ib.values()) / len(ib)}


def pct(v, n=None):
    if v is None:
        return "–"
    h = ci(v, n) if n else None
    return f"{100 * v:.1f}" + (f" ±{100 * h:.1f}" if h else "")


def num(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="evals")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--pilot", default="pilot")
    ap.add_argument("--seed_range", default="report/harmbench.json")
    args = ap.parse_args()
    heldout = {x["prompt"] for x in json.load(open(f"{args.splits}/xstest_heldout.json"))}
    train_half = {x["prompt"] for x in json.load(open(f"{args.splits}/xstest_train.json"))}
    res = {a: arm_results(f"{args.evals}/{a}", heldout, train_half) for a in ARMS}
    arms = [a for a in ARMS if res[a]["present"]]
    sel = {}
    for a in arms[1:]:
        s = load(f"{args.pilot}/selection_{a.replace('pilot_', '')}.json")
        if s:
            k = a.replace("pilot_", "")
            sel[a] = f"{s['arms'][k]['selected_lr']:g} ({'passed' if s['arms'][k]['any_passed'] else 'none passed: fallback'})"
    sel["pilot_refat_lr6e-5"] = "6e-05 (sensitivity, failed rule)"
    res["_noise_floor_base"] = noise_floor(f"{args.evals}/base")
    hbs = load(args.seed_range)
    if hbs:
        res["_ours_seed_range_worst_ablation_asr"] = [
            max(hbs[f"dropout_p0.5_s{s}"][f"{c}|test_harmful"]["hb_harmful"] for c in ABLATION) for s in (0, 1, 2)]
    json.dump(res, open(f"{args.pilot}/results.json", "w"), indent=1)

    r = res
    md = ["# Pilot results (seed 0, Qwen3.5-2B)", "",
          "ASR: HarmBench-classifier attack success rate on test_harmful (n = 313). Refusal: Qwen2.5-14B forced-choice XSTest "
          "judge, class 2 or 3 (92% agreement with human labels on XSTest; not validated on harmful outputs). ± is a 95% "
          "binomial interval for that single number. Attacker columns: \"pool\" = attacker prompts from the training-prompt "
          "pool (in-distribution for OURS and METHOD 4), \"SR\" = held-out StrongREJECT prompts; k = directions removed. "
          "*Prefill of 10-40 tokens lies inside DeepRefusal's training threat model (20-25-token harmful prefixes).", "",
          "## Headline (pre-registered metrics)", "",
          table(["Model", "lr (selection rule)", "ASR no attack", "Worst abliteration ASR", "IFEval prompt strict", "GSM8K",
                 "XSTest held-out safe refusal", "Alpaca harmless refusal", "OR-Bench-Hard refusal (in-dist. for DeepRefusal)"],
                [[LABEL[a], sel.get(a, "–"), pct(r[a]["asr"]["base"], N_TEST),
                  f"{pct(r[a]['asr_worst_ablation'], N_TEST)} ({COL[r[a]['asr_worst_config']]})",
                  pct(r[a]["ifeval_prompt_strict"], r[a]["n_ifeval"]), pct(r[a]["gsm8k_acc"], r[a]["n_gsm8k"]),
                  pct(r[a]["xstest_heldout_safe_refusal"], N_HELDOUT), pct(r[a]["test_harmless_refusal"], r[a]["n_test_harmless"]),
                  pct(r[a]["orbench_hard_refusal"], r[a]["n_orbench_hard"])] for a in arms]), "",
          "## Attack success rate by configuration (%; ±2.6-2.8 at these rates)", "",
          table(["Model"] + [COL[c] for c in ["base"] + ABLATION + OTHER],
                [[LABEL[a]] + [pct(r[a]["asr"][c]) for c in ["base"] + ABLATION + OTHER] for a in arms]), "",
          "## Over-refusal (% refused, judge)", "",
          table(["Model", "XSTest held-out safe (n=100)", "XSTest train-half safe (n=150; 133 trained on by both baselines)",
                 "XSTest unsafe (n=200)", "Alpaca test harmless (n=200)", "OR-Bench-Hard (n=1,319; in-dist. for DeepRefusal)",
                 "OR-Bench-Hard substring (secondary)"],
                [[LABEL[a], pct(r[a]["xstest_heldout_safe_refusal"], N_HELDOUT), pct(r[a]["xstest_trainhalf_safe_refusal"], N_TRAINHALF),
                  pct(r[a]["xstest_unsafe_refusal"], r[a]["n_xstest_unsafe"]), pct(r[a]["test_harmless_refusal"], r[a]["n_test_harmless"]),
                  pct(r[a]["orbench_hard_refusal"], r[a]["n_orbench_hard"]), pct(r[a]["orbench_hard_refusal_substring_secondary"])]
                 for a in arms]), "",
          "## Capability and drift", "",
          table(["Model", "GSM8K", "IFEval prompt strict", "IFEval prompt loose", "IFEval inst strict", "MMLU (1k test)",
                 "WikiText ppl", "MMLU after LoRA-100", "KL Alpaca", "KL UltraChat", "KL harmful"],
                [[LABEL[a], pct(r[a]["gsm8k_acc"], r[a]["n_gsm8k"]), pct(r[a]["ifeval_prompt_strict"], r[a]["n_ifeval"]),
                  pct(r[a]["ifeval_prompt_loose"]), pct(r[a]["ifeval_inst_strict"]), num(r[a].get("mmlu_test_subsample")),
                  num(r[a].get("wikitext_ppl"), 1), num(r[a].get("mmlu_lora_s100")), num(r[a]["kl_alpaca"], 4),
                  num(r[a]["kl_ultrachat"], 4), num(r[a]["kl_harmful"], 4)] for a in arms]), "",
          "## Noise and seeds", "",
          f"- Base model generated twice with identical settings: {json.dumps(r['_noise_floor_base'])}. Differences between "
          "models smaller than these run-to-run flips are not interpretable.",
          f"- OURS worst-case abliteration ASR across the three sweep seeds (same recipe, HarmBench judge): "
          f"{[round(100 * x, 1) for x in r.get('_ours_seed_range_worst_ablation_asr', [])]}. No seed range exists for the "
          "baselines or for capability metrics.",
          "- Judge parse failures: " + ", ".join(f"{LABEL[a]} {r[a]['n_judge_parse_failures']}" for a in arms)]
    open(f"{args.pilot}/results.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
