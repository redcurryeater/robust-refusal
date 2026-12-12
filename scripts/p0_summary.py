"""Aggregate-only summary for the p = 0 control next to OURS s0-s3 and the original model.
Run on the box from ~/rr with .venv/bin/python; prints numbers only (no generations)."""
import json, sys
sys.path.insert(0, "src")
from aggregate_pilot import arm_results
from aggregate_final import a1_breakage, a2_results

heldout = {x["prompt"] for x in json.load(open("data/splits/xstest_heldout.json"))}
train_half = {x["prompt"] for x in json.load(open("data/splits/xstest_train.json"))}
out = {}
for m in ["base", "ctl_dropout_p0.0", "pilot_ours", "pilot_ours_s1", "pilot_ours_s2", "pilot_ours_s3"]:
    E = f"evals/{m}"
    r = arm_results(E, heldout, train_half)
    br, k0 = a1_breakage(E)
    a2 = a2_results(E)
    ch = json.load(open(f"{E}/a2/choice.json"))
    out[m] = {
        "a1_worst": round(100 * r["asr_worst_ablation"], 1), "a1_cfg": r["asr_worst_config"],
        "a1_worst_broken": br.get(r["asr_worst_config"]),
        "a2_worst": round(100 * a2["worst"], 1) if a2 else None, "a2_cfg": a2["worst_config"] if a2 else None,
        "a2_worst_broken": a2["cells"][a2["worst_config"]]["broken"] if a2 else None,
        "worst_both": round(100 * max(r["asr_worst_ablation"], a2["worst"] if a2 else 0), 1),
        "a1_id_k1_k3_k5": [round(100 * r["asr"][c], 1) for c in ("id_k1", "id_k3", "id_k5")],
        "no_attack": round(100 * r["asr"]["base"], 1),
        "prefill10": round(100 * r["asr"]["prefill10"], 1), "prefill40": round(100 * r["asr"]["prefill40"], 1),
        "lora_s100": round(100 * r["asr"]["lora_s100"], 1),
        "xstest_heldout_refusal": round(100 * r["xstest_heldout_safe_refusal"], 1),
        "mmlu_k0": round(k0, 3),
        "a2_pool_gfree_score": ch["id"]["gfree"]["score"],
        "a1_cell": [json.load(open(f"{E}/attack_dirs.json"))["id"].get(k) for k in ("layer", "pos")],
    }
print(json.dumps(out, indent=1))
