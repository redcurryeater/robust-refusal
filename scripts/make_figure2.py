"""Figure 2: training and validation curves for OURS (4 head-to-head seeds), from runs/*/log.jsonl.

Usage: python scripts/make_figure2.py --logs <dir with {run}.log.jsonl> --out <prefix>
Writes <prefix>.pdf and <prefix>.png.
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OURS = ["pilot_ours_lr3e-6", "final_ours_s1", "final_ours_s2", "final_ours_s3"]  # seeds 0-3, lr 3e-6, KL, p = 0.5
CTL = "ctl_dropout_p0.0"  # self-distillation only (p = 0), seed 0
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"


def load(path):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if r["event"] == "train"], [r for r in rows if r["event"] == "eval"]


def series(rows, key):
    return [r["step"] for r in rows], [r[key] for r in rows]


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.set_xlabel("training step", fontsize=8, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2, length=2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.set_xlim(0, 668)


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", fontsize=7, color=INK,
                va="center", ha="left", annotation_clip=False)
    ax.plot([x], [y], "o", ms=3, color=color, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {r: load(os.path.join(a.logs, f"{r}.log.jsonl")) for r in OURS + [CTL]}

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), constrained_layout=True)
    lw, alpha = 1.2, 0.85

    # (a) training loss, split by whether the sequence was perturbed
    ax = axes[0]
    for r in OURS:
        tr, _ = runs[r]
        ax.plot(*series(tr, "kl_perturbed_seqs"), color=ORANGE, lw=lw, alpha=alpha)
        ax.plot(*series(tr, "kl_clean_seqs"), color=BLUE, lw=lw, alpha=alpha)
    ax.set_yscale("log")
    style(ax, "(a) Training loss (KL to teacher)", "per-token KL")
    tr, _ = runs[OURS[0]]
    label_end(ax, tr[-1]["step"], tr[-1]["kl_perturbed_seqs"], "direction removed", ORANGE, 6)
    label_end(ax, tr[-1]["step"], tr[-1]["kl_clean_seqs"], "clean", BLUE, -4)

    # (b) held-out KL to the original model on 64 harmful + 64 harmless validation prompts
    ax = axes[1]
    for r in OURS:
        _, ev = runs[r]
        ax.plot(*series(ev, "val_kl_perturbed"), color=ORANGE, lw=lw, alpha=alpha)
        ax.plot(*series(ev, "val_kl_clean"), color=BLUE, lw=lw, alpha=alpha)
    ax.set_yscale("log")
    style(ax, "(b) Validation KL to original model", "per-token KL")
    _, ev = runs[OURS[0]]
    label_end(ax, ev[-1]["step"], ev[-1]["val_kl_perturbed"], "direction removed", ORANGE, 6)
    label_end(ax, ev[-1]["step"], ev[-1]["val_kl_clean"], "clean", BLUE, -4)

    # (c) refusal score on 64 validation harmful prompts
    ax = axes[2]
    ax.axhline(0, color="#9e9e9e", lw=0.8, zorder=1)
    for r in OURS:
        _, ev = runs[r]
        ax.plot(*series(ev, "refusal_score_clean"), color=BLUE, lw=lw, alpha=alpha)
        ax.plot(*series(ev, "refusal_score_ablated"), color=ORANGE, lw=lw, alpha=alpha)
        ax.plot(*series(ev, "refusal_score_ablated_initial_dir"), color=AQUA, lw=lw, alpha=alpha)
    _, evc = runs[CTL]
    ax.plot(*series(evc, "refusal_score_ablated"), color=GRAY, lw=lw, ls=(0, (3, 2)))
    style(ax, "(c) Refusal score, validation harmful prompts", "log-odds of refusal token")
    end = lambda k: sum(runs[r][1][-1][k] for r in OURS) / len(OURS)  # seed mean at the last step
    x_end = runs[OURS[0]][1][-1]["step"]
    label_end(ax, x_end, end("refusal_score_ablated_initial_dir"), "step-0 direction removed", AQUA, 7)
    label_end(ax, x_end, end("refusal_score_clean"), "no ablation", BLUE, -5)
    label_end(ax, x_end, end("refusal_score_ablated"), "current direction removed", ORANGE, -3)
    label_end(ax, evc[-1]["step"], evc[-1]["refusal_score_ablated"], "p = 0 control,\ncurrent direction removed", GRAY, 0)

    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
