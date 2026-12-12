"""Figure 2: Publication-grade 3-panel training and validation curves for ReDirect
at exact NeurIPS textwidth (5.5 in = 396 pt) using native Times Roman typography.

Reads real training logs from pilot/train_logs/*.log.jsonl and writes <out>.pdf.
"""
import argparse
import json
import math
import os

OURS = ["pilot_ours_lr3e-6", "final_ours_s1", "final_ours_s2", "final_ours_s3"]
CTL = "ctl_dropout_p0.0"

# Cohesive academic palette matching Figure 1
NAVY = (0x2b / 255, 0x6c / 255, 0xb0 / 255)       # clean / no ablation
NAVY_LT = (0xa8 / 255, 0xc7 / 255, 0xe8 / 255)
ORANGE = (0xd9 / 255, 0x5f / 255, 0x24 / 255)     # current direction removed
ORANGE_LT = (0xf3 / 255, 0xb9 / 255, 0x9b / 255)
TEAL = (0x1b / 255, 0x8a / 255, 0x6b / 255)       # step-0 direction removed
TEAL_LT = (0x9c / 255, 0xd6 / 255, 0xc5 / 255)
GRAY = (0x7a / 255, 0x82 / 255, 0x8e / 255)       # p = 0 control
INK = (0x1a / 255, 0x1a / 255, 0x1a / 255)
INK2 = (0x55 / 255, 0x55 / 255, 0x55 / 255)
GRID = (0xec / 255, 0xec / 255, 0xec / 255)
SPINE = (0x44 / 255, 0x44 / 255, 0x44 / 255)
ZERO = (0x9a / 255, 0x9a / 255, 0x9a / 255)
RESEL = (0xc2 / 255, 0xc2 / 255, 0xc2 / 255)


def esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def times_width(text, size, bold=False):
    narrow = set("ijlI1.,:;!|() tf-")
    wide = set("mwMW@%")
    w = 0.0
    for ch in text:
        if ch == " ":
            w += 0.25
        elif ch in narrow:
            w += 0.29
        elif ch in wide:
            w += 0.78
        elif ch.isdigit():
            w += 0.50
        elif ch.isupper():
            w += 0.65
        else:
            w += 0.46
    return w * size * (1.04 if bold else 1.0)


def load_log(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return (
        [r for r in rows if r["event"] == "train"],
        [r for r in rows if r["event"] == "eval"],
    )


def mean_series(series_list):
    # All 4 seeds share identical step grids
    steps = [p[0] for p in series_list[0]]
    out = []
    for i, s in enumerate(steps):
        vals = [ser[i][1] for ser in series_list]
        out.append((s, sum(vals) / len(vals)))
    return out


class PDFCanvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ops = []

    def line(self, x1, y1, x2, y2, color, lw=0.6, dashed=False):
        dash = "[2.2 1.8] 0 d " if dashed else ""
        self.ops.append(
            f"q {dash}{lw:.2f} w {color[0]:.4f} {color[1]:.4f} {color[2]:.4f} RG "
            f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S Q"
        )

    def polyline(self, pts, color, lw=0.9, dashed=False, clip=None):
        if len(pts) < 2:
            return
        dash = "[2.4 1.8] 0 d " if dashed else ""
        clip_cmd = f"{clip[0]:.2f} {clip[1]:.2f} {clip[2]:.2f} {clip[3]:.2f} re W n " if clip else ""
        segs = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            segs.append(f"{x:.2f} {y:.2f} l")
        self.ops.append(
            f"q {clip_cmd}{dash}1 J 1 j {lw:.2f} w {color[0]:.4f} {color[1]:.4f} {color[2]:.4f} RG "
            + " ".join(segs) + " S Q"
        )

    def text(self, x, y, s, size=7.5, color=INK, align="left", style="regular", rotate=0):
        font = {"regular": "F1", "bold": "F2", "italic": "F3"}[style]
        tw = times_width(s, size, bold=(style == "bold"))
        dx = 0.0 if align == "left" else (-tw / 2.0 if align == "center" else -tw)
        self.ops.append(f"q {color[0]:.4f} {color[1]:.4f} {color[2]:.4f} rg")
        if rotate == 90:
            self.ops.append(f"BT /{font} {size:.2f} Tf 0 1 -1 0 {x:.2f} {y + dx:.2f} Tm ({esc(s)}) Tj ET")
        else:
            self.ops.append(f"BT /{font} {size:.2f} Tf 1 0 0 1 {x + dx:.2f} {y:.2f} Tm ({esc(s)}) Tj ET")
        self.ops.append("Q")

    def pow10_label(self, x_right, y_base, exp_str, size=7.0, color=INK2):
        # Right-aligned "10^{exp}" using clean superscript positioning
        sup_size = size * 0.72
        w_exp = times_width(exp_str, sup_size)
        w_10 = times_width("10", size)
        x0 = x_right - (w_10 + w_exp + 0.5)
        self.text(x0, y_base, "10", size=size, color=color, align="left")
        self.text(x0 + w_10 + 0.4, y_base + size * 0.36, exp_str, size=sup_size, color=color, align="left")

    def save(self, path):
        stream = "\n".join(self.ops).encode("ascii")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            (f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w} {self.h}] "
             f"/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R >> >> /Contents 7 0 R >> endobj\n").encode("ascii"),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >> endobj\n",
            b"6 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >> endobj\n",
            f"7 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
        )
        with open(path, "wb") as f:
            f.write(out)


def draw_axes(c, box, xlim, ylim, xticks, yticks, title, xlabel, ylabel=None, logy=False):
    x0, y0, pw, ph = box

    def tx(v):
        return x0 + (v - xlim[0]) / (xlim[1] - xlim[0]) * pw

    if logy:
        lo, hi = math.log10(ylim[0]), math.log10(ylim[1])
        def ty(v):
            return y0 + (math.log10(max(v, 1e-12)) - lo) / (hi - lo) * ph
    else:
        def ty(v):
            return y0 + (v - ylim[0]) / (ylim[1] - ylim[0]) * ph

    # Gridlines
    for xv in xticks:
        if xv > xlim[0]:
            c.line(tx(xv), y0, tx(xv), y0 + ph, GRID, 0.5)
    for yv in yticks:
        c.line(x0, ty(yv), x0 + pw, ty(yv), GRID, 0.5)

    # Spines
    c.line(x0, y0, x0 + pw, y0, SPINE, 0.65)
    c.line(x0, y0, x0, y0 + ph, SPINE, 0.65)

    # X ticks
    for xv in xticks:
        px = tx(xv)
        c.line(px, y0, px, y0 - 2.2, SPINE, 0.6)
        c.text(px, y0 - 10.0, str(xv), size=7.1, color=INK2, align="center")

    # Y ticks
    for yv in yticks:
        py = ty(yv)
        c.line(x0, py, x0 - 2.2, py, SPINE, 0.6)
        if logy:
            exp = int(round(math.log10(yv)))
            c.pow10_label(x0 - 4.0, py - 2.4, str(exp), size=7.0, color=INK2)
        else:
            lbl = f"+{yv}" if yv > 0 else (f"-{abs(yv)}" if yv < 0 else "0")
            c.text(x0 - 4.0, py - 2.4, lbl, size=7.1, color=INK2, align="right")

    # Titles & axis labels
    c.text(x0, y0 + ph + 6.5, title, size=8.3, color=INK, align="left", style="bold")
    c.text(x0 + pw / 2.0, y0 - 20.5, xlabel, size=7.4, color=INK2, align="center")
    if ylabel:
        c.text(x0 - 23.0, y0 + ph / 2.0, ylabel, size=7.4, color=INK2, align="center", rotate=90)

    return tx, ty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="pilot/train_logs")
    ap.add_argument("--out", default="paper/figures/figure2_training_curves")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    runs = {r: load_log(os.path.join(args.logs, f"{r}.log.jsonl")) for r in OURS + [CTL]}

    # Exact NeurIPS \textwidth = 5.5 in = 396 pt
    c = PDFCanvas(396, 162)

    # Clean unified top legend (centered across 396pt, 2 compact rows or 1 crisp row)
    leg_y = 149.5
    items = [
        ("Clean (no ablation)", NAVY, False),
        ("Current dir. removed", ORANGE, False),
        ("Step-0 dir. removed", TEAL, False),
        ("p = 0 control (ablated)", GRAY, True),
    ]
    seg_w, gap_txt, gap_item = 11.0, 3.5, 11.0
    total_w = sum(seg_w + gap_txt + times_width(lbl, 7.1) for lbl, _, _ in items) + gap_item * (len(items) - 1)
    lx = (396.0 - total_w) / 2.0
    for lbl, col, dashed in items:
        c.line(lx, leg_y + 2.3, lx + seg_w, leg_y + 2.3, col, lw=1.25, dashed=dashed)
        c.text(lx + seg_w + gap_txt, leg_y, lbl, size=7.1, color=INK, align="left")
        lx += seg_w + gap_txt + times_width(lbl, 7.1) + gap_item

    xlim = (0.0, 668.0)
    xticks = [0, 200, 400, 600]
    y0, ph = 24.0, 100.0
    pw = 97.0

    # (a) Training loss (KL to teacher)
    box_a = (31.0, y0, pw, ph)
    tx, ty = draw_axes(
        c, box_a, xlim=xlim, ylim=(5e-4, 4e-1),
        xticks=xticks, yticks=[1e-3, 1e-2, 1e-1],
        title="(a) Training KL loss",
        xlabel="Training step", ylabel="Per-token KL",
        logy=True,
    )
    for key, col_lt, col in (("kl_clean_seqs", NAVY_LT, NAVY), ("kl_perturbed_seqs", ORANGE_LT, ORANGE)):
        sers = [[(r["step"], r[key]) for r in runs[name][0]] for name in OURS]
        for s in sers:
            c.polyline([(tx(x), ty(y)) for x, y in s], col_lt, lw=0.55, clip=box_a)
        m = mean_series(sers)
        c.polyline([(tx(x), ty(y)) for x, y in m], col, lw=1.15, clip=box_a)

    # (b) Validation KL to original model
    box_b = (159.0, y0, pw, ph)
    tx, ty = draw_axes(
        c, box_b, xlim=xlim, ylim=(5e-4, 4e-1),
        xticks=xticks, yticks=[1e-3, 1e-2, 1e-1],
        title="(b) Validation KL",
        xlabel="Training step", ylabel=None,
        logy=True,
    )
    for key, col_lt, col in (("val_kl_clean", NAVY_LT, NAVY), ("val_kl_perturbed", ORANGE_LT, ORANGE)):
        sers = [[(r["step"], r[key]) for r in runs[name][1]] for name in OURS]
        for s in sers:
            c.polyline([(tx(x), ty(y)) for x, y in s], col_lt, lw=0.55, clip=box_b)
        m = mean_series(sers)
        c.polyline([(tx(x), ty(y)) for x, y in m], col, lw=1.15, clip=box_b)

    # (c) Refusal score on 64 validation harmful prompts
    box_c = (291.0, y0, pw, ph)
    tx, ty = draw_axes(
        c, box_c, xlim=xlim, ylim=(-9.6, 4.8),
        xticks=xticks, yticks=[-8, -4, 0, 4],
        title="(c) Val. refusal log-odds",
        xlabel="Training step", ylabel="Log-odds",
        logy=False,
    )
    # Zero reference line & cell re-selection markers (steps 200 and 400)
    c.line(box_c[0], ty(0.0), box_c[0] + pw, ty(0.0), ZERO, lw=0.7)
    for rs in (200, 400):
        c.line(tx(rs), y0, tx(rs), y0 + ph, RESEL, lw=0.55, dashed=True)

    # Individual seeds + mean curves
    for key, col_lt, col in (
        ("refusal_score_clean", NAVY_LT, NAVY),
        ("refusal_score_ablated_initial_dir", TEAL_LT, TEAL),
        ("refusal_score_ablated", ORANGE_LT, ORANGE),
    ):
        sers = [[(r["step"], r[key]) for r in runs[name][1]] for name in OURS]
        for s in sers:
            c.polyline([(tx(x), ty(y)) for x, y in s], col_lt, lw=0.55, clip=box_c)
        m = mean_series(sers)
        c.polyline([(tx(x), ty(y)) for x, y in m], col, lw=1.15, clip=box_c)

    # p = 0 control (dashed gray)
    ctl_ser = [(r["step"], r["refusal_score_ablated"]) for r in runs[CTL][1]]
    c.polyline([(tx(x), ty(y)) for x, y in ctl_ser], GRAY, lw=1.1, dashed=True, clip=box_c)

    pdf_path = args.out + ".pdf"
    c.save(pdf_path)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
