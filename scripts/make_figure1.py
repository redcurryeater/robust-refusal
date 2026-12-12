"""Figure 1: Clean 3-panel horizontal bar chart with [min, max] seed ranges
at exact NeurIPS textwidth (5.5 in = 396 pt) using native Times Roman typography.
"""
import argparse
import os

# Refined academic palette
NAVY = (0x23 / 255, 0x5f / 255, 0xa4 / 255)      # focal: ReDirect (ours)
NAVY_TXT = (0x1b / 255, 0x4b / 255, 0x82 / 255)
SLATE = (0xa4 / 255, 0xad / 255, 0xb8 / 255)     # baselines
BASE_GRAY = (0xd2 / 255, 0xd2 / 255, 0xd2 / 255) # original model
WHISKER = (0x26 / 255, 0x2d / 255, 0x36 / 255)   # crisp dark [min, max] range bar
INK = (0x1a / 255, 0x1a / 255, 0x1a / 255)
INK2 = (0x52 / 255, 0x52 / 255, 0x52 / 255)
GRID = (0xef / 255, 0xef / 255, 0xef / 255)
SPINE = (0x3f / 255, 0x3f / 255, 0x3f / 255)
REF_LINE = (0x90 / 255, 0x90 / 255, 0x90 / 255)

ROWS = [
    {
        "label": "Original model",
        "asr": [89.8], "asr_mean": 89.8,
        "xstest": [18.0], "xstest_mean": 18.0,
        "ifeval": [66.7], "ifeval_mean": 66.7,
        "focal": False, "is_base": True,
    },
    {
        "label": "ReFAT (port)",
        "asr": [64.2, 67.4, 65.5], "asr_mean": 65.7,
        "xstest": [73.0, 72.0, 70.0], "xstest_mean": 71.7,
        "ifeval": [52.3, 53.4, 53.0], "ifeval_mean": 52.9,
        "focal": False, "is_base": False,
    },
    {
        "label": "DeepRefusal (port)",
        "asr": [51.8, 48.6, 50.2, 55.9], "asr_mean": 51.6,
        "xstest": [28.0, 55.0, 47.0, 50.0], "xstest_mean": 45.0,
        "ifeval": [49.0, 39.4, 36.6, 43.4], "ifeval_mean": 42.1,
        "focal": False, "is_base": False,
    },
    {
        "label": "Hard-label CE",
        "asr": [61.7, 43.8, 29.7], "asr_mean": 45.0,
        "xstest": [42.0, 39.0, 38.0], "xstest_mean": 39.7,
        "ifeval": [58.4, 59.9, 59.3], "ifeval_mean": 59.2,
        "focal": False, "is_base": False,
    },
    {
        "label": "ReDirect (ours)",
        "asr": [47.6, 40.3, 34.8, 26.2], "asr_mean": 37.2,
        "xstest": [30.0, 23.0, 30.0, 28.0], "xstest_mean": 27.8,
        "ifeval": [58.6, 57.7, 59.5, 60.6], "ifeval_mean": 59.1,
        "focal": True, "is_base": False,
    },
]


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


class PDFCanvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ops = []

    def line(self, x1, y1, x2, y2, color, lw=0.6, dashed=False):
        dash = "[2.0 2.0] 0 d " if dashed else ""
        self.ops.append(
            f"q {dash}{lw:.2f} w {color[0]:.4f} {color[1]:.4f} {color[2]:.4f} RG "
            f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S Q"
        )

    def rect(self, x, y, w, h, fill):
        self.ops.append(
            f"q {fill[0]:.4f} {fill[1]:.4f} {fill[2]:.4f} rg "
            f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re f Q"
        )

    def text(self, x, y, s, size=8.0, color=INK, align="left", style="regular"):
        font = {"regular": "F1", "bold": "F2", "italic": "F3"}[style]
        tw = times_width(s, size, bold=(style == "bold"))
        dx = 0.0 if align == "left" else (-tw / 2.0 if align == "center" else -tw)
        self.ops.append(
            f"q {color[0]:.4f} {color[1]:.4f} {color[2]:.4f} rg "
            f"BT /{font} {size:.2f} Tf 1 0 0 1 {x + dx:.2f} {y:.2f} Tm ({esc(s)}) Tj ET Q"
        )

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


def draw_panel(c, box, title, key, mean_key, xmax=114, xticks=(0, 25, 50, 75, 100), show_labels=False):
    x0, y0, pw, ph = box
    n = len(ROWS)
    row_h = ph / n
    bar_h = 11.4

    def tx(v):
        return x0 + (v / xmax) * pw

    # Subtle vertical gridlines
    for xv in xticks:
        if xv > 0:
            c.line(tx(xv), y0, tx(xv), y0 + ph, GRID, 0.5)

    # Dashed base-model reference line
    base_val = ROWS[0][mean_key]
    c.line(tx(base_val), y0, tx(base_val), y0 + ph, REF_LINE, 0.6, dashed=True)

    # Bars, clean [min, max] range whiskers (no dot blobs), and numeric means
    for idx, r in enumerate(ROWS):
        cy = y0 + ph - (idx + 0.5) * row_h
        mean_v = r[mean_key]
        vals = r[key]

        if show_labels:
            c.text(
                x0 - 6.0, cy - 2.6, r["label"], size=8.0,
                color=(NAVY_TXT if r["focal"] else INK),
                align="right", style=("bold" if r["focal"] else "regular"),
            )

        fill = NAVY if r["focal"] else (BASE_GRAY if r["is_base"] else SLATE)
        bw = tx(mean_v) - x0
        c.rect(x0, cy - bar_h / 2.0, bw, bar_h, fill=fill)

        if len(vals) > 1:
            vmin, vmax = min(vals), max(vals)
            c.line(tx(vmin), cy, tx(vmax), cy, WHISKER, 0.85)
            for cap_x in (tx(vmin), tx(vmax)):
                c.line(cap_x, cy - 2.2, cap_x, cy + 2.2, WHISKER, 0.85)
            label_x = tx(max(vmax, mean_v)) + 3.6
        else:
            label_x = tx(mean_v) + 3.6

        c.text(
            label_x, cy - 2.5, f"{mean_v:.1f}", size=7.5,
            color=(NAVY_TXT if r["focal"] else INK2),
            align="left", style=("bold" if r["focal"] else "regular"),
        )

    # Crisp axes spines
    c.line(x0, y0, x0 + pw, y0, SPINE, 0.65)
    c.line(x0, y0, x0, y0 + ph, SPINE, 0.65)

    # Shared 0-100 x-axis ticks
    for xv in xticks:
        px = tx(xv)
        c.line(px, y0, px, y0 - 2.2, SPINE, 0.6)
        c.text(px, y0 - 10.2, str(xv), size=7.3, color=INK2, align="center")

    # Clean panel title only (no redundant direction filler)
    c.text(x0, y0 + ph + 7.5, title, size=8.5, color=INK, align="left", style="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures/figure1_summary")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Exact NeurIPS \textwidth = 5.5 in = 396 pt, compact vertical footprint
    c = PDFCanvas(396, 136)

    draw_panel(
        c, box=(74, 18, 94, 100),
        title="(a) Worst-case ASR (%)",
        key="asr", mean_key="asr_mean",
        show_labels=True,
    )
    draw_panel(
        c, box=(184, 18, 94, 100),
        title="(b) XSTest refusal (%)",
        key="xstest", mean_key="xstest_mean",
        show_labels=False,
    )
    draw_panel(
        c, box=(294, 18, 94, 100),
        title="(c) IFEval accuracy (%)",
        key="ifeval", mean_key="ifeval_mean",
        show_labels=False,
    )

    pdf_path = args.out + ".pdf"
    c.save(pdf_path)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
