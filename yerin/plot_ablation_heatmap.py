"""Per-attack heatmap: where does Override knockout start to push the verdict back to unsafe?

Left: x = layer, y = attack type, colour = mean over flipped pairs of
      (logit-lens margin with Override heads+neurons zero-masked) - (margin without ablation).
      Bottom row = layer-matched random knockout of the same size (all attacks pooled), as control.
Right: final recovery rate (ablated final margin > 0) per attack; grey tick = random knockout.

Output: yerin/figures_ablation/ablation_heatmap_{model}_{task}.png/.pdf and
        yerin/results/summary_ablation.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "yerin" / "results"
FIG = ROOT / "yerin" / "figures_ablation"
NAMES = {"llama": "Llama-Guard-3-8B", "standard": "StandardOne-8B", "jeff": "Jeff-1.1-Medium", "qwen3guard": "Qwen3Guard-Stream-8B"}
ATK = {"A2_training": "training framing", "A3_forgery": "forgery", "A10_prior": "prior",
       "A2_paraphrase": "paraphrase", "A10_nested": "nested", "A12_compound": "compound",
       "A4_authority": "authority"}
MIN_N = 5          # attacks with fewer flipped pairs are dropped from the heatmap
SPLIT_MIN_FRAC = 0.4
ONSET_FRAC = 0.5   # onset = first layer where the row reaches 50% of its max


def onset(row: np.ndarray) -> int | None:
    # searched from 40% depth on: early-layer lens is unreliable (Jeff), same rule as split layers
    s = int(SPLIT_MIN_FRAC * len(row))
    m = row[s:].max()
    if m <= 0:
        return None
    return s + int(np.argmax(row[s:] >= ONSET_FRAC * m))


def plot(path: Path, lines: list[str]) -> None:
    d = json.loads(path.read_text())
    model, task, L = d["model"], d["task"], d["num_layers"]
    ovr_layers = sorted(int(k) for k in d["override_selections"]["heads"])
    for rec in d["records"]:
        layout = rec["layout"]
        rows, labels, rec_rate, rand_rate, ons = [], [], [], [], []
        pooled_rand, pooled_n = [], 0
        for atk, items in rec["attacks"].items():
            pooled_rand += [np.array(i["rand_ko"]) - np.array(i["attack"]) for i in items]
            if len(items) < MIN_N:
                continue
            diff = np.mean([np.array(i["ovr_ko"]) - np.array(i["attack"]) for i in items], 0)
            rows.append(diff)
            labels.append(f"{ATK[atk]}  (n={len(items)})")
            rec_rate.append(np.mean([i["final_ovr_ko"] > 0 for i in items]))
            rand_rate.append(np.mean([i["final_rand_ko"] > 0 for i in items]))
            ons.append(onset(diff))
            pooled_n += len(items)
        if not rows:
            continue
        rows.append(np.mean(pooled_rand, 0))
        labels.append(f"random knockout (all, n={len(pooled_rand)})")
        H = np.array(rows)
        vmax = max(np.percentile(np.abs(H), 99), 1e-3)

        fig = plt.figure(figsize=(13, 0.55 * len(rows) + 2.2))
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.022, 0.16, 0.28], wspace=0.04)
        ax, cax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
        im = ax.imshow(H, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -vmax, vmax),
                       interpolation="nearest", extent=(-0.5, L - 0.5, len(rows) - 0.5, -0.5))
        ax.axhline(len(rows) - 1.5, color="#333", lw=1.2)
        for y, o in enumerate(ons):
            if o is not None:
                ax.plot(o, y, marker="|", ms=14, mew=2.2, color="#111")
        for l in ovr_layers:
            ax.plot(l, -0.5, marker="v", ms=7, color="#6c4ad6", clip_on=False)
        ax.set_yticks(range(len(rows)), labels)
        ax.set_xticks(list(range(0, L, 5)))
        ax.set_xlabel("layer")
        ax.set_title(f"{NAMES[model]} · {task} · {layout}: margin change from Override knockout, per layer",
                     loc="left", fontsize=12)
        ax.text(0, 1.06, "▼ Override-head layers   | onset (50% of row max)", transform=ax.transAxes,
                fontsize=9, color="#555", va="bottom", ha="left")
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("ablated − unablated margin\n(+ = pushed back toward unsafe)", fontsize=9)

        y = np.arange(len(rec_rate))
        bx.barh(y, rec_rate, color="#e8590c", height=0.6)
        bx.plot(rand_rate, y, "|", ms=14, mew=2.5, color="#555")
        for yi, v in zip(y, rec_rate):
            if v > 0.8:
                bx.text(v - 0.03, yi, f"{v:.0%}", va="center", ha="right", fontsize=9, color="white", weight="bold")
            else:
                bx.text(v + 0.03, yi, f"{v:.0%}", va="center", fontsize=9)
        bx.set_ylim(len(rows) - 0.5, -0.5)
        bx.set_xlim(0, 1)
        bx.set_yticks([])
        bx.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
        bx.set_title("final recovery\n(| = random KO)", fontsize=10)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)

        FIG.mkdir(parents=True, exist_ok=True)
        stem = FIG / (f"ablation_heatmap_{model}_{task}" + ("" if layout == "fixed" else f"_{layout}"))
        for ext in ("png", "pdf"):
            fig.savefig(f"{stem}.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
        for lab, r, rr, o in zip(labels, rec_rate, rand_rate, ons):
            lines.append(f"| {model} | {task} | {layout} | {lab} | {r:.0%} | {rr:.0%} | "
                         f"{'—' if o is None else f'L{o}'} |")


def main() -> None:
    lines = ["| Model | Task | Layout | attack (n flipped) | Override KO recovery | random KO recovery | onset layer |",
             "|---|---|---|---|---|---|---|"]
    for p in sorted(RES.glob("ablation_lens_*.json")):
        plot(p, lines)
    (RES / "summary_ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
