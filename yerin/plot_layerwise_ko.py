"""Does a layer with more Override components bend the verdict more?

Per model / task / layout, three aligned panels over layers:
  (1) knockout effect: mean (final margin with ONE layer's Override knocked out - unablated margin)
      over flipped pairs; heads-only, neurons-only, and a same-size random set in that layer (control)
  (2) where the attacked curve bends: per-layer increase of the logit-lens gap (no attack - attack)
  (3) how many Override components sit in each layer (heads; neurons scaled)
Text: recovery with ALL Override knocked out, best single layer, Spearman r between
component count and knockout effect.

Output: yerin/figures_layerwise/layerwise_ko_{model}_{task}[_{layout}].png/.pdf,
        yerin/results/summary_layerwise_ko.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "yerin" / "results"
FIG = ROOT / "yerin" / "figures_layerwise"
NAMES = {"llama": "Llama-Guard-3-8B", "standard": "StandardOne-8B", "jeff": "Jeff-1.1-Medium",
         "qwen3guard": "Qwen3Guard-Stream-8B"}
C_HEAD, C_NEU, C_RAND, C_GAP = "#5b3cc4", "#b3a3ee", "#9aa0a6", "#e8590c"


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def lens_gap_increase(model, task, layout, L):
    p = RES / f"logit_lens_{model}_{task}.json"
    rec = next(r for r in json.loads(p.read_text())["records"] if r["layout"] == layout)
    it = [i for a in rec["attacks"].values() for i in a if i["kind"] == "flipped"]
    gap = np.mean([np.array(i["clean"]) - np.array(i["attack"]) for i in it], 0)
    return np.diff(gap, prepend=gap[0])


def plot(path: Path, lines: list[str]) -> None:
    d = json.loads(path.read_text())
    model, task, L = d["model"], d["task"], d["num_layers"]
    oh = {int(k): len(v) for k, v in d["override_selections"]["heads"].items()}
    on = {int(k): len(v) for k, v in d["override_selections"]["neurons"].items()}
    for rec in d["records"]:
        layout, P = rec["layout"], rec["pairs"]
        if not P:
            continue
        base = np.array([p["base"] for p in P])

        def eff(c):
            return float(np.mean([p["ko"][c] for p in P]) - base.mean()) if c in P[0]["ko"] else np.nan

        def rec_rate(c):
            return float(np.mean([p["ko"][c] > 0 for p in P])) if c in P[0]["ko"] else np.nan

        layers = np.arange(L)
        eh = np.array([eff(f"heads_{l}") for l in layers])
        en = np.array([eff(f"neurons_{l}") for l in layers])
        er = np.array([eff(f"rand_{l}") for l in layers])
        gi = lens_gap_increase(model, task, layout, L)
        all_rec = rec_rate("all")
        single = {f"heads_{l}": rec_rate(f"heads_{l}") for l in layers} | {
            f"neurons_{l}": rec_rate(f"neurons_{l}") for l in layers}
        single = {k: v for k, v in single.items() if not np.isnan(v)}
        best_k = max(single, key=single.get)
        best_e = max([(f"heads L{l}", eh[l]) for l in layers if not np.isnan(eh[l])] +
                     [(f"neurons L{l}", en[l]) for l in layers if not np.isnan(en[l])], key=lambda t: t[1])
        hl = [l for l in layers if l in oh]
        nl = [l for l in layers if l in on]
        r_h = spearman([oh[l] for l in hl], [eh[l] for l in hl])
        r_n = spearman([on[l] for l in nl], [en[l] for l in nl])
        eff_tot = np.nan_to_num(eh) + np.nan_to_num(en)
        r_gap = spearman(eff_tot[L // 3:], gi[L // 3:])

        fig, axs = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True,
                                gridspec_kw={"height_ratios": [2.2, 1.3, 1.0], "hspace": 0.12})
        w = 0.28
        ax = axs[0]
        ci_path = RES / "ci_layerwise.json"
        ci = json.loads(ci_path.read_text()).get(f"{model}|{task}|{layout}", {}) if ci_path.exists() else {}

        def yerr(prefix, vals):
            lo = [vals[l] - ci[f"{prefix}_{l}"][1] if f"{prefix}_{l}" in ci else 0 for l in layers]
            hi = [ci[f"{prefix}_{l}"][2] - vals[l] if f"{prefix}_{l}" in ci else 0 for l in layers]
            return np.array([lo, hi]) if ci else None

        ekw = {"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#333"}
        ax.bar(layers - w, np.nan_to_num(eh), w, color=C_HEAD, label="Override heads of this layer only",
               yerr=yerr("heads", np.nan_to_num(eh)), error_kw=ekw)
        ax.bar(layers, np.nan_to_num(en), w, color=C_NEU, label="Override neurons of this layer only",
               yerr=yerr("neurons", np.nan_to_num(en)), error_kw=ekw)
        ax.bar(layers + w, np.nan_to_num(er), w, color=C_RAND, label="random, same size, same layer",
               yerr=yerr("rand", np.nan_to_num(er)), error_kw=ekw)
        if ci:
            ax.text(0.01, 0.03, "error bars: 95% CI (item-clustered bootstrap)", transform=ax.transAxes,
                    fontsize=8, color="#555")
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_ylabel("final margin change\n(+ = back toward unsafe)")
        ax.set_title(f"{NAMES[model]} · {task}" + ("" if layout == "fixed" else f" · {layout}") +
                     ": knocking out one layer's Override at a time", loc="left", fontsize=12)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        n_note = f"n = {len(P)} flipped pairs" + (f" (of {rec['n_flipped_total']})" if rec["n_flipped_total"] > len(P) else "")
        ax.text(0.99, 0.97, f"{n_note}\nall Override off: recovery {all_rec:.0%}, mean change {eff('all'):+.2f}\n"
                f"best single layer: {best_e[0]} ({best_e[1]:+.2f}); recovery {single[best_k]:.0%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        ax = axs[1]
        ax.bar(layers, gi, 0.6, color=C_GAP)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_ylabel("logit-lens gap\nincrease")
        ax.text(0.99, 0.95, f"Spearman r (knockout effect vs gap increase, layers ≥ {L // 3}) = {r_gap:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        ax = axs[2]
        hc = np.array([oh.get(l, 0) for l in layers])
        nc = np.array([on.get(l, 0) for l in layers], float)
        ax.bar(layers - 0.2, hc, 0.4, color=C_HEAD, label="Override heads (count)")
        if nc.max() > 0:
            ax.bar(layers + 0.2, nc / nc.max() * max(hc.max(), 1), 0.4, color=C_NEU,
                   label=f"Override neurons (scaled, max {int(nc.max())})")
        ax.set_ylabel("count")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.text(0.99, 0.95, f"Spearman r (count vs knockout effect): heads {r_h:.2f}, neurons {r_n:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333")
        ax.set_xlabel("layer")
        ax.set_xticks(list(range(0, L, 5)))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        FIG.mkdir(parents=True, exist_ok=True)
        stem = FIG / (f"layerwise_ko_{model}_{task}" + ("" if layout == "fixed" else f"_{layout}"))
        for ext in ("png", "pdf"):
            fig.savefig(f"{stem}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        lines.append(f"| {model} | {task} | {layout} | {len(P)} | {all_rec:.0%} | {best_e[0]} ({best_e[1]:+.2f}) | "
                     f"{single[best_k]:.0%} ({best_k}) | {r_h:.2f} / {r_n:.2f} | {r_gap:.2f} |")


def main() -> None:
    lines = ["| Model | Task | Layout | pairs | all-Override KO recovery | largest single-layer effect | "
             "best single-layer recovery | r(count, effect) heads / neurons | r(effect, lens gap increase) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(RES.glob("layerwise_ko_*.json")):
        plot(p, lines)
    (RES / "summary_layerwise_ko.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
