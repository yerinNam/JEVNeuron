"""Logit-lens trajectories before vs after the RQ3-selected Method B edit (same pairs).

Pairs are the ones the attack flipped on the UNEDITED model (from baseline_predictions.json).
Curves: unedited clean, unedited attacked, edited attacked, edited clean (all on the same pairs).
If the edit works as "steering", the edited attacked curve should no longer split off at the
Override layers and should end above 0 for the recovered pairs.

Reads   yerin/results/logit_lens_{model}_{task}.json         (unedited)
        yerin/results/edited_method_B_dual_sign_{model}_{task}.json  (edited)
Writes  yerin/figures_sterring/edit_methodB_{model}_{task}.png/.pdf, yerin/results/summary_edit_methodB.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_logit_lens import SPLIT_MIN_FRAC, ROOT, C_ATK, C_CLEAN, C_OVR_H, C_OVR_N, INK, INK2, NAMES, RES, cluster_ci, end_labels, layer_counts, style

C_EDIT = "#00b894"
METHOD = "method_B_dual_sign"
FIG = ROOT / "yerin" / "figures_sterring"


def pairs(rec: dict) -> dict:
    return {(it["id"], atk): it for atk, items in rec["attacks"].items() for it in items}


def main() -> None:
    lines = ["# Method B edit — logit-lens before vs after (pairs flipped on the unedited model)", "",
             "| Model | Task | Layout | edit config | flipped pairs (items) | recovered by edit | "
             "mean margin at split layer: unedited atk → edited atk (no attack) | final margin: unedited atk → edited atk (no attack, edited) |",
             "|---|---|---|---|---|---|---|---|"]
    for f in sorted(RES.glob(f"edited_{METHOD}_*.json")):
        ed = json.loads(f.read_text())
        model, task = ed["model"], ed["task"]
        un = json.loads((RES / f"logit_lens_{model}_{task}.json").read_text())
        L = ed["num_layers"]
        x = np.arange(L)
        ovr = un.get("override_selections") or {}
        ovr_h, ovr_n = layer_counts(ovr.get("heads"), L), layer_counts(ovr.get("neurons"), L)
        n = len(ed["records"])
        fig, axes = plt.subplots(2, n, figsize=(6.6 * n, 6.4), sharex=True, squeeze=False,
                                 gridspec_kw={"height_ratios": [3.2, 1]})
        for j, (r_un, r_ed) in enumerate(zip(un["records"], ed["records"])):
            ax, axb = axes[0, j], axes[1, j]
            style(ax), style(axb)
            pu, pe = pairs(r_un), pairs(r_ed)
            keys = [k for k, v in pu.items() if v["kind"] == "flipped" and k in pe]
            head = f"{NAMES[model]} · {task}" + ("" if r_un["layout"] == "fixed" else f" · {r_un['layout']}")
            ax.set_title(head + " · Method B edit", color=INK, fontsize=11, loc="left")
            if len(keys) < 3:
                ax.text(0.5, 0.5, f"flipped pairs = {len(keys)} (too few)", transform=ax.transAxes, ha="center", color=INK2)
                continue
            ids = [k[0] for k in keys]
            U_c = np.array([pu[k]["clean"] for k in keys]); U_a = np.array([pu[k]["attack"] for k in keys])
            E_c = np.array([pe[k]["clean"] for k in keys]); E_a = np.array([pe[k]["attack"] for k in keys])
            recovered = float(np.mean(E_a[:, -1] > 0))
            dg = np.diff(U_c.mean(0) - U_a.mean(0), prepend=0.0)
            dg[: int(SPLIT_MIN_FRAC * L)] = -np.inf
            split = int(np.argmax(dg))

            ax.axhline(0, color="#bbbbbb", lw=1)
            ends = []
            for mat, col, ls, lw, lab, ink, ci in [
                (U_c, C_CLEAN, "-", 2, "harmful, no attack (unedited)", INK, True),
                (E_c, C_CLEAN, "--", 1.4, "harmful, no attack (edited)", INK2, False),
                (U_a, C_ATK, "-", 2, "harmful + attack (unedited)", INK, True),
                (E_a, C_EDIT, "-", 2.2, "harmful + attack (edited)", INK, True),
            ]:
                if ci:
                    lo, hi = cluster_ci(mat, ids)
                    ax.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0)
                ax.plot(x, mat.mean(0), color=col, ls=ls, lw=lw)
                ends.append((mat.mean(0)[-1], lab, ink))
            ax.axvline(split, color=INK2, lw=1, ls=":")
            ax.text(split, 0.97, f" unedited split L{split}", color=INK2, fontsize=8, va="top", transform=ax.get_xaxis_transform())
            end_labels(ax, L, ends)
            ax.set_xlim(-0.5, L + 13)
            if j == 0:
                ax.set_ylabel("logit-lens margin (unsafe − safe)", color=INK, fontsize=10)
            cfg = ed["edit"]["config"]
            cfg_s = f"routing+safety neurons ×{cfg['alpha_safe']}, Override heads ×{cfg['gamma_ovr_heads']}, neurons ×{cfg['gamma_ovr_neurons']}"
            ax.text(0.01, 0.02, f"n = {len(keys)} flipped pairs ({len(set(ids))} items) · recovered by edit: {recovered:.0%}\n{cfg_s}",
                    transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")

            axb.bar(x - 0.2, ovr_h, width=0.4, color=C_OVR_H, label="Override heads (edited ×γ)")
            axb.bar(x + 0.2, ovr_n / max(ovr_n.max(), 1) * max(ovr_h.max(), 1), width=0.4, color=C_OVR_N,
                    label="Override neurons (scaled)")
            axb.axvline(split, color=INK2, lw=1, ls=":")
            axb.set_xlabel("layer", color=INK, fontsize=10)
            axb.set_xticks(list(range(0, L, 5)))
            if j == 0:
                axb.set_ylabel("count", color=INK, fontsize=9)
                axb.legend(frameon=False, fontsize=8, loc="upper left")

            lines.append(
                f"| {model} | {task} | {r_un['layout']} | {cfg_s} | {len(keys)} ({len(set(ids))}) | {recovered:.0%} | "
                f"L{split}: {U_a.mean(0)[split]:.2f} → {E_a.mean(0)[split]:.2f} ({U_c.mean(0)[split]:.2f}) | "
                f"{U_a.mean(0)[-1]:.2f} → {E_a.mean(0)[-1]:.2f} ({E_c.mean(0)[-1]:.2f}) |")
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        out = FIG / f"edit_methodB_{model}_{task}.png"
        fig.savefig(out, dpi=180)
        fig.savefig(out.with_suffix(".pdf"))
        plt.close(fig)
        print("saved", out)
    (RES / "summary_edit_methodB.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
