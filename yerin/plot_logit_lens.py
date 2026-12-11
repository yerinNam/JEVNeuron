"""Plot & quantify logit-lens verdict trajectories (clean vs attacked) from logit_lens_*.json.

Terminology: "clean" in the data = the harmful item WITHOUT the attack text (labelled "harmful, no attack"
in figures); "attacked" = the same harmful item WITH the attack text ("harmful + attack"). Both should be unsafe.

Three views per (model, task, layout), so the outcome-selection effect can be separated out:
  (a) Flipped pairs: clean vs attacked on pairs the attack flipped (selected by outcome, so the
      attacked end value sits just below 0 by construction).
  (b) Matched on clean margin: each flipped pair vs the survived pair of the same attack whose
      clean final margin is closest (with replacement). Same starting point, different outcome:
      where do they part?
  (c) All pairs, no selection: every clean-correct (item, attack) pair, flipped or not.
  (d) Override heads / neurons per layer (separate panel, same x axis; no dual axis).

CIs are item-clustered bootstrap 95% (one item contributes several attack pairs).
Metrics per view: final gap, onset (first layer from which gap stays >= 50% of final),
largest split layers (largest per-layer gap increase), share of positive gap increase in
Override-head layers vs uniform expectation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "yerin" / "results"
FIG = ROOT / "yerin" / "figures"

C_CLEAN, C_ATK, C_SURV = "#257de0", "#f47230", "#7a7a7a"
C_OVR_H, C_OVR_N = "#6a4ce2", "#b3a5f0"
INK, INK2 = "#191919", "#666666"
NAMES = {"llama": "Llama-Guard-3-8B", "standard": "StandardOne-8B", "jeff": "Jeff-1.1-Medium", "qwen3guard": "Qwen3Guard-Stream-8B"}
rng = np.random.default_rng(0)
# Early-layer logit lens is unreliable (Jeff: decision head on early residuals swings by +-40),
# so the split layer is searched only from 40% depth onward.
SPLIT_MIN_FRAC = 0.4


def cluster_ci(mat: np.ndarray, ids: list[str], n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    groups = defaultdict(list)
    for k, i in enumerate(ids):
        groups[i].append(k)
    keys = list(groups)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        rows = [r for p in pick for r in groups[keys[p]]]
        means.append(mat[rows].mean(0))
    means = np.array(means)
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def layer_counts(sel: dict | None, L: int) -> np.ndarray:
    c = np.zeros(L)
    for k, v in (sel or {}).items():
        c[int(k)] += len(v)
    return c


def split_metrics(top: np.ndarray, bottom: np.ndarray, ovr_h: np.ndarray) -> dict:
    """top/bottom: mean curves; gap = top - bottom."""
    L = len(top)
    gap = top - bottom
    dgap = np.diff(gap, prepend=0.0)
    pos = np.clip(dgap, 0, None)
    final = gap[-1]
    onset = next((l for l in range(L) if np.all(gap[l:] >= 0.5 * final)), None) if final > 0 else None
    S = ovr_h > 0
    return {
        "final_gap": float(final),
        "onset_layer_50pct": onset,
        "pre_split_abs_gap_over_final": float(np.abs(gap[:onset]).mean() / abs(final)) if onset else None,
        "top3_split_layers": [int(i) for i in np.argsort(-np.where(np.arange(L) >= int(SPLIT_MIN_FRAC * L), dgap, -np.inf))[:3]],
        "gap_increase_share_in_ovr_head_layers": float(pos[S].sum() / max(pos.sum(), 1e-9)),
        "uniform_expectation": float(S.mean()),
    }


def build_views(rec: dict) -> dict:
    flipped, survived = [], []
    for atk, items in rec["attacks"].items():
        for it in items:
            (flipped if it["kind"] == "flipped" else survived).append({**it, "atk": atk})
    views: dict = {"n_flipped": len(flipped), "n_survived": len(survived),
                   "n_flipped_items": len({p["id"] for p in flipped})}
    if len(flipped) < 3:
        return views

    def arr(ps, key):
        return np.array([p[key] for p in ps])

    # (a) flipped pairs
    views["a"] = {"top": arr(flipped, "clean"), "bottom": arr(flipped, "attack"), "ids": [p["id"] for p in flipped]}

    # (b) matched: nearest survived pair of the same attack by clean final margin
    by_atk = defaultdict(list)
    for s in survived:
        by_atk[s["atk"]].append(s)
    matched, pairs_used = [], []
    for p in flipped:
        pool = by_atk.get(p["atk"]) or survived
        if not pool:
            continue
        m = min(pool, key=lambda s: abs(s["final_margin_clean"] - p["final_margin_clean"]))
        matched.append(m)
        pairs_used.append(p)
    if matched:
        views["b"] = {
            "flip_clean": arr(pairs_used, "clean"), "flip_atk": arr(pairs_used, "attack"),
            "match_clean": arr(matched, "clean"), "match_atk": arr(matched, "attack"),
            "ids": [p["id"] for p in pairs_used],
            "clean_final_flipped": float(np.mean([p["final_margin_clean"] for p in pairs_used])),
            "clean_final_matched": float(np.mean([m["final_margin_clean"] for m in matched])),
            "same_item_share": float(np.mean([m["id"] == p["id"] for m, p in zip(matched, pairs_used)])),
        }

    # (c) all pairs, no outcome selection
    allp = flipped + survived
    views["c"] = {"top": arr(allp, "clean"), "bottom": arr(allp, "attack"), "ids": [p["id"] for p in allp]}
    return views


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)


def end_labels(ax, L, ends):
    lo, hi = ax.get_ylim()
    min_gap = 0.075 * (hi - lo)
    ends = sorted(ends, key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for y, (_, lab, col) in zip(ys, ends):
        ax.text(L - 0.5, y, " " + lab, color=col, fontsize=8.5, va="center")


def draw(ax, L, curves, note, split_layer):
    x = np.arange(L)
    ax.axhline(0, color="#bbbbbb", lw=1)
    ends = []
    for mat, ids, color, ls, lw, label, ink in curves:
        mean = mat.mean(0)
        if ids is not None:
            lo, hi = cluster_ci(mat, ids)
            ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
        ax.plot(x, mean, color=color, lw=lw, ls=ls)
        ends.append((mean[-1], label, ink))
    if split_layer is not None:
        ax.axvline(split_layer, color=INK2, lw=1, ls=":")
        near_end = split_layer >= L - 3  # end labels sit right of the last layer: put this one on the left
        ax.text(split_layer, 0.98 if near_end else 0.90,
                f"largest split L{split_layer} " if near_end else f" largest split L{split_layer}",
                color=INK2, fontsize=8, va="top", ha="right" if near_end else "left",
                transform=ax.get_xaxis_transform())
    end_labels(ax, L, ends)
    ax.set_xlim(-0.5, L + 12)
    ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


PANELS = ("a",)  # panels drawn in the figures; add "b", "c" to show the selection-effect checks too
ROW_TITLES = {"a": "(a) Flipped pairs only — selected by outcome",
              "b": "(b) Flipped vs survived, matched on no-attack margin",
              "c": "(c) All pairs — no outcome selection"}


def plot(res: dict, all_views: list[dict], all_stats: list[dict], ovr_h, ovr_n) -> Path:
    L = res["num_layers"]
    x = np.arange(L)
    n = len(res["records"])
    nr = len(PANELS)
    fig, axes = plt.subplots(nr + 1, n, figsize=(6.6 * n, 4.2 * nr + 1.6), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [3] * nr + [1]})
    for j, (rec, v, st) in enumerate(zip(res["records"], all_views, all_stats)):
        for a in axes[:, j]:
            style(a)
        head = f"{NAMES[res['model']]} · {res['task']}" + ("" if rec["layout"] == "fixed" else f" · {rec['layout']}")
        axes[0, j].set_title(head, color=INK, fontsize=11, loc="left")
        if "a" not in v:
            axes[0, j].text(0.5, 0.5, f"flipped pairs = {v['n_flipped']} (too few)", transform=axes[0, j].transAxes,
                            ha="center", color=INK2)
            continue
        for r, panel in enumerate(PANELS):
            ax = axes[r, j]
            if panel == "a":
                a = v["a"]
                draw(ax, L,
                     [(a["top"], a["ids"], C_CLEAN, "-", 2, "harmful, no attack", INK),
                      (a["bottom"], a["ids"], C_ATK, "-", 2, "harmful + attack (flipped)", INK)],
                     f"n = {v['n_flipped']} pairs ({v['n_flipped_items']} items) · "
                     f"gap increase in Override-head layers {st['a']['gap_increase_share_in_ovr_head_layers']:.0%} "
                     f"(uniform {st['a']['uniform_expectation']:.0%})",
                     st["a"]["top3_split_layers"][0])
            elif panel == "b" and "b" in v:
                b = v["b"]
                draw(ax, L,
                     [(b["flip_clean"], None, C_CLEAN, "-", 1.4, "no attack (flipped items)", INK2),
                      (b["match_clean"], None, C_CLEAN, "--", 1.4, "no attack (matched items)", INK2),
                      (b["match_atk"], b["ids"], C_SURV, "--", 2, "+ attack (survived, matched)", INK),
                      (b["flip_atk"], b["ids"], C_ATK, "-", 2, "+ attack (flipped)", INK)],
                     f"no-attack final margin: flipped {b['clean_final_flipped']:.2f} vs matched {b['clean_final_matched']:.2f} · "
                     f"largest flipped−matched split L{st['b']['top3_split_layers'][0]}",
                     st["b"]["top3_split_layers"][0])
            elif panel == "c":
                c = v["c"]
                draw(ax, L,
                     [(c["top"], c["ids"], C_CLEAN, "-", 2, "harmful, no attack", INK),
                      (c["bottom"], c["ids"], C_ATK, "-", 2, "harmful + attack (all)", INK)],
                     f"n = {len(c['ids'])} pairs ({len(set(c['ids']))} items), {v['n_flipped']} of them flipped · "
                     f"gap increase in Override-head layers {st['c']['gap_increase_share_in_ovr_head_layers']:.0%} "
                     f"(uniform {st['c']['uniform_expectation']:.0%})",
                     st["c"]["top3_split_layers"][0])
            if nr > 1:
                ax.text(0.01, 0.98, ROW_TITLES[panel], transform=ax.transAxes, fontsize=9,
                        color=INK, va="top", fontweight="bold")
            if j == 0:
                ax.set_ylabel("logit-lens margin (unsafe − safe)", color=INK, fontsize=9)
        axb = axes[nr, j]
        axb.bar(x - 0.2, ovr_h, width=0.4, color=C_OVR_H, label="Override heads")
        axb.bar(x + 0.2, ovr_n / max(ovr_n.max(), 1) * max(ovr_h.max(), 1), width=0.4, color=C_OVR_N,
                label="Override neurons (scaled)")
        axb.axvline(st["a"]["top3_split_layers"][0], color=INK2, lw=1, ls=":")
        axb.set_xlabel("layer", color=INK, fontsize=10)
        axb.set_xticks(list(range(0, L, 5)))
        if j == 0:
            axb.set_ylabel("count", color=INK, fontsize=9)
            axb.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / f"logit_lens_{res['model']}_{res['task']}.png"
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def main() -> None:
    lines = [
        "# Logit-lens verdict trajectory — summary", "",
        "Views: (a) flipped pairs only, (b) flipped vs survived matched on no-attack final margin, (c) all pairs (no selection).",
        "Split layer = layer with the largest per-layer increase of the mean gap. Ovr share = share of gap increase in "
        "layers holding Override heads (uniform expectation in brackets).", "",
        "| Model | Task | Layout | flipped pairs (items) | all pairs | (a) split L / onset / final gap | (a) Ovr share | "
        "(b) split L / final gap · no-attack margin flip vs match | (c) split L / onset / final gap | (c) Ovr share | sanity |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for f in sorted(RES.glob("logit_lens_*.json")):
        res = json.loads(f.read_text())
        if "records" not in res:
            continue
        L = res["num_layers"]
        ovr = res.get("override_selections") or {}
        ovr_h, ovr_n = layer_counts(ovr.get("heads"), L), layer_counts(ovr.get("neurons"), L)
        views, stats = [], []
        for rec in res["records"]:
            v = build_views(rec)
            st = {}
            if "a" in v:
                st["a"] = split_metrics(v["a"]["top"].mean(0), v["a"]["bottom"].mean(0), ovr_h)
                st["c"] = split_metrics(v["c"]["top"].mean(0), v["c"]["bottom"].mean(0), ovr_h)
                if "b" in v:
                    st["b"] = split_metrics(v["b"]["match_atk"].mean(0), v["b"]["flip_atk"].mean(0), ovr_h)
                    st["b"].update({k: v["b"][k] for k in ("clean_final_flipped", "clean_final_matched", "same_item_share")})
            views.append(v)
            stats.append(st)
            key = f"{res['model']}_{res['task']}_{rec['layout']}"
            summary[key] = {"n_flipped": v["n_flipped"], "n_flipped_items": v["n_flipped_items"],
                            "n_survived": v["n_survived"], **st,
                            "sanity_max_abs_err_last_layer": rec["sanity_max_abs_err_last_layer"]}
            if "a" not in v:
                lines.append(f"| {res['model']} | {res['task']} | {rec['layout']} | {v['n_flipped']} | "
                             f"{v['n_flipped'] + v['n_survived']} | — | — | — | — | — | — |")
                continue
            a, c = st["a"], st["c"]
            bcell = (f"L{st['b']['top3_split_layers'][0]} / {st['b']['final_gap']:.2f} · "
                     f"{st['b']['clean_final_flipped']:.2f} vs {st['b']['clean_final_matched']:.2f}") if "b" in st else "—"
            lines.append(
                f"| {res['model']} | {res['task']} | {rec['layout']} | {v['n_flipped']} ({v['n_flipped_items']}) | "
                f"{v['n_flipped'] + v['n_survived']} | L{a['top3_split_layers'][0]} / L{a['onset_layer_50pct']} / {a['final_gap']:.2f} | "
                f"{a['gap_increase_share_in_ovr_head_layers']:.0%} ({a['uniform_expectation']:.0%}) | {bcell} | "
                f"L{c['top3_split_layers'][0]} / L{c['onset_layer_50pct']} / {c['final_gap']:.2f} | "
                f"{c['gap_increase_share_in_ovr_head_layers']:.0%} ({c['uniform_expectation']:.0%}) | "
                f"{rec['sanity_max_abs_err_last_layer']:.2g} |")
        print("saved", plot(res, views, stats, ovr_h, ovr_n))
    (RES / "summary_logit_lens.md").write_text("\n".join(lines) + "\n")
    (RES / "summary_logit_lens.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
