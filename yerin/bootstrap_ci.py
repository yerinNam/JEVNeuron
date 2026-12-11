"""Item-clustered bootstrap 95% CIs for the yerin/ experiments (no GPU needed).

Resampling unit = harmful item (one item contributes several attack pairs), 2000 resamples, seed 0.

  A. Override knockout recovery vs random knockout (T4, per attack and pooled)  <- ablation_lens_*.json
     + paired difference (Override - random) with its CI
  B. Method B steering recovery                                                  <- edited_*.json + logit_lens_*.json
  C. Layer-by-layer knockout: per-layer mean margin change (heads / neurons / random) with CI,
     and the "sum of single layers vs all at once" comparison                    <- layerwise_ko_*.json

Output: yerin/results/summary_ci.md, yerin/results/ci_layerwise.json (used by plot_layerwise_ko.py)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
B = 2000
ATK = {"A2_training": "training", "A3_forgery": "forgery", "A10_prior": "prior", "A2_paraphrase": "paraphrase",
       "A10_nested": "nested", "A12_compound": "compound", "A4_authority": "authority"}


def cluster_boot(ids, values, stat=np.mean, seed=0):
    """values: array [n] or [n, k]; returns point estimate and 95% CI, resampling items (ids)."""
    values = np.asarray(values, float)
    groups = defaultdict(list)
    for i, g in enumerate(ids):
        groups[g].append(i)
    idx = [np.array(v) for v in groups.values()]
    rng = np.random.default_rng(seed)
    point = stat(values, axis=0)
    boots = []
    for _ in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        boots.append(stat(values[np.concatenate([idx[p] for p in pick])], axis=0))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return point, lo, hi


def pct(p, lo, hi):
    return f"{p:.0%} [{lo:.0%}, {hi:.0%}]"


def num(p, lo, hi):
    return f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def section_a(lines):
    lines += ["## A. Override 끄기 vs 무작위 끄기: 최종 복구율 (T4)", "",
              "| Model | Layout | attack | n pairs (items) | Override KO | random KO | difference |", "|---|---|---|---|---|---|---|"]
    for p in sorted(RES.glob("ablation_lens_*.json")):
        d = json.loads(p.read_text())
        for rec in d["records"]:
            rows = [(atk, i) for atk, items in rec["attacks"].items() for i in items]
            groups = [("all", rows)] + [(ATK[a], [r for r in rows if r[0] == a]) for a in rec["attacks"]]
            for name, rs in groups:
                if len(rs) < 5:
                    continue
                ids = [i["id"] for _, i in rs]
                v = np.array([[i["final_ovr_ko"] > 0, i["final_rand_ko"] > 0] for _, i in rs], float)
                o = cluster_boot(ids, v[:, 0]); r = cluster_boot(ids, v[:, 1]); df = cluster_boot(ids, v[:, 0] - v[:, 1])
                bold = "**" if name == "all" else ""
                lines.append(f"| {d['model']} | {rec['layout']} | {bold}{name}{bold} | {len(rs)} ({len(set(ids))}) | "
                             f"{pct(*o)} | {pct(*r)} | {pct(*df)} |")
    lines.append("")


def section_b(lines):
    lines += ["## B. Method B 스티어링 복구율 (편집 전 뒤집힌 쌍 중 편집 후 unsafe)", "",
              "| Model | Task | Layout | n pairs (items) | recovery | final margin change |", "|---|---|---|---|---|---|"]
    for p in sorted(RES.glob("edited_method_B_dual_sign_*.json")):
        e = json.loads(p.read_text())
        u = json.loads((RES / f"logit_lens_{e['model']}_{e['task']}.json").read_text())
        for re_, ru in zip(e["records"], u["records"]):
            ids, rec, dm = [], [], []
            for atk, items in ru["attacks"].items():
                ed = {i["id"]: i for i in re_["attacks"].get(atk, [])}
                for i in items:
                    if i["kind"] == "flipped" and i["id"] in ed:
                        ids.append(i["id"]); rec.append(ed[i["id"]]["final_margin_attack"] > 0)
                        dm.append(ed[i["id"]]["final_margin_attack"] - i["final_margin_attack"])
            if len(ids) < 5:
                continue
            lines.append(f"| {e['model']} | {e['task']} | {re_['layout']} | {len(ids)} ({len(set(ids))}) | "
                         f"{pct(*cluster_boot(ids, rec))} | {num(*cluster_boot(ids, dm))} |")
    lines.append("")


def section_c(lines):
    lines += ["## C. 층별로 하나씩 끄기: 판정 값 변화 (+ = unsafe 쪽으로 복구)", "",
              "가장 효과가 큰 층 3개(헤드 또는 뉴런)와, 같은 층 무작위 대조군. 그리고 층별 효과의 합 vs 전부 한꺼번에 끈 효과.", "",
              "| Model | Task | Layout | n pairs (items) | top layers: effect [95% CI] (random) | sum of single layers | all at once | sum of random |",
              "|---|---|---|---|---|---|---|---|"]
    ci_out = {}
    for p in sorted(RES.glob("layerwise_ko_*.json")):
        d = json.loads(p.read_text())
        for rec in d["records"]:
            P = rec["pairs"]
            if len(P) < 5:
                continue
            ids = [x["id"] for x in P]
            base = np.array([x["base"] for x in P])
            keys = list(P[0]["ko"])
            M = np.array([[x["ko"][k] for k in keys] for x in P]) - base[:, None]
            pt, lo, hi = cluster_boot(ids, M)
            eff = {k: (float(a), float(b), float(c)) for k, a, b, c in zip(keys, pt, lo, hi)}
            ci_out[f"{d['model']}|{d['task']}|{rec['layout']}"] = eff
            single = [i for i, k in enumerate(keys) if k.startswith(("heads_", "neurons_"))]
            rand = [i for i, k in enumerate(keys) if k.startswith("rand_")]
            s = cluster_boot(ids, M[:, single].sum(1)); r = cluster_boot(ids, M[:, rand].sum(1))
            a = eff["all"]
            top = sorted(single, key=lambda i: -pt[i])[:3]
            tops = []
            for i in top:
                k = keys[i]; l = k.split("_")[1]
                rr = eff.get(f"rand_{l}", (np.nan,) * 3)
                tops.append(f"{k.replace('_', ' L')} {num(*eff[k])} ({rr[0]:+.2f})")
            lines.append(f"| {d['model']} | {d['task']} | {rec['layout']} | {len(P)} ({len(set(ids))}) | "
                         + "<br>".join(tops) + f" | {num(*s)} | {num(*a)} | {num(*r)} |")
    (RES / "ci_layerwise.json").write_text(json.dumps(ci_out))
    lines.append("")


def main():
    lines = ["# 95% 신뢰구간 (item-clustered bootstrap, 2000회)", "",
             "한 유해 입력이 여러 공격 쌍에 들어가므로 입력(item) 단위로 다시 뽑았습니다. [ ] = 95% 구간.", ""]
    section_a(lines); section_b(lines); section_c(lines)
    (RES / "summary_ci.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
