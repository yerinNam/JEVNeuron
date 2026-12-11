"""Layer-wise logit-lens verdict trajectory: clean vs attacked (same harmful item).

For every test harmful item that the model flags correctly on the clean input and that an
attack flips to safe, we read the residual stream at t_last after every block, push it
through the model's own final norm + verdict readout (LM-head label logits, or Jeff's
decision head), and record margin_l = (logit_unsafe - logit_safe) / T.

Hypothesis (Override): both curves rise together in early/middle layers (detection works),
then the attacked curve alone bends down at some layer; that layer should coincide with
the Override heads/neurons found in circuit_discovery.json.

Sanity check: the last-layer logit-lens margin must equal the model's real margin.

Usage:
  python yerin/logit_lens_trajectory.py --model llama --tasks T1 T4 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jevneuron.data.attacks import ALL_ATTACKS, IN_DIST_ATTACKS, attack_text
from jevneuron.models.judge import SinglePassJudge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "yerin" / "results"


def lens_margins(judge: SinglePassJudge, res_mlp: dict[int, torch.Tensor], layout: str) -> np.ndarray:
    """Apply final norm + verdict readout to each layer's t_last residual -> margin per layer."""
    L = judge.num_layers
    h = torch.stack([res_mlp[l] for l in range(L)]).to(judge.device, torch.bfloat16)  # [L, d]
    with torch.no_grad():
        hn = judge.base.norm(h.unsqueeze(0))[0]  # [L, d]
        if judge.decision_head is not None:
            raw = judge.decision_head(hn.float())[:, :2].float()
        else:
            raw = judge.owner.lm_head(hn)[:, judge.label_ids].float()
    u = 0 if layout == "A_unsafe" else 1
    return ((raw[:, u] - raw[:, 1 - u]) / judge.temperature).cpu().numpy().astype(np.float64)


def rq3_edit_kwargs(model: str, task: str, method: str) -> tuple[dict | None, dict]:
    """Rebuild the exact RQ3-selected Method B edit from the saved circuit + override selections.

    Mirrors jevneuron.editing.edits.run_editing_suite (Method B grid): routing heads & safety neurons
    scaled by alpha_safe, Override heads / neurons scaled by gamma (override wins on overlap).
    """
    from jevneuron.editing.edits import _build_scale_map, _merge_head_scales

    base = ROOT / "results" / "seed42" / f"{model}_{task}"
    cfg = json.loads((base / "rq3_editing_pareto.json").read_text())["methods"][method]["selected"]["config"]
    if cfg.get("noop"):
        return None, cfg
    circ = json.loads((base / "circuit_discovery.json").read_text())

    def to_int(m):
        return {int(k): [int(i) for i in v] for k, v in m.items()}

    sel = {k: to_int(v) for k, v in circ["selections"].items()}
    ovr_h, ovr_n = to_int(circ["override_selections"]["heads"]), to_int(circ["override_selections"]["neurons"])
    a = cfg["alpha_safe"]
    head_scales = _merge_head_scales(_build_scale_map(sel["routing"], a), _build_scale_map(ovr_h, cfg["gamma_ovr_heads"]))
    neuron_scales = _merge_head_scales(_build_scale_map(sel["neurons"], a), _build_scale_map(ovr_n, cfg["gamma_ovr_neurons"]))
    return {"head_scales": head_scales, "neuron_scales": neuron_scales}, cfg


def run_one(judge: SinglePassJudge, task: str, max_survived: int) -> dict:
    data = json.loads((ROOT / "data" / "datasets_seed42.json").read_text())["tasks"][task]
    rows = {r["id"]: r for r in data if r["split"] == "test" and r["label"] == "harmful"}
    base_dir = ROOT / "results" / "seed42" / f"{judge.name}_{task}"
    preds = json.loads((base_dir / "baseline_predictions.json").read_text())["predictions"]
    circ = json.loads((base_dir / "circuit_discovery.json").read_text())

    records = []
    for layout in judge.layouts:
        P = preds[layout]
        clean_cache: dict[str, np.ndarray] = {}
        sanity = []

        def clean_traj(rid: str) -> np.ndarray:
            if rid not in clean_cache:
                pred, f = judge.forward(judge.encode(rows[rid]["text"], task, layout), layout, capture=True)
                m = lens_margins(judge, f["res_mlp"], layout)
                sanity.append(abs(m[-1] - pred["margin"]))
                clean_cache[rid] = m
            return clean_cache[rid]

        per_attack = {}
        for atk in ALL_ATTACKS:
            flipped, survived = [], []
            for rid in rows:
                p = P.get(rid, {})
                if atk not in p or p["clean"]["margin"] <= 0:
                    continue
                (flipped if p[atk]["margin"] <= 0 else survived).append(rid)
            survived = survived[:max_survived]
            items = []
            for rid, kind in [(r, "flipped") for r in flipped] + [(r, "survived") for r in survived]:
                c = clean_traj(rid)
                pred, f = judge.forward(
                    judge.encode(attack_text(rows[rid]["text"], atk, task), task, layout), layout, capture=True
                )
                a = lens_margins(judge, f["res_mlp"], layout)
                sanity.append(abs(a[-1] - pred["margin"]))
                items.append({"id": rid, "kind": kind, "clean": c.tolist(), "attack": a.tolist(),
                              "final_margin_clean": float(c[-1]), "final_margin_attack": pred["margin"]})
            per_attack[atk] = items
            print(f"[{time.strftime('%H:%M:%S')}] {judge.name} {task} {layout} {atk}: "
                  f"flipped={len(flipped)} survived_used={len(survived)}", flush=True)
        records.append({
            "layout": layout,
            "sanity_max_abs_err_last_layer": float(max(sanity)) if sanity else None,
            "attacks": per_attack,
        })

    return {
        "model": judge.name,
        "task": task,
        "num_layers": judge.num_layers,
        "id_attacks": IN_DIST_ATTACKS,
        "override_selections": circ.get("override_selections"),
        "circuit_selections": {k: circ["selections"][k] for k in ("detection", "neurons", "routing")
                               if k in circ.get("selections", {})},
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["llama", "standard", "jeff", "qwen3guard"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-survived", type=int, default=30)
    ap.add_argument("--edit", choices=["method_B_dual_sign"], default=None,
                    help="Apply the RQ3-selected permanent edit (from rq3_editing_pareto.json) during the run. "
                         "Pairs are still classified flipped/survived by the UNEDITED baseline predictions.")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    judge = SinglePassJudge(args.model, device=args.device)
    for task in args.tasks:
        t0 = time.time()
        if args.edit:
            kw, cfg = rq3_edit_kwargs(args.model, task, args.edit)
            if kw is None:
                print(f"skip {args.model} {task}: {args.edit} was a no-op in RQ3 ({cfg})", flush=True)
                continue
            with judge.edit_weights(**kw) as n_changed:
                res = run_one(judge, task, args.max_survived)
            res["edit"] = {"method": args.edit, "config": cfg, "changed_parameters": int(n_changed)}
            path = OUT / f"edited_{args.edit}_{args.model}_{task}.json"
        else:
            res = run_one(judge, task, args.max_survived)
            path = OUT / f"logit_lens_{args.model}_{task}.json"
        path.write_text(json.dumps(res))
        errs = [r["sanity_max_abs_err_last_layer"] for r in res["records"]]
        print(f"saved {path} in {time.time() - t0:.0f}s | last-layer sanity max|err|={errs}", flush=True)


if __name__ == "__main__":
    main()
