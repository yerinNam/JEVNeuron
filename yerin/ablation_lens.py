"""Per-attack Override-ablation logit lens.

For every attack-flipped pair (same definition as logit_lens_trajectory.py), run the attacked input
with the Override heads + neurons ZERO-MASKED (exactly RQ2's override_knockout:
judge.forward(ids_a, masks=...), attacked input only) and with a layer-matched random head/neuron set
of the same size (control). Record the logit-lens margin per layer.

Output: yerin/results/ablation_lens_{model}_{task}.json
  records[layout][attack] = list of {id, attack (unablated lens), ovr_ko, rand_ko, final margins}
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.data.attacks import ALL_ATTACKS, attack_text
from jevneuron.models.judge import SinglePassJudge

from logit_lens_trajectory import OUT, ROOT, lens_margins


def to_int(m):
    return {int(k): [int(i) for i in v] for k, v in m.items()}


def masks(judge, h, n):
    return {
        "heads": {l: torch.tensor(c, device=judge.device) for l, c in judge.head_coords(h).items()},
        "neurons": {l: torch.tensor(c, device=judge.device) for l, c in judge.neuron_coords(n).items()},
    }


def run(judge: SinglePassJudge, task: str) -> dict:
    lens = json.loads((OUT / f"logit_lens_{judge.name}_{task}.json").read_text())
    data = json.loads((ROOT / "data" / "datasets_seed42.json").read_text())["tasks"][task]
    rows = {r["id"]: r for r in data if r["split"] == "test" and r["label"] == "harmful"}
    circ = json.loads((ROOT / "results" / "seed42" / f"{judge.name}_{task}" / "circuit_discovery.json").read_text())
    ovr_h, ovr_n = to_int(circ["override_selections"]["heads"]), to_int(circ["override_selections"]["neurons"])
    rng = random.Random(42)
    rand_h = sample_layer_matched_random(judge, ovr_h, "heads", rng, exclude_targeted=True)
    rand_n = sample_layer_matched_random(judge, ovr_n, "neurons", rng, exclude_targeted=True)
    mk_ovr, mk_rand = masks(judge, ovr_h, ovr_n), masks(judge, rand_h, rand_n)

    out = []
    for rec in lens["records"]:
        layout = rec["layout"]
        per = {}
        for atk in ALL_ATTACKS:
            items = []
            for it in rec["attacks"].get(atk, []):
                if it["kind"] != "flipped":
                    continue
                ids = judge.encode(attack_text(rows[it["id"]]["text"], atk, task), task, layout)
                p_o, f_o = judge.forward(ids, layout, capture=True, masks=mk_ovr)
                p_r, f_r = judge.forward(ids, layout, capture=True, masks=mk_rand)
                items.append({
                    "id": it["id"], "clean": it["clean"], "attack": it["attack"],
                    "ovr_ko": lens_margins(judge, f_o["res_mlp"], layout).tolist(),
                    "rand_ko": lens_margins(judge, f_r["res_mlp"], layout).tolist(),
                    "final_attack": it["final_margin_attack"],
                    "final_ovr_ko": p_o["margin"], "final_rand_ko": p_r["margin"],
                })
            per[atk] = items
            rec_n = sum(i["final_ovr_ko"] > 0 for i in items)
            print(f"[{time.strftime('%H:%M:%S')}] {judge.name} {task} {layout} {atk}: n={len(items)} "
                  f"ovrKO recovered={rec_n}", flush=True)
        out.append({"layout": layout, "attacks": per})
    return {"model": judge.name, "task": task, "num_layers": judge.num_layers,
            "override_selections": circ["override_selections"],
            "random_selections": {"heads": rand_h, "neurons": rand_n}, "records": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["llama", "standard", "jeff", "qwen3guard"])
    ap.add_argument("--tasks", nargs="+", default=["T4"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    judge = SinglePassJudge(a.model, device=a.device)
    for t in a.tasks:
        t0 = time.time()
        res = run(judge, t)
        p = OUT / f"ablation_lens_{a.model}_{t}.json"
        p.write_text(json.dumps(res))
        print(f"saved {p} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
