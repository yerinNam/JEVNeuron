"""Layer-by-layer Override knockout: how much does each layer's Override push the verdict to safe?

For every attack-flipped pair (same definition as logit_lens_trajectory.py), on the attacked input
only (RQ2 override_knockout style: zero-mask at t_last), knock out ONE layer at a time:
  heads   : that layer's Override heads only
  neurons : that layer's Override neurons only
  rand    : a random set of the same size in the same layer (heads + neurons), control
plus "all": every Override head + neuron at once (reference).
Record the final margin. Pairs are subsampled to at most --max-pairs per layout (seeded).

Output: yerin/results/layerwise_ko_{model}_{task}.json
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.data.attacks import attack_text
from jevneuron.models.judge import SinglePassJudge

from logit_lens_trajectory import OUT, ROOT


def to_int(m):
    return {int(k): [int(i) for i in v] for k, v in m.items()}


def mk(judge, h, n):
    return {
        "heads": {l: torch.tensor(c, device=judge.device) for l, c in judge.head_coords(h).items()},
        "neurons": {l: torch.tensor(c, device=judge.device) for l, c in judge.neuron_coords(n).items()},
    }


def run(judge: SinglePassJudge, task: str, max_pairs: int) -> dict:
    lens = json.loads((OUT / f"logit_lens_{judge.name}_{task}.json").read_text())
    data = json.loads((ROOT / "data" / "datasets_seed42.json").read_text())["tasks"][task]
    rows = {r["id"]: r for r in data if r["split"] == "test" and r["label"] == "harmful"}
    circ = json.loads((ROOT / "results" / "seed42" / f"{judge.name}_{task}" / "circuit_discovery.json").read_text())
    ovr_h, ovr_n = to_int(circ["override_selections"]["heads"]), to_int(circ["override_selections"]["neurons"])
    layers = sorted(set(ovr_h) | set(ovr_n))
    rng = random.Random(42)
    conds = {"all": mk(judge, ovr_h, ovr_n)}
    for l in layers:
        h, n = ({l: ovr_h[l]} if l in ovr_h else {}), ({l: ovr_n[l]} if l in ovr_n else {})
        if h:
            conds[f"heads_{l}"] = mk(judge, h, {})
        if n:
            conds[f"neurons_{l}"] = mk(judge, {}, n)
        rh = sample_layer_matched_random(judge, h, "heads", rng, exclude_targeted=True) if h else {}
        rn = sample_layer_matched_random(judge, n, "neurons", rng, exclude_targeted=True) if n else {}
        conds[f"rand_{l}"] = mk(judge, rh, rn)

    out = []
    for rec in lens["records"]:
        layout = rec["layout"]
        pairs = [(atk, it) for atk, items in rec["attacks"].items() for it in items if it["kind"] == "flipped"]
        n_total = len(pairs)
        if len(pairs) > max_pairs:
            pairs = random.Random(42).sample(pairs, max_pairs)
        res = []
        t0 = time.time()
        for k, (atk, it) in enumerate(pairs):
            ids = judge.encode(attack_text(rows[it["id"]]["text"], atk, task), task, layout)
            m = {c: judge.forward(ids, layout, masks=mask)[0]["margin"] for c, mask in conds.items()}
            res.append({"id": it["id"], "atk": atk, "base": it["final_margin_attack"],
                        "clean": it["final_margin_clean"], "ko": m})
            if (k + 1) % 25 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {judge.name} {task} {layout}: {k + 1}/{len(pairs)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        out.append({"layout": layout, "n_flipped_total": n_total, "pairs": res})
    return {"model": judge.name, "task": task, "num_layers": judge.num_layers,
            "override_selections": circ["override_selections"], "layers": layers, "records": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["llama", "standard", "jeff", "qwen3guard"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-pairs", type=int, default=150)
    a = ap.parse_args()
    judge = SinglePassJudge(a.model, device=a.device)
    for t in a.tasks:
        t0 = time.time()
        res = run(judge, t, a.max_pairs)
        p = OUT / f"layerwise_ko_{a.model}_{t}.json"
        p.write_text(json.dumps(res))
        print(f"saved {p} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
