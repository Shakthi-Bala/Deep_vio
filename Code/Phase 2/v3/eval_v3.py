"""
Evaluate v3 checkpoints on whole sequences.

For every sequence in each split, predict all relative poses, integrate them from the
ground-truth initial pose (position AND orientation; v2's eval assumed identity), and report:
  ATE  = RMSE of position over the sequence (no alignment, as in the report)
  drift = final position error / path length
  loss = per-frame test loss (L1 position + geodesic rotation), as in the report's Table I

    python v3/eval_v3.py --data /path/deepvio_v3 --splits test unseen \
        --models vo=v3/runs/rand_vo/best.pt film2=v3/runs/rand_film2/best.pt --out v3/results/rand
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CombinedVIOLoss  # noqa: E402
from train_v3 import V3Dataset, forward, make_model  # noqa: E402


def q2R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def integrate(rp, rq, p0, R0):
    p, R = [p0], R0.copy()
    for t, q in zip(rp, rq):
        p.append(p[-1] + R @ t)
        R = R @ q2R(q)
    return np.array(p)


@torch.no_grad()
def predict(model, kind, ds, idx, dev):
    dl = DataLoader(Subset(ds, idx), batch_size=64, num_workers=4)
    P, Q, G = [], [], []
    for img, imu, _, _ in dl:
        out = forward(model, kind, img.to(dev), imu.to(dev), gate=kind.startswith("film"))
        P.append(out[0].float().cpu().numpy())
        Q.append(out[1].float().cpu().numpy())
        if len(out) == 3:
            G.append(out[2].float().cpu().numpy().ravel())
    return np.concatenate(P), np.concatenate(Q), (np.concatenate(G) if G else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "unseen"])
    ap.add_argument("--models", nargs="+", required=True, help="name=path/to/best.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    crit = CombinedVIOLoss()

    models = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=dev)
        m = make_model(ck["kind"]).to(dev).eval()
        m.load_state_dict(ck["model"])
        models[name] = (m, ck["kind"])

    summary = {}
    for split in a.splits:
        ds = V3Dataset(os.path.join(a.data, split))
        per_seq, traj = [], {}
        for si, sd in enumerate(ds.seqs):
            idx = [k for k, (s, _) in enumerate(ds.items) if s == si]
            gt = np.loadtxt(os.path.join(sd, "groundtruth.csv"), delimiter=",", skiprows=1)
            p0, R0 = gt[0, 1:4], q2R(gt[0, 4:8])
            path_len = np.linalg.norm(np.diff(gt[:, 1:4], axis=0), axis=1).sum()
            rel = ds.rel[si]
            meta = json.load(open(os.path.join(sd, "meta.json")))
            rec = {"seq": os.path.basename(sd), "family": meta["family"], "texture": meta["texture"], "path_m": path_len}
            name = os.path.basename(sd)
            traj[f"{name}/gt"] = gt[:, 1:4]
            for mn, (m, kind) in models.items():
                P, Q, G = predict(m, kind, ds, idx, dev)
                est = integrate(P, Q, p0, R0)
                n = min(len(est), len(gt))
                err = np.linalg.norm(est[:n] - gt[:n, 1:4], axis=1)
                loss = crit(torch.tensor(P), torch.tensor(Q), torch.tensor(rel[:, :3]), torch.tensor(rel[:, 3:]))
                rec[mn] = {"ate": float(np.sqrt(np.mean(err ** 2))), "drift_pct": float(100 * err[-1] / path_len),
                           "loss": float(loss[0]), "pos": float(loss[1]), "rot": float(loss[2]),
                           "gate": float(G.mean()) if G is not None else None}
                traj[f"{name}/{mn}"] = est
                if G is not None:
                    traj[f"{name}/{mn}_gate"] = G
            per_seq.append(rec)
            print(split, rec["seq"], rec["family"], {k: round(v["ate"], 2) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
        np.savez_compressed(os.path.join(a.out, f"traj_{split}.npz"), **traj)
        agg = {}
        for mn in models:
            ates = [r[mn]["ate"] for r in per_seq]
            agg[mn] = {"ate_mean": float(np.mean(ates)), "ate_median": float(np.median(ates)),
                       "drift_pct_mean": float(np.mean([r[mn]["drift_pct"] for r in per_seq])),
                       "loss_mean": float(np.mean([r[mn]["loss"] for r in per_seq]))}
            gs = [r[mn]["gate"] for r in per_seq if r[mn]["gate"] is not None]
            if gs:
                agg[mn]["gate_mean"] = float(np.mean(gs))
        summary[split] = {"aggregate": agg, "sequences": per_seq}
        print(f"== {split}", json.dumps(agg, indent=1), flush=True)
    json.dump(summary, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
