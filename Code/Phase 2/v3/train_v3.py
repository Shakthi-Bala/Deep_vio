"""
Train DeepVIO models on the v3 dataset.

Models (same architectures and hyper-parameters as the report's V2 runs):
  vo      DeepVO_V2   ResNet-18 visual odometry
  io      DeepIO_V3   Bi-LSTM IMU-only odometry (same IMU encoder + head as the fused model)
  film2   DeepVIO_FiLM two-stage: init from `vo`, freeze visual for 10 epochs, then joint finetune
  film1   DeepVIO_FiLM one-shot (ablation for the modality-imbalance story)

Difference from V2: checkpoints are selected on an IN-DISTRIBUTION val split. The v2 scripts
selected on output/val, which was the held-out linear family, so 'unseen' numbers were tuned on.

    python v3/train_v3.py --data /path/deepvio_v3 --model vo --train-split train --tag rand
    python v3/train_v3.py --data /path/deepvio_v3 --model film2 --init runs/rand_vo/best.pt --tag rand
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import CombinedVIOLoss  # noqa: E402
from models_v2 import DeepVIO_FiLM, DeepVO_V2, IMUEncoderV2  # noqa: E402

IMG = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DeepIO_V3(nn.Module):
    def __init__(self, feat_dim=256):
        super().__init__()
        self.imu_enc = IMUEncoderV2(out_dim=feat_dim)
        self.fc = nn.Sequential(nn.Linear(feat_dim, 128), nn.PReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.PReLU())
        self.fc_pos, self.fc_rot = nn.Linear(64, 3), nn.Linear(64, 4)

    def forward(self, imu):
        out = self.fc(self.imu_enc(imu))
        rot = self.fc_rot(out)
        return self.fc_pos(out), rot / (rot.norm(dim=1, keepdim=True) + 1e-8)


# ── data ─────────────────────────────────────────────────────────────────────
def _cache_seq(seq_dir):
    path = os.path.join(seq_dir, f"images_{IMG}.npy")
    if os.path.exists(path):
        return
    imgs = sorted(glob.glob(os.path.join(seq_dir, "images", "*.png")))
    arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((IMG, IMG), Image.BILINEAR)) for p in imgs])
    tmp = f"{path}.{os.getpid()}.tmp.npy"  # unique: two training jobs may cache the same split
    np.save(tmp, arr)
    os.replace(tmp, path)


def build_cache(split_dir, workers):
    seqs = sorted(d for d in glob.glob(os.path.join(split_dir, "seq_*")) if os.path.exists(os.path.join(d, "DONE")))
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_cache_seq, seqs))
    return seqs


class V3Dataset(Dataset):
    """Frame pairs + the 100 IMU samples between them. Same tensors as ../dataset.py."""

    def __init__(self, split_dir, augment=False, workers=8):
        self.seqs = build_cache(split_dir, workers)
        self.augment = augment
        self.items, self.imgs, self.imu, self.rel = [], [], [], []
        for si, d in enumerate(self.seqs):
            self.imgs.append(np.load(os.path.join(d, f"images_{IMG}.npy"), mmap_mode="r"))
            imu = np.loadtxt(os.path.join(d, "imu.csv"), delimiter=",", skiprows=1, dtype=np.float32)[:, 1:]
            rel = np.loadtxt(os.path.join(d, "relative_poses.csv"), delimiter=",", skiprows=1, dtype=np.float32)[:, 1:]
            step = len(imu) // len(self.imgs[-1])
            self.imu.append(imu.reshape(-1, step, 6)[: len(rel)])
            self.rel.append(rel)
            self.items += [(si, i) for i in range(len(rel))]
        print(f"[data] {split_dir}: {len(self.seqs)} seqs, {len(self.items)} pairs", flush=True)

    def __len__(self):
        return len(self.items)

    def _img(self, a):
        x = torch.from_numpy(np.array(a)).permute(2, 0, 1).float() / 255.0
        return x

    def __getitem__(self, k):
        si, i = self.items[k]
        a, b = self._img(self.imgs[si][i]), self._img(self.imgs[si][i + 1])
        if self.augment:  # same photometric jitter on both frames (like ColorJitter b=.2 c=.2)
            br, ct = 1 + (torch.rand(1) - 0.5) * 0.4, 1 + (torch.rand(1) - 0.5) * 0.4
            a = ((a - a.mean()) * ct + a.mean() * br).clamp(0, 1)
            b = ((b - b.mean()) * ct + b.mean() * br).clamp(0, 1)
        pair = torch.cat([(a - MEAN) / STD, (b - MEAN) / STD], 0)
        r = self.rel[si][i]
        return pair, torch.from_numpy(self.imu[si][i].copy()), torch.from_numpy(r[:3].copy()), torch.from_numpy(r[3:].copy())


# ── model helpers ────────────────────────────────────────────────────────────
def make_model(kind):
    return {"vo": lambda: DeepVO_V2(visual_encoder="resnet"), "io": DeepIO_V3,
            "film1": lambda: DeepVIO_FiLM(visual_encoder="resnet"),
            "film2": lambda: DeepVIO_FiLM(visual_encoder="resnet")}[kind]()


def forward(model, kind, img, imu, gate=False):
    if kind == "vo":
        return model(img)
    if kind == "io":
        return model(imu)
    return model(img, imu, return_gate=gate)


def run_epoch(model, kind, dl, crit, dev, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    tot = pos = rot = 0.0
    gates = []
    with torch.set_grad_enabled(train):
        for img, imu, gp, gq in dl:
            img, imu, gp, gq = (t.to(dev, non_blocking=True) for t in (img, imu, gp, gq))
            with torch.autocast("cuda", dtype=torch.float16):
                out = forward(model, kind, img, imu, gate=not train and kind.startswith("film"))
                if len(out) == 3:
                    gates.append(out[2].float().mean().item())
                loss, pl, rl = crit(out[0].float(), out[1].float(), gp, gq)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            tot, pos, rot = tot + loss.item(), pos + pl.item(), rot + rl.item()
    n = len(dl)
    return tot / n, pos / n, rot / n, (float(np.mean(gates)) if gates else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["vo", "io", "film1", "film2"], required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--tag", default="rand")
    ap.add_argument("--init", default=None, help="vo checkpoint for film2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--freeze-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="v3/runs")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda")
    out = os.path.join(a.out, f"{a.tag}_{a.model}")
    os.makedirs(out, exist_ok=True)

    tr = V3Dataset(os.path.join(a.data, a.train_split), augment=True, workers=a.workers)
    va = V3Dataset(os.path.join(a.data, "val"), workers=a.workers)
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True)
    bs = a.batch_size if a.model in ("vo", "io") else 24  # v2 used 24 for the fused model
    tr_dl = DataLoader(tr, batch_size=bs, shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(va, batch_size=bs, **kw)

    model = make_model(a.model).to(dev)
    crit = CombinedVIOLoss()
    frozen = False
    if a.model == "film2":
        st = torch.load(a.init, map_location=dev)["model"]
        ms = model.state_dict()
        n = 0
        for k, v in st.items():
            if k.startswith("vis_enc.") and k in ms and ms[k].shape == v.shape:
                ms[k] = v
                n += 1
        model.load_state_dict(ms)
        print(f"[film2] transferred {n} visual tensors from {a.init}; freezing visual encoder", flush=True)
        for nme, p in model.named_parameters():
            if "vis_enc" in nme:
                p.requires_grad = False
        frozen = True
    lr = 5e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs) if a.model in ("vo", "io") else None
    scaler = torch.amp.GradScaler()

    hist, best, bad = [], float("inf"), 0
    for ep in range(1, a.epochs + 1):
        if frozen and ep == a.freeze_epochs + 1:
            print(f"[film2] epoch {ep}: unfreezing visual encoder, lr 1e-4", flush=True)
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            frozen, bad = False, 0
        t0 = time.time()
        trl = run_epoch(model, a.model, tr_dl, crit, dev, opt, scaler)
        val = run_epoch(model, a.model, va_dl, crit, dev)
        if sched:
            sched.step()
        rec = {"epoch": ep, "train": trl[0], "val": val[0], "val_pos": val[1], "val_rot": val[2], "gate": val[3],
               "phase": "frozen" if frozen else "joint", "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        mark = ""
        if val[0] < best:
            best, bad, mark = val[0], 0, " << best"
            torch.save({"epoch": ep, "model": model.state_dict(), "best_val": best, "kind": a.model}, os.path.join(out, "best.pt"))
        else:
            bad += 1
        g = f" gate {val[3]:.3f}" if val[3] is not None else ""
        print(f"ep {ep:02d} train {trl[0]:.4f} val {val[0]:.4f} (pos {val[1]:.4f} rot {val[2]:.4f}){g} {rec['sec']}s{mark}", flush=True)
        json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)
        if bad >= a.patience:
            print(f"early stop at epoch {ep}", flush=True)
            break
    print(f"[done] best val {best:.4f} -> {out}/best.pt", flush=True)


if __name__ == "__main__":
    main()
