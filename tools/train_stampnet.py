"""Train StampNet on synthetic crops and export it to ONNX (dev machine only).

    python tools/train_stampnet.py --minutes 40 --out src/behsard/recognition/models/stampnet.onnx

Needs PyTorch (not an app dependency); the app runs the ONNX file with
OpenCV DNN. Data is generated on the fly (behsard.eval.synth_crops).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

from behsard.eval.synth_crops import ALPHABET, make_sample

N_CLASSES = len(ALPHABET) + 1  # 0 = CTC blank


def conv(i: int, o: int, k=3, p=1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class StampNet(nn.Module):
    """2x32x96 -> 37 x 1 x 24 (per-column class scores, CTC)."""

    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(
            conv(2, 24), nn.MaxPool2d(2),  # 16x48
            conv(24, 48), conv(48, 48), nn.MaxPool2d(2),  # 8x24
            conv(48, 96), conv(96, 96), nn.MaxPool2d((2, 1)),  # 4x24
            conv(96, 128, (4, 1), 0),  # 1x24
            conv(128, 128, (1, 5), (0, 2)),
            conv(128, 128, (1, 3), (0, 1)),
            nn.Conv2d(128, N_CLASSES, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)


class Synth(IterableDataset):
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __iter__(self):  # type: ignore[no-untyped-def]
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        while True:
            x, lab = make_sample(rng)
            yield torch.from_numpy(x), lab


def collate(batch):  # type: ignore[no-untyped-def]
    xs = torch.stack([b[0] for b in batch])
    labs = [b[1] for b in batch]
    tgt = torch.tensor([ALPHABET.index(c) + 1 for s in labs for c in s], dtype=torch.long)
    lens = torch.tensor([len(s) for s in labs], dtype=torch.long)
    return xs, tgt, lens, labs


def greedy(logits: torch.Tensor) -> list[str]:
    best = logits.argmax(1)[:, 0, :]  # B x T
    out = []
    for row in best.tolist():
        s, prev = [], 0
        for k in row:
            if k != prev and k != 0:
                s.append(ALPHABET[k - 1])
            prev = k
        out.append("".join(s))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--out", default="src/behsard/recognition/models/stampnet.onnx")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads() - a.workers + 1))
    net = StampNet()
    if a.resume:
        net.load_state_dict(torch.load(a.resume))
    print("params", sum(p.numel() for p in net.parameters()))
    dl = DataLoader(Synth(1), batch_size=a.batch, num_workers=a.workers, collate_fn=collate, persistent_workers=True)
    vrng = np.random.default_rng(12345)
    val = [make_sample(vrng) for _ in range(1500)]
    vx = torch.stack([torch.from_numpy(v[0]) for v in val])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t_end = time.time() + a.minutes * 60
    total = a.minutes * 60
    step, t0, run = 0, time.time(), 0.0
    ckpt = Path(a.out).with_suffix(".pt")
    for xs, tgt, lens, _ in dl:
        frac = min(1.0, (time.time() - t0) / total)
        for g in opt.param_groups:  # warm-up then cosine
            g["lr"] = 2e-3 * min(1.0, step / 300) * 0.5 * (1 + np.cos(np.pi * frac))
        net.train()
        out = net(xs)[:, :, 0, :]  # B C T
        lp = out.log_softmax(1).permute(2, 0, 1)  # T B C
        loss = ctc(lp, tgt, torch.full((xs.shape[0],), lp.shape[0], dtype=torch.long), lens)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        lv = float(loss.detach())
        run = 0.98 * run + 0.02 * lv if step else lv
        step += 1
        if step % 200 == 0 or time.time() > t_end:
            net.eval()
            with torch.no_grad():
                pred = greedy(torch.cat([net(vx[i : i + 500]) for i in range(0, len(vx), 500)]))
            acc = np.mean([p == v[1] for p, v in zip(pred, val)])
            pos = [p == v[1] for p, v in zip(pred, val) if v[1]]
            neg = [p == "" for p, v in zip(pred, val) if not v[1]]
            print(f"step {step} {time.time() - t0:.0f}s loss {run:.3f} val exact {acc:.3f} "
                  f"text {np.mean(pos):.3f} negatives {np.mean(neg):.3f} lr {opt.param_groups[0]['lr']:.5f}", flush=True)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), ckpt)
        if time.time() > t_end:
            break
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 2, 32, 96), a.out, input_names=["x"], output_names=["y"],
                      opset_version=13, dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
