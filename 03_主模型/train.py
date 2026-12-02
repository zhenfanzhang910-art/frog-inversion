"""主模型训练：MLP / CNN / 多任务 CNN。

用法：
    python train.py --model cnn --snr-min 0 --epochs 30
    python train.py --model mtl --snr-min 30 --epochs 30

每个 run 写到 runs/<时间戳>/，含 config.json / metrics.csv / test_metrics.json / loss.png。
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

DATA = "../01_仿真器/data"
TAU_MU, TAU_SD = 90.0, 60.0     # τ 归一化
C_SCALE = 4.0                    # |C| 归一化
SNRS = [40, 30, 20, 10, 5]


# ---------------------------------------------------------------- 模型
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 64, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(),
        )
        self.reg = nn.Linear(256, 2)
        self.cls = nn.Linear(256, 3)

    def forward(self, x):
        h = self.body(x)
        return self.reg(h), self.cls(h)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU())
        self.reg = nn.Linear(64, 2)
        self.cls = nn.Linear(64, 3)

    def forward(self, x):
        h = self.head(self.pool(self.features(x)))
        return self.reg(h), self.cls(h)


def build(name):
    return {"mlp": MLP, "cnn": CNN, "mtl": CNN}[name]()


# ---------------------------------------------------------------- 数据
def load(split, snr_min=0, no_log=False):
    d = np.load(f"{DATA}/{split}.npz")
    X = d["X"].astype(np.float32)
    if no_log:
        # 反演 log 压缩：x = log1p(999·I)/log(1000)
        X = (np.exp(X * np.log(1000.0)) - 1.0) / 999.0
    tau, cabs, kind, snr = d["tau"], d["Cabs"], d["kind"], d["snr"]
    if snr_min > 0 and "snr" in d:
        m = snr >= snr_min
        X, tau, cabs, kind, snr = X[m], tau[m], cabs[m], kind[m], snr[m]
    return X, tau, cabs, kind, snr


def to_tensors(X, tau, cabs, kind):
    return (torch.from_numpy(X).unsqueeze(1),
            torch.from_numpy((tau - TAU_MU) / TAU_SD).float(),
            torch.from_numpy(cabs / C_SCALE).float(),
            torch.from_numpy(kind.astype(np.int64)))


# ---------------------------------------------------------------- 训练
def evaluate(model, X, tau, cabs, kind, bs=256):
    model.eval()
    preds_t, preds_c, preds_k = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).unsqueeze(1)
            r, c = model(xb)
            preds_t.append(r[:, 0].numpy())
            preds_c.append(r[:, 1].numpy())
            preds_k.append(c.argmax(1).numpy())
    pt = np.concatenate(preds_t) * TAU_SD + TAU_MU
    pc = np.abs(np.concatenate(preds_c)) * C_SCALE
    pk = np.concatenate(preds_k)
    return dict(
        tau_mae=float(np.abs(pt - tau).mean()),
        tau_r2=float(1 - ((pt - tau) ** 2).sum() / ((tau - tau.mean()) ** 2).sum()),
        cabs_mae=float(np.abs(pc - cabs).mean()),
        cabs_r2=float(1 - ((pc - cabs) ** 2).sum() / ((cabs - cabs.mean()) ** 2).sum()),
        acc=float((pk == kind).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["mlp", "cnn", "mtl"])
    ap.add_argument("--snr-min", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambda-cls", type=float, default=0.5)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tag = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    outdir = os.path.join("runs", f"{tag}_{args.model}")
    os.makedirs(outdir, exist_ok=True)

    Xtr, ttr, ctr, ktr, _ = load("train", args.snr_min, args.no_log)
    Xva, tva, cva, kva, _ = load("val", args.snr_min, args.no_log)
    Xte, tte, cte, kte, _ = load("test_clean", no_log=args.no_log)
    print(f"train {len(Xtr)}  val {len(Xva)}  test {len(Xte)}  (snr_min={args.snr_min})")

    xt, yt, ct, kt = to_tensors(Xtr, ttr, ctr, ktr)
    xv, yv, cv, kv = to_tensors(Xva, tva, cva, kva)

    model = build(args.model)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()

    cfg = dict(model=args.model, params=n_par, snr_min=args.snr_min, epochs=args.epochs,
               bs=args.bs, lr=args.lr, seed=args.seed, lambda_cls=args.lambda_cls,
               n_train=len(Xtr), n_val=len(Xva), no_log=args.no_log)
    with open(os.path.join(outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    hist = []
    best_val, best_state, patience = 1e9, None, 8
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        tot_reg = 0.0
        tot_cls = 0.0
        for i in range(0, len(xt), args.bs):
            idx = perm[i:i + args.bs]
            opt.zero_grad()
            r, c = model(xt[idx])
            l_reg = mse(r[:, 0], yt[idx]) + mse(r[:, 1], ct[idx])
            l_cls = ce(c, kt[idx])
            loss = l_reg + args.lambda_cls * l_cls
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            tot_reg += l_reg.item() * len(idx)
            tot_cls += l_cls.item() * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            rv, logits_v = model(xv)
            vloss = (mse(rv[:, 0], yv) + mse(rv[:, 1], cv)
                     + args.lambda_cls * ce(logits_v, kv)).item()
        hist.append(dict(epoch=ep, train_loss=tot / len(xt), val_loss=vloss,
                         reg_loss=tot_reg / len(xt), cls_loss=tot_cls / len(xt)))
        if vloss < best_val:
            best_val, best_state = vloss, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"  ep{ep:02d} train {tot/len(xt):.4f} val {vloss:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ep - np.argmin([h["val_loss"] for h in hist]) > patience:
            print("  early stop")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(outdir, "model.pt"))
    metrics = dict(train_seconds=round(time.time() - t0, 1), best_val=best_val)
    metrics.update({f"clean_{k}": v for k, v in evaluate(model, Xte, tte, cte, kte).items()})

    Xs, ts, cs, ks, ss = load("test_snr", no_log=args.no_log)
    for s in SNRS:
        m = ss == s
        r = evaluate(model, Xs[m], ts[m], cs[m], ks[m])
        metrics.update({f"snr{s}_{k}": v for k, v in r.items()})

    # 推理耗时
    model.eval()
    xb = torch.from_numpy(Xte[:256]).unsqueeze(1)
    with torch.no_grad():
        t1 = time.time(); model(xb); dt = time.time() - t1
    metrics["infer_ms_per_sample"] = round(dt / len(xb) * 1000, 3)

    with open(os.path.join(outdir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "metrics.csv"), "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,reg_loss,cls_loss\n")
        for h in hist:
            f.write(f"{h['epoch']},{h['train_loss']:.6f},{h['val_loss']:.6f},"
                    f"{h['reg_loss']:.6f},{h['cls_loss']:.6f}\n")

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], label="train")
    ax.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title(f"{args.model}  snr_min={args.snr_min}")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "loss.png"), dpi=140); plt.close(fig)

    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("clean") or k == "infer_ms_per_sample"},
                     ensure_ascii=False, indent=2))
    print("saved:", outdir)


if __name__ == "__main__":
    main()




