"""线性回归基线：8 个矩特征 -> τ、|C|、脉冲类型。

两个训练配置，对应两个问题：
  mixed —— 用全部噪声档训练（部署场景），评估干净数据 + 各噪声档；
  hi30  —— 只用 SNR>=30 训练（上限参考），看"特征本身"能到多好。

目的不是赢，是拿到一个确定的参照数字，并顺便验证数据与标签是否一致。
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

import features

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

DATA = "../01_仿真器/data"
SNRS = [40, 30, 20, 10, 5]


def load(split):
    d = np.load(f"{DATA}/{split}.npz")
    return d["X"], d["tau"], d["Cabs"], d["kind"], d["snr"]


def fit_eval(Ftr, ytr, Fte, yte, alphas=(0.1, 1.0, 10.0, 100.0), task="reg"):
    best = None
    for a in alphas:
        sc = StandardScaler().fit(Ftr)
        m = Ridge(alpha=a).fit(sc.transform(Ftr), ytr)
        pred_tr = m.predict(sc.transform(Ftr))
        mae_tr = mean_absolute_error(ytr, pred_tr)
        if best is None or mae_tr < best[0]:
            best = (mae_tr, sc, m)
    _, sc, m = best
    pred = m.predict(sc.transform(Fte))
    return sc, m, pred


def main():
    t0 = time.time()
    Xtr, ttr, ctr, ktr, snr_tr = load("train")
    Xte, tte, cte, kte, _ = load("test_clean")
    Xs, ts, cs, ks, ss = load("test_snr")

    Ftr, Fte, Fs = features.extract(Xtr), features.extract(Xte), features.extract(Xs)
    print(f"features done ({time.time()-t0:.1f}s)")

    rows = []
    variants = {
        "mixed": np.ones(len(ttr), bool),
        "hi30": snr_tr >= 30,
    }

    for vname, mask in variants.items():
        models = {}
        for name, y in [("tau", ttr), ("Cabs", ctr)]:
            sc, m, pred = fit_eval(Ftr[mask], y[mask], Fte, tte if name == "tau" else cte)
            models[name] = (sc, m)
            yte_ = tte if name == "tau" else cte
            rows.append(dict(variant=vname, target=name, split="clean", snr=-1,
                             mae=mean_absolute_error(yte_, pred),
                             rmse=float(np.sqrt(np.mean((pred - yte_) ** 2))),
                             r2=r2_score(yte_, pred)))
        # 分类
        scl = StandardScaler().fit(Ftr[mask])
        clf = LogisticRegression(max_iter=2000).fit(scl.transform(Ftr[mask]), ktr[mask])
        acc = accuracy_score(kte, clf.predict(scl.transform(Fte)))
        rows.append(dict(variant=vname, target="class", split="clean", snr=-1,
                         mae=np.nan, rmse=np.nan, r2=np.nan, acc=acc))

        # 噪声曲线（只有 mixed 有意义）
        if vname == "mixed":
            for s in SNRS:
                mm = ss == s
                pt = models["tau"][1].predict(models["tau"][0].transform(Fs[mm]))
                pc = models["Cabs"][1].predict(models["Cabs"][0].transform(Fs[mm]))
                rows.append(dict(variant=vname, target="tau", split="snr", snr=s,
                                 mae=mean_absolute_error(ts[mm], pt), rmse=np.nan, r2=np.nan))
                rows.append(dict(variant=vname, target="Cabs", split="snr", snr=s,
                                 mae=mean_absolute_error(cs[mm], pc), rmse=np.nan, r2=np.nan))

    df = pd.DataFrame(rows)
    df.to_csv("metrics_test.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))

    # 散点图（mixed 变体）
    sc_t, m_t = None, None
    for r in rows:
        pass
    # 重新取 mixed 的模型用于画图
    sc_t, m_t, pred_t = fit_eval(Ftr, ttr, Fte, tte)
    sc_c, m_c, pred_c = fit_eval(Ftr, ctr, Fte, cte)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(tte, pred_t, s=4, alpha=0.35)
    axes[0].plot([30, 150], [30, 150], "r--", lw=1)
    axes[0].set_xlabel("真实 τ (fs)"); axes[0].set_ylabel("预测 τ (fs)")
    axes[0].set_title(f"τ：MAE = {mean_absolute_error(tte, pred_t):.1f} fs（混合噪声训练）")
    axes[1].scatter(cte, pred_c, s=4, alpha=0.35)
    axes[1].plot([0, 4], [0, 4], "r--", lw=1)
    axes[1].set_xlabel("真实 |C|"); axes[1].set_ylabel("预测 |C|")
    axes[1].set_title(f"|C|：MAE = {mean_absolute_error(cte, pred_c):.2f}（混合噪声训练）")
    plt.tight_layout()
    plt.savefig("pred_vs_true.png", dpi=150)
    plt.close(fig)

    summary = {
        "mixed": {
            "tau_mae": float(mean_absolute_error(tte, pred_t)),
            "tau_r2": float(r2_score(tte, pred_t)),
            "cabs_mae": float(mean_absolute_error(cte, pred_c)),
            "cabs_r2": float(r2_score(cte, pred_c)),
            "class_acc": float(acc),
        },
        "seconds": round(time.time() - t0, 1),
    }
    with open("baseline.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
