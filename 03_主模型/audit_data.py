"""第三、四步的独立排查：数据泄漏、类别平衡、输入统计。

不需要模型，纯数据层检查，几秒钟出结果。
"""
import json

import numpy as np

DATA = "../01_仿真器/data"


def load(name):
    d = np.load(f"{DATA}/{name}.npz")
    return d


def main():
    tr = load("train")
    va = load("val")
    te = load("test_clean")
    ts = load("test_snr")

    out = {}

    # ---------- 1) 数据泄漏：参数是否重复出现在不同 split
    def keys(d):
        # 参数四舍五入到 0.01，用来判定"几乎相同"
        return set(zip(np.round(d["tau"], 2), np.round(d["Cabs"], 2), d["kind"].astype(int)))

    ktr, kva, kte = keys(tr), keys(va), keys(te)
    out["leak_train_val"] = len(ktr & kva)
    out["leak_train_test"] = len(ktr & kte)
    out["leak_val_test"] = len(kva & kte)
    out["leak_train_test_snr"] = len(ktr & keys(ts))

    # 更严格：只看 τ、|C| 两维（类别可能不同）
    def keys2(d):
        return set(zip(np.round(d["tau"], 1), np.round(d["Cabs"], 1)))

    out["leak2_train_test"] = len(keys2(tr) & keys2(te))
    out["n_train_unique"] = len(keys2(tr))
    out["n_test_unique"] = len(keys2(te))

    # ---------- 2) 类别平衡
    for name, d in [("train", tr), ("val", va), ("test_clean", te), ("test_snr", ts)]:
        c = np.bincount(d["kind"].astype(int), minlength=3)
        out[f"class_{name}"] = c.tolist()
        out[f"class_{name}_frac"] = [round(float(x / c.sum()), 3) for x in c]

    # 测试集里按信噪比看类别
    m40 = ts["snr"] == 40
    out["class_test_snr40"] = np.bincount(ts["kind"][m40].astype(int), minlength=3).tolist()

    # ---------- 6) 输入归一化：像素统计
    m40_all = ts["snr"] == 40
    sets = [("train", tr["X"]), ("test_clean", te["X"]), ("test_snr40", ts["X"][m40_all])]
    for name, X in sets:
        X = X.astype(np.float32)
        peak = X.reshape(len(X), -1).max(axis=1)
        mean = X.mean(axis=(1, 2))
        out[f"img_{name}"] = dict(peak_min=float(peak.min()), peak_max=float(peak.max()),
                                  mean_min=float(mean.min()), mean_mean=float(mean.mean()),
                                  mean_max=float(mean.max()))
    # 注意：图像生成时已按每样本峰值归一到 1，所以 peak 应该恒为 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("audit_data.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
