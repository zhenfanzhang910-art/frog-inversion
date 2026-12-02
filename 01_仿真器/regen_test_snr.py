"""只重生成 test_snr（训练集/验证集不动，否则已训好的模型全作废）。

原因：旧版 make_test_snr 直接抽 τ、C，绕过了谱宽上限，导致 27.9% 的样本是分布外的。
"""
import json
import time

import numpy as np

import simulate as sim
import make_dataset as md


def main():
    rng = np.random.default_rng(2026)
    print("regenerating test_snr with spectral cap ...", flush=True)
    t0 = time.time()
    d = md.make_test_snr(2000, rng)
    np.savez_compressed("data/test_snr.npz", **d)
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    st = md.stats(d)
    with open("dataset_stats.json", encoding="utf-8") as f:
        allstats = json.load(f)
    allstats["test_snr"] = st
    allstats["test_snr"]["seconds"] = round(time.time() - t0, 1)
    with open("dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(allstats, f, ensure_ascii=False, indent=2)
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
