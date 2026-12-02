# 单帧 SHG-FROG 迹反演（深度学习课程设计）

用小型卷积神经网络从**单帧 SHG-FROG 迹**直接回归超短脉冲的脉宽 τ、啁啾幅值 |C| 与脉冲类型，
并给出失效边界。全部数据由自建正向仿真器生成，CPU 即可完成训练。

## 主要结果（40 dB 信噪比）

| 模型 | τ MAE (fs) | \|C\| MAE | 分类准确率 | 参数量 | 训练时间 |
|---|---|---|---|---|---|
| 线性回归（8 个矩特征） | 14.05 | 0.48 | 50.3% | 9 | 秒级 |
| MLP（全连接） | 8.88 | 0.54 | 不适用 | 2.23 M | 79 s |
| **CNN（本文）** | **4.15** | **0.36** | **92.6%** | 60.5 k | 16 min |

单样本推理 0.86 ms。失效边界：SNR 不低于 10 dB、脉宽 30–150 fs、双脉冲间隔不超过 2 倍脉宽。

## 目录结构

```
frog-inversion/
├── 00_环境/           环境自检脚本
├── 01_仿真器/         正向仿真器、数据生成、数据体检
│   └── data_sample/   少量示例数据（可直接跑通流程）
├── 02_基线/           8 个矩特征 + 岭回归/逻辑回归
├── 03_主模型/         MLP / CNN 训练、重评、出图
│   └── runs/          两个已训好的 CNN 权重（主模型 + log 对照）
├── 04_消融失效/       失效扫描、鲁棒性、Grad-CAM 物理自检
└── results/           结果表与图（与报告一一对应）
```

> 目录名沿用项目原始中文命名，因为代码里有相对路径依赖（如 `../01_仿真器/data`）。

## 环境

- Python 3.11，无 GPU 亦可（实验在 i7-1260P / 12 线程上完成）
- 依赖见 `requirements.txt`：`pip install -r requirements.txt`

Windows 下若 `import torch` 报 `WinError 1114`（c10.dll），是 MSVC 运行库过旧；
若报 `OMP: Error #15`，是 Intel OpenMP 冲突，本仓库脚本已设 `KMP_DUPLICATE_LIB_OK=TRUE`。

## 快速开始

### 1. 冒烟测试（约 2 分钟，不生成大数据集）

```bash
cd 01_仿真器
python simulate.py                 # 五条自检，输出 validate.png / validate.json
```

用示例数据跑通训练（只验证流程，数值不代表论文结果）：

```bash
cd 03_主模型
mkdir -p ../01_仿真器/data
cp ../01_仿真器/data_sample/*.npz ../01_仿真器/data/
python train.py --model cnn --epochs 2
```

### 2. 完整复现（约 40 分钟）

```bash
# ① 生成数据集（约 10 分钟，产出 168 MB 的 npz）
cd 01_仿真器
python make_dataset.py
python regen_test_snr.py          # 用 seed=2026 重生成 test_snr（见下方说明）

# ② 训练主模型（约 16 分钟 / CPU）
cd ../03_主模型
python train.py --model cnn --epochs 25 --lambda-cls 0.5 --no-log --seed 42

# ③ 训练 MLP 对照（约 80 秒）
python train.py --model mlp --lambda-cls 0 --seed 42

# ④ 线性基线（约 5 秒）
cd ../02_基线
python baseline_lr.py

# ⑤ 统一重评 + 出表
cd ../03_主模型
python reeval.py
python final_tables.py
```

`train.py` 每次运行写入 `runs/<时间戳>_<模型>/`，含 `config.json`、`metrics.csv`、
`test_metrics.json`、`loss.png`、`model.pt`。

### 3. 不重新训练，直接用仓库里的权重复评

```bash
cd 03_主模型
python reeval.py          # 扫描 runs/ 下所有含 model.pt 的目录
```

`reeval.csv` 中 `2026-11-01_192052_cnn` 一行即为报告表 2 的 CNN 行：
`tau40 = 4.149436`、`acc40 = 0.9260`。

### 4. 失效分析与鲁棒性

```bash
cd 04_消融失效
python eval_cases.py --model ../03_主模型/runs/2026-11-01_192052_cnn
python robustness.py --run ../03_主模型/runs/2026-11-01_192052_cnn
python plot_robustness.py
```

### 5. 可视化（报告图 3–图 7 的来源）

```bash
cd 03_主模型
python make_figs_final.py          # 重绘报告全部 7 张图 → ../results/figures/
```

## 复现要点（重要）

1. **test_snr 必须用 `regen_test_snr.py` 生成**（`seed=2026`）。
   `make_dataset.py` 里的 `make_test_snr` 是早期版本，`regen_test_snr.py` 的拒绝采样
   保证谱宽不超过 20 THz，否则约 28% 的测试样本是分布外的，指标会偏乐观。
2. **主模型必须带 `--no-log`**：数据集里存的是 log 压缩图，`--no-log` 会先反演回线性强度。
   不加该开关得到的是论文中的“log 对照”（40 dB 下 3.93 fs，但干净输入退化到 14.67 fs）。
3. **随机种子**：数据 `seed=42`（train/val/test_clean）、`seed=2026`（test_snr）；
   训练 `--seed 42`，同种子重跑结果逐位一致。
4. **`|C|` 而非 `C`**：SHG-FROG 迹对延迟恒对称，C 与 −C 给出完全相同的迹（实测相对差 6.7e-16），
   因此啁啾符号不可辨识，回归目标只能是幅值。

## 各脚本作用

| 脚本 | 作用 |
|---|---|
| `01_仿真器/simulate.py` | 正向模型（脉冲、迹、噪声、成像）与五条自检 |
| `01_仿真器/make_dataset.py` | 生成 train/val/test_clean/test_snr |
| `01_仿真器/regen_test_snr.py` | 只重生成 test_snr（带谱宽上限） |
| `01_仿真器/check_edges.py` `audit.py` `dispersion_check.py` `preview.py` | 数据体检四件套 |
| `02_基线/features.py` | 从迹提取 8 个矩特征 |
| `02_基线/baseline_lr.py` | 岭回归 + 逻辑回归基线 |
| `03_主模型/train.py` | 训练 MLP / CNN（多任务） |
| `03_主模型/reeval.py` | 对已有 run 统一重评 |
| `03_主模型/final_tables.py` | 生成表 2/表 3 与主结果图 |
| `03_主模型/postcheck.py` `audit_data.py` | 混淆矩阵、数据审计 |
| `03_主模型/make_figs_final.py` | 重绘报告 7 张图 |
| `04_消融失效/eval_cases.py` | 双脉冲间隔 / 超范围 / 低信噪比三组失效 |
| `04_消融失效/robustness.py` | 六类扰动鲁棒性 + TorchScript 导出 |
| `04_消融失效/physics_check.py` | 用预测参数重建迹、验证 ±C 的不可辨识性 |

## 数据说明

仓库**不包含**完整数据集（`data/*.npz` 共 168 MB，且完全可由脚本重新生成）。
`01_仿真器/data_sample/` 只放了几十条样本用于冒烟测试。
