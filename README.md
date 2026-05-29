# CHIMERA-Bench Course Project

本仓库是课程报告配套的 CHIMERA-Bench 精简项目页，用于展示 epitope-specific antibody design 场景下的先验初始化实验。仓库保留了 CHIMERA-Bench 的基础数据格式、评价框架，以及两个与报告实验直接相关的 baseline：

- `contact_anchor_prior`：基于 DeepSets / EGNN 的 CDR contact-anchor prior 初始化模型。
- `dyMEAN`：原始 dyMEAN 生成模型，以及使用 EGNN prior 初始化后的 dyMEAN 变体。

本项目不是完整 CHIMERA-Bench 论文仓库的复刻版，而是面向课程报告和 GitHub 展示的最小可运行版本。`example/` 中提供了 4 个精简 H3 样本、4 个测试 checkpoint，以及可直接复现的指标和 CA-only 结构输出。

## 项目内容

本仓库包含：

- CHIMERA-Bench 基础数据处理与评价框架。
- DeepSets contact-anchor prior checkpoint。
- EGNN contact-anchor prior checkpoint。
- dyMEAN linear/noise 初始化 checkpoint。
- dyMEAN EGNN-prior template 初始化 checkpoint。
- 一个可直接运行的 mini example，用于生成 H3 初始化结构、dyMEAN 生成结构和对应指标。

## 环境配置

推荐使用 Conda / Mamba 创建 `chimera-bench` 环境。仓库提供了 `environment.yml` 和 `setup_env.sh`，其中 `setup_env.sh` 会按顺序安装基础科学计算包、PyTorch、PyTorch Geometric、`torch_scatter` 以及 dyMEAN 需要的依赖。

### 方式一：使用 setup_env.sh

```bash
# 默认创建 chimera-bench 环境，CUDA 版本为 12.1
bash setup_env.sh

# 如果需要 CUDA 11.8
CUDA_VERSION=11.8 bash setup_env.sh

# 如果只使用 CPU
CUDA_VERSION=cpu bash setup_env.sh
```

激活环境：

```bash
conda activate chimera-bench
```

### 方式二：手动安装

```bash
conda env create -f environment.yml
conda activate chimera-bench

pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu121

pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

pip install fair-esm antiberty DockQ wandb hydra-core easydict lmdb loguru einops
```

本地测试中，`chimera-bench` 环境已验证可以运行 `example/run_example.py`。

## Example 使用方法

`example/` 提供 4 个 `epitope_group` 测试样本，用于演示 DeepSets prior、EGNN prior、dyMEAN linear-init 和 dyMEAN EGNN-prior-init 的 H3 结构生成结果。

从仓库根目录运行：

```bash
conda activate chimera-bench
python example/run_example.py
```

脚本会自动读取 `checkpoints/` 中的 4 个 checkpoint：

```text
checkpoints/
  contact_anchor_prior_deepsets_geom_all_best.pt
  contact_anchor_prior_egnn_geom_all_best.pt
  dymean_linear_init_epitope_group_best.pt
  dymean_egnn_prior_init_epitope_group_best.pt
```

运行后输出：

```text
example/outputs/prior_h3_metrics.csv      # DeepSets / EGNN prior 初始化指标
example/outputs/dymean_h3_metrics.csv     # dyMEAN 两种初始化方式下的 H3 指标
example/outputs/structures/               # CA-only PDB 可视化结构
```

`structures/` 中会生成 16 个 CA-only PDB 文件，分别对应 4 个样本 x 4 种方法。这些 PDB 只用于快速观察 CDR-H3 轨迹相对 native framework 和 antigen 的位置，不是全原子 relaxed 结构。

## 结果可视化

推荐使用 Mol* Viewer 在线查看输出的 PDB 文件：

<https://molstar.org/viewer/>

使用方式：

1. 打开 Mol* Viewer。
2. 上传 `example/outputs/structures/` 下的 `.pdb` 文件。
3. 对比不同方法生成的 H3 CA trace 与 antigen / antibody framework 的相对位置。

建议重点查看以下目录：

```text
example/outputs/structures/prior_initialization/deepsets_closed_raw/
example/outputs/structures/prior_initialization/egnn_closed_raw/
example/outputs/structures/dymean_generation/linear_init/
example/outputs/structures/dymean_generation/egnn_prior_init/
```

## 项目结构

```text
chimera-bench-basic/
  README.md                         # 项目页说明
  environment.yml                   # Conda 基础环境
  setup_env.sh                      # 推荐环境安装脚本
  requirements.txt                  # pip 依赖参考

  checkpoints/                      # example 使用的模型 checkpoint
    contact_anchor_prior_deepsets_geom_all_best.pt
    contact_anchor_prior_egnn_geom_all_best.pt
    dymean_linear_init_epitope_group_best.pt
    dymean_egnn_prior_init_epitope_group_best.pt

  example/                          # 最小可运行示例
    README.md
    run_example.py                  # 加载 ckpt，运行推理并导出结果
    data/
      complex_features/             # 4 个精简 CHIMERA feature 文件
      splits/epitope_group.json     # mini test split
    metadata/samples.json           # 样本说明
    outputs/                        # 运行 example 后生成的指标和结构

  baselines/
    chimera_utils.py                # baseline 共享数据/评价工具
    shared_config.yaml              # baseline 路径配置
    contact_anchor_prior/           # DeepSets / EGNN prior 初始化模型
    dymean/                         # dyMEAN baseline 与 CHIMERA 适配代码

  evaluation/
    metrics.py                      # CHIMERA 指标实现
    evaluate.py                     # 统一评价入口

  data/                             # CHIMERA 数据构建与 feature 处理模块
  converters/                       # 不同 baseline 数据格式转换工具
  scripts/                          # 辅助脚本
  tools/                            # 记录与运行辅助工具
```

## 数据格式简述

`example/data/complex_features/*.pt` 采用 CHIMERA-Bench 的 compact feature 格式，主要字段包括：

| 字段 | 说明 |
|---|---|
| `complex_id` | 复合物 ID，格式为 `{pdb}_{Hchain}_{Lchain}_{Agchain}` |
| `heavy_sequence`, `light_sequence`, `antigen_sequence` | 抗体重链、轻链和抗原序列 |
| `heavy_atom14_coords`, `light_atom14_coords`, `antigen_atom14_coords` | 14-atom 坐标 |
| `heavy_ca_coords`, `light_ca_coords`, `antigen_ca_coords` | CA 坐标 |
| `cdr_masks` | IMGT / Chothia 编号下的 CDR mask |
| `epitope_residues`, `paratope_residues` | 表位和互补位残基标注 |
| `contact_pairs` | 抗体-抗原接触对 |

## Baseline 简述

### contact_anchor_prior

`baselines/contact_anchor_prior/` 实现了报告中的 CDR anchor prior 初始化模型。它支持：

- DeepSets 架构。
- EGNN 架构。
- all-CDR 训练与 H3 指标导出。
- geometry-regularized `closed_raw` 初始化轨迹。

### dyMEAN

`baselines/dymean/` 保留了 dyMEAN 的 CHIMERA-Bench 适配版本。`example/run_example.py` 中对比了：

- `linear_init`：原始 dyMEAN linear/noise 初始化。
- `egnn_prior_init`：使用 EGNN prior 作为 template/interface 初始化的 dyMEAN。

## 说明

本仓库面向课程报告展示，因此只保留与实验结论直接相关的模型和示例。

