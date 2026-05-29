# CHIMERA-Bench Mini Example

这个示例使用 4 个 `epitope_group` 测试集中的 H3 复合物，演示如何直接加载仓库内置 checkpoint 进行推理：

1. DeepSets contact-anchor prior 初始化。
2. EGNN contact-anchor prior 初始化。
3. 原始 dyMEAN 的 linear/noise 初始化生成。
4. 使用 EGNN-prior template 初始化的 dyMEAN 生成。

`run_example.py` 会从仓库根目录的 `checkpoints/` 中读取 4 个 checkpoint，重新生成预测、指标和 CA-only 可视化 PDB 文件，并写入 `example/outputs/`。

## 所需 Checkpoint

```text
checkpoints/
  contact_anchor_prior_deepsets_geom_all_best.pt
  contact_anchor_prior_egnn_geom_all_best.pt
  dymean_linear_init_epitope_group_best.pt
  dymean_egnn_prior_init_epitope_group_best.pt
```

## 目录结构

```text
example/
  data/complex_features/                 # 4 个精简 CHIMERA feature 文件
  data/splits/epitope_group.json          # 本地 mini split
  metadata/samples.json                   # 样本标签与说明
  run_example.py                          # 加载 ckpt、运行推理、导出指标和 PDB
```

## 运行方式

建议使用已验证可运行的 `chimera-bench` 环境。从仓库根目录执行：

```bash
conda activate chimera-bench
python example/run_example.py
```

脚本会输出：

```text
example/outputs/prior_h3_metrics.csv
example/outputs/dymean_h3_metrics.csv
example/outputs/structures/
```

其中 PDB 文件是 CA-only 可视化文件，用于快速查看生成的 H3 轨迹相对 native framework 和 antigen 的位置；它们不是全原子 relaxed antibody structure。

## 样本说明

| complex_id | tag | 用途 |
|---|---|---|
| `7zr9_D_E_C` | long_h3_case | 长 H3 样本，用于比较 EGNN-prior template 初始化对 dyMEAN 生成的影响 |
| `7n3c_H_L_C` | long_h3_case | 长 H3 样本，用于比较不同 dyMEAN 变体的 interface 指标 |
| `8tp9_H_L_A` | prior_sensitive_case | EGNN-prior 初始化会给出明显不同的 H3 生成结果 |
| `4xmp_H_L_G` | prior_sensitive_case | 用于检查 prior 初始化是否改变 interface 相关指标 |
