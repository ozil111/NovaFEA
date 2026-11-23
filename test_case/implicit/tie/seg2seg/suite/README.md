# S2S Tie 算例

S49 系列用于定位主从网格不匹配时的 Tie 权重差异。后续变体使用 `s49_2`、`s49_3` 等稳定编号，每个目录说明相对原模型的变化和验证状态。

| 简称 | 模型 | 变化与用途 | 当前进度 |
| --- | --- | --- | --- |
| S49 | [原模型](s49_tet4_m2to1_swap_tension/s49_tet4_m2to1_swap_tension.inp) | 原始主从交换拉伸模型 | 已辨识 Abaqus 权重，完成权重替换重放 |
| S49_1 | [模型及说明](s49_1/README.md) | 从体面内缩小 0.8 并平移 (0.037, 0.019)，保持完整覆盖 | Abaqus 权重辨识及原生动态观察完成；已注册 validation，NovaFea 拉伸对照待运行 |

这里维护消费者模型及验证状态。Abaqus 算法结论、辨识工具和原始证据统一在 [abaqus-research](../../../../../abaqus-research/investigations/surface-tie-weights/README.md) 维护。列入本表不代表已通过自动验证；自动验收范围以测试配置为准。
