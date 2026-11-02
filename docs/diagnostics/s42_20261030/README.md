# S42 诊断：几何支持、绑定权重及单元刚度

**只替换 Abaqus 权重不能解释全部误差。** 在 NovaFea 实际刚度不变时，用实测 Abaqus W 替换 overlap W，位移超限由 24 降至 0、应力由 113 降至 3。剩余三个 S12 超限由本例两套单元刚度的差异解释；再换成 Abaqus 刚度后，U/S 与双精度参考分别吻合到 `1.64e-18 / 2.73e-11`。以下区分正式 equal_weight 的直接拒绝和恢复 overlap 求解后的数值差异。

2026-10-30，在消费者提交 `4a0f31330158664838fb7f0dbd378ef395264694` 复跑正式 S42：Abaqus 求解、提取及 INP 导入成功；NovaFea 在绑定预处理阶段返回 1，尚未求解或比较 CSV。

直接错误为 `equal_weight requires parallelogram quadrilateral facets`。这与早期 overlap 求解完成后的结果超差是两个不同失败阶段。

## 直接原因及代码路径

- `system/parser_abaqus/AbaqusParser.cpp:937` 将导入的 Tie 设置为 `equal_weight`；本次实际生成的 JSONC 也明确为该值。
- `system/contact/TieMortar.cpp:56` 用 `|x0+x2-x1-x3| <= 1e-9*(|x2-x0|+|x3-x1|)` 判定平行四边形。
- 同文件第 294–297 行拒绝参与重叠的非平行四边形主/从面；第 332–334 行还有从面检查。
- `system/contact/ContactPreprocessor.cpp:877` 将错误向上传递，整个分析终止。当前不会自动回退 overlap。

S42 的面内扰动有意产生一般四边形，主面 36/36、从面 16/16 均不满足此条件。例：主面单元 37 的偏差为 `0.00172213`，允许值仅 `5.64e-10`；从面单元 73 为 `0.00751730`，允许值 `7.10e-10`。这是确定的几何差异，不是舍入误差。

两侧所有界面节点仍在 `z=1`，法向间隙为零。本次拒绝的原因是非平行四边形，不是曲面、面不平行或 S41 的保留间隙耦合。

## 只切换积分的对照

仅在诊断副本 [overlap.jsonc](overlap.jsonc) 中将 `integration` 从 `equal_weight` 改为 `overlap`，其他字段不变。求解成功，生成全部 222 个节点的位移，应用 75 行约束，未见未绑定节点警告。

按现有 CSV 数值判据 `|a-b| <= max(atol, rtol*max(|a|,|b|))`，与本次正式流程生成的 Abaqus CSV 逐键比较：

| 量 | 最大绝对差 | 超限分量数 |
|---|---:|---:|
| 位移 U1/U2/U3 | 1.48952e-6 | 24 |
| 单元场 | 17.5361（S33） | 113（均为应力） |

位移使用 rtol=0.02、atol=1e-8；单元场使用 rtol=0.02、atol=0.01。最大差不一定发生在超限分量：例如单元 57 的 S33 虽有 17.5361 差异，但相对于约 10352 的参考值仍通过。节点 60 的 U1 为 `6.97592e-7`，Abaqus 为 `7.16432e-7`，差 `1.88401e-8` 超过 `1.43286e-8` 的阈值。位移 RMS 为 `1.74352e-7`。

这说明恢复 overlap 回退只能恢复求解，不能让 S42 对标通过。以上不是一次重新注册的正式 overlap validation，而是同一模型的独立诊断对照。

## Abaqus 权重辨识与固定刚度重放

研究侧对 49 个主面节点各做三向基位移，共 147 步；再做 9 个三向坐标场检查。主侧 147 个实体节点的全部 DOF 均规定运动，从侧节点不直接约束。按实体连接关系区分两块体，避免零间隙时误固定同坐标的从节点。得到完整 `25×3×49×3` 映射：

- 三个对角块相同、非对角块为数值零；与 `W⊗I` 最大差 `4.33e-15`，本例不需要额外跨分量项。
- Abaqus 的 25×49 W 行和误差 `4.44e-16`，9 项仿射检查最大差 `9.84e-16`。
- 与 NovaFea 基位移辨识的 overlap W 最大系数差 `0.01041893`；在 `1e-10` 支撑阈值下有 54 个位置的非零状态不同。
- overlap W 在 NovaFea 原解上的约束残差 `1.08e-19`；Abaqus W 在双精度原解上的残差 `2.17e-19`。互换后残差约 `3.86e-7 / 3.98e-7`。

NovaFea 刚度通过独立 C++ 导出器链接**当前 Release 静态库**，调用与 AssemblySystem 相同的 C3D8R 刚度函数逐单元装配，未修改生产求解器。Abaqus 刚度通过原几何去 Tie、去边界的 `*MATRIX GENERATE` 导出。独立使用 `TᵀKT` 消元，始终保留原边界与载荷，仅切换 K 和 W：

| 刚度 K | 约束 W | 对双精度 Abaqus 最大 U 差 | 最大 S 差 | 对原 CSV 位移/应力超限 |
|---|---|---:|---:|---:|
| NovaFea | overlap | 1.48953e-6 | 17.5364 | 24 / 113 |
| NovaFea | Abaqus 实测 | 9.87549e-9 | 0.546132 | 0 / 3 |
| Abaqus | overlap | 1.49302e-6 | 17.4536 | 25 / 106 |
| Abaqus | Abaqus 实测 | 1.63986e-18 | 2.72848e-11 | 0 / 0 |

导出的 NovaFea K + overlap W 首先复现 NovaFea 可执行程序的结果，最大 U/S 差 `1.87e-18 / 3.46e-11`。这验证了导出和独立消元路径，不能把 Abaqus K + overlap W 当作 NovaFea 全部误差的精确重放。

只换 W 后剩余的三个分量如下；最大应力差 0.546132 发生在其他分量，不能将其当作下面三行的差值：

| 单元 | 分量 | NovaFea K + Abaqus W | Abaqus CSV | 差值 | 允许值 |
|---|---|---:|---:|---:|---:|
| 16 | S12 | -2.17363831 | -2.22536683 | 0.05172852 | 0.04450734 |
| 83 | S12 | -2.44081833 | -2.51297569 | 0.07215736 | 0.05025951 |
| 87 | S12 | -0.91623851 | -0.95243841 | 0.03619991 | 0.01904877 |

两套整体 K 的最大条目差 `6886.49`，相对 Frobenius 范数差 `2.07544e-4`。换 K 后全部残差消失，支持本例剩余误差来自刚度；尚未进一步拆分体积刚度、沙漏刚度及其几何处理的具体差异。

应力采用**体积平均位移梯度**独立恢复，与 NovaFea 和双精度 Abaqus 原解输出分别相差 `1.82e-11 / 1.09e-11`，无需引入应力输出错误来解释本例差异。畸变网格上直接用中心梯度会人为引入约 39.34 的应力误差，因此这里不能直接复用规则长方体的中心梯度假设。

## 实现含义与尚未确认项

当前等权分支在两个地方依赖平行四边形：主面采样点逆映射只处理仿射 Q4（`projected_master_shape` 第 80 行），从面 49 点固定使用面积/49 权重（第 400 行）。一般平面 Q4 的双线性映射具有变化的 Jacobian，不能只删除拒绝条件。需要验证一般 Q4 的逆映射、积分测度、dual 基及节点归一化如何配套。

本轮已将数值差异拆分为权重差异与较小的单元刚度差异。一般 Q4 的通用 Abaqus 权重生成公式仍未恢复，不能把测得的矩阵硬编码为修复。未执行原生追踪或函数恢复。本轮也未修复正式 equal_weight 的几何支持限制，S42 正式验证仍红。

Abaqus 实验维护于 `abaqus-research/evidence/2026-10-30-s42-tie/`，当前模型 `model/preprocess/constraints/tie/README.md` 的 S42 节。研究基准固定提交 `c84ae96a5cfc0e548b4efa341131a33a3298c1d3`；新增证据尚未提交，以两侧 manifest 的 SHA-256 标识。

## 复现与证据

- [正式失败报告](validation_report.txt)、[数值结果及几何统计](analysis.json)、[对照求解日志](overlap.log)。
- [完整重放结果](replay.json)、[剩余三项](remaining_stress_failures.json)、`measured_weights.npz`、`overlap_weights.npz`、`novafea_stiffness.bin`、`replayed_displacements.npz` 保存全部矩阵及解；`manifest.json` 保存指纹。
- 本目录保留对照输入、NovaFea CSV 及本次 Abaqus CSV；原正式 INP、求解器、容差及基线均未修改。
- [分析脚本](analyze.py) 从当前正式 S42 工作目录读取导出 JSONC，复制输入只修改积分方法。使用 NovaFea `.venv`，在仓库根目录先执行 `py test_case/validate_solver.py --mode release -t seg2seg_tie_s42_perturb_tension`，再执行 `py docs/diagnostics/s42_20261030/analyze.py`。正式验证预期失败，后续脚本生成诊断对照。
- 权重/刚度重放：用研究证据目录作为 `EXPERIMENT`，依次运行 `py docs/diagnostics/s42_20261030/probe_overlap.py EXPERIMENT`、`docs/diagnostics/s42_20261030/build_exporter.ps1`、`py docs/diagnostics/s42_20261030/replay.py EXPERIMENT`。构建脚本默认 mesh 路径为本机研究工作目录，可将导出器单独传入证据目录的 mesh.json；二进制只生成于忽略的 `.work`。
