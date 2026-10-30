# S41 失败原因

S41 的全部 **316 个应力超限**可由缺少**保留间隙时的法向转动耦合**解释。当前标量 mortar 权重已与 Abaqus 的同分量权重一致；继续修改 49 点积分不能补上跨分量项。

模型为 Q4 细从面 4×4、粗主面 2×2，间隙 g=0.05，ADJUST=NO、NO ROTATION、小变形。2026-10-30 重新运行正式 validation：位移通过，单元场失败；最大位移差 4.04e-7，最大应力差 13.9269。316 个应力失败分别为 S11/S22 各 64、S12 为 68、S13/S23 各 60，S33 无超限。

## 已确认的差异

NovaFea 在 `system/linearstatic_runner.cpp` 逐分量生成 `u_s,c = Σ W u_m,c`，`ContactPreprocessor.cpp` 的 ADJUST=NO 路径不添加 offset 导数项。相当于三个方向均独立使用同一张标量 W。

研究侧对 9 个主面节点施加 27 项三向基位移，并做 9 项三向坐标场检查。主侧全部实体节点均规定运动，避免内部自由运动污染辨识。测得完整的 75×27 约束映射：

- 三个对角块均与 49 点 W 一致，最大差 1.55e-15。
- 存在 `u_m3 → u_s1/u_s2` 项，最大绝对系数 0.1；其余非对角块约为数值零。
- 给主侧 `u3=0.001*x`，从侧出现 `u1=-0.00005`。原实现给出零；这不是调整参考坐标，也不是初始应力。

本例可用表面偏置运动解释：主面倾斜时，保留的间隙向量随法向转动，从面获得相应切向位移。数值候选为

\[
u_{s1}=W u_{m1}-g P_x u_{m3},\qquad
u_{s2}=W u_{m2}-g P_y u_{m3},\qquad
u_{s3}=W u_{m3},
\]

其中 P 是使用同一套从面 49 点、dual 基和节点面积归一化，对主面形函数**面内导数**积分得到的映射。独立几何重算全部向量系数与实测最大差 1.55e-15。输入中已有 NO ROTATION，因此不能把该选项解释成“关闭实体表面法向变化引起的偏置运动”。

这与 Puso §3.4 中“保留几何不一致需要修正约束”的问题相关，**不能直接等同于论文式 (27)–(29) 的主实体完整位移梯度 shift**。本例观测到的是主面法向变化引起的切向项，未观察到法向间隙伸缩或主实体法向梯度项。

## 保持刚度不变的闭环

导出原始无 Tie、无边界的 Abaqus 刚度，以相同几何、材料和原拉伸边界独立做 TᵀKT 求解；只切换约束：

| 约束 | 比较对象 | 最大位移差 | 最大应力差 | 应力超限 |
|---|---|---:|---:|---:|
| 49 点标量 W | NovaFea | 4.23e-18 | 1.07e-10 | 0 |
| 49 点标量 W | Abaqus 原 CSV | 4.04e-7 | 13.9269 | 316 |
| 实测完整向量映射 | Abaqus 双精度 | 2.74e-18 | 6.18e-11 | 0（原 CSV） |
| 独立法向偏置候选 | Abaqus 双精度 | 2.21e-18 | 7.09e-11 | 0（原 CSV） |

从 NovaFea 位移独立恢复中心点 C3D8R 应力，与其输出最大差 2.73e-11。上述闭环无需引入本例单元刚度、应力恢复或消元错误。位移比较通过是既定 2%/1e-8 容差下的结果，并不代表实际位移完全一致。

## 维护位置与限制

- [复算程序](replay.py)、[完整数值指标](replay.json)、[原输出](source_outputs/)、[正式失败报告](validation_report.txt)。
- 研究结论及公式在 `abaqus-research/model/preprocess/constraints/tie/README.md` 的 S41 节；冻结证据在 `abaqus-research/evidence/2026-10-30-s41-gap/`。
- 研究起点固定提交 `fdb06899c1fbe30560be72c354e89ebc8eea9020`；消费者起点 `74aed0e242ee4825bc3f8679564be7e365fdb8af`。本轮新增证据尚未提交，以两侧 manifest 的 SHA-256 标识实际文件。
- 只有当前平面、规则 Q4、完整覆盖、均匀法向间隙的数值辨识；未做原生调用追踪、恢复函数体或验证一般曲面/三角形/非均匀间隙。原生生成位置仍未知。

下一步实现应允许一个从自由度依赖主节点的不同位移分量，加入偏置法向导数贡献；不能仅替换标量 W，也不能擅自打开 ADJUST。此轮未修改求解器、模型、容差或基线，S41 正式验证保持红灯。

复现：设置 NovaFea `.venv` 为 VIRTUAL_ENV 并放入 PATH 后，在 NovaFea 根目录运行 `py docs/diagnostics/s41_20261030/replay.py ../abaqus-research/evidence/2026-10-30-s41-gap docs/diagnostics/s41_20261030/source_outputs`。

## 修复实现（2026-10-30）

消费者已实现上述候选（ADJUST=NO 保留间隙的法向转动耦合）：

- `system/contact/TieMortar.cpp`：equal_weight 采样的 `accumulate_sample` 在积分 W 的同时，按逐采样点局部间隙 g、主面形函数面内梯度 ∇∥N_B 与主→从法向 n̂ 累积 3×3 耦合系数 `offset_weights[c][d] = -g·(∇∥N_B)_c·n̂_d`（与 W 同一套采样点、dual 基和 D_A 归一化，与 analyze_gap.py 逐对 gap 结构逐行对应）；`TieWeightRow` 增加 `offset_masters/offset_weights`。零间隙时耦合恒为零，overlap 分支不计算耦合。
- `system/contact/ContactPreprocessor.cpp`：`build_tie_mortar` 透传耦合；`tie.adjust == true` 时不透传（Eq.26 alpha=1 重定位使保留间隙恒为 0，耦合恒为零）。
- `system/linearstatic_runner.cpp`：每分量展开约束行时，同分量 W 与耦合系数按主自由度合并生成标量 `TieRow`，消元内核不变。

验证（2026-10-30，release）：

1. 单测 91 个全绿，含三个新增：`Quad49GapCouplingMatchesIndependentlyMeasuredS41`（实测 75×27 向量映射对照，容差 1e-12；fixture 由 `gen_fixture.py` 从冻结证据生成）、`RetainedGapFollowsMasterNormalRotation`（u3=s·x 倾转场下 u1=−s·g 解析检查）、`ZeroGapInterfaceHasNoNormalRotationCoupling`。
2. `validate_solver.py --mode release -t seg2seg_tie_s41_gap_noadjust_tension`：**S41 转绿**（位移+应力对比全过）。
3. seg2seg tie 套件 42 例：39 绿，s42/s43/s61 维持原有红（非平行四边形面在 equal_weight 预处理即报错中止，失败点先于耦合代码，与本次改动无关）。
4. 全量回归 74 个集成用例无回归。

非均匀间隙、曲面等一般化仍无辨识证据；耦合逐采样点取 gap 是均匀间隙已验证候选的自然离散化。
