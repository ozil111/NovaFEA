# S2S Tie 二阶单元算例（suite2nd）

由 [gen_seg2seg_tie_2nd_suite.py](../../../tools/gen_seg2seg_tie_2nd_suite.py) 确定性生成，升阶自一阶 [suite](../suite/)；用例表对齐 Obsidian `novafea2026112302_开发线弹性小变形二阶单元面面绑定接触.md` 测试方案评审第 1、2 批。重新生成用 `python test_case/tools/gen_seg2seg_tie_2nd_suite.py`（`--check` 校验一致性）。

| 用例 | 一阶来源 | 单元 | 网格 | 状态 |
| --- | --- | --- | --- | --- |
| s01_match_tension_2nd | S01 | C3D20 | 匹配 4×4×2 两侧 | 绿灯 |
| s02_match_merged_tension_2nd | S02 | C3D20 | 合并节点对照，无 *TIE | 绿灯（对照） |
| s05_m2to1_tension_2nd | S05 | C3D20 | 2:1 细从粗主 | 绿灯 |
| s06_m2to1_swap_tension_2nd | S06 | C3D20 | 2:1 粗从细主 | 绿灯 |
| s46_tet_match_tension_2nd | S46 | C3D10 | 匹配 4×4×2（剖分 A） | 绿灯 |
| s47_tet_match_merged_tension_2nd | S47 | C3D10 | 合并节点对照，无 *TIE | 绿灯（对照） |
| s48_tet_m2to1_tension_2nd | S48 | C3D10 | 2:1 细从粗主 | 绿灯 |
| s49_tet_m2to1_swap_tension_2nd | S49 | C3D10 | 2:1 粗从细主 | 绿灯 |

全部用例：线弹性小变形（NLGEOM=NO）、平面界面、零初始间隙、ADJUST=NO、TYPE=SURFACE TO SURFACE、顶面 u3=1e-3 拉伸（NFIX/NLOAD 含边中点）。注册于根 `test_case/validation_cases.json`（tags `tie suite tie_2nd`）与根 `test_case/test_cases.json`（同名回归条目，比较 `baselines/novafea/` 冻结的 NovaFEA 输出，rtol=1e-5、atol=1e-8）。

## 验证状态（2026-11-24，8/8 通过）

运行 `python test_case/validate_solver.py --mode release --tag tie_2nd`：Abaqus 二阶参考全部重新生成，8 个用例全部通过。S48 位移最大绝对差 `4.76e-11`、单元场 `4.88e-4`；S49 分别为 `4.75e-11`、`4.88e-4`；无超差分量。

二阶从面采样按原生观测规则实现：T6 为每片 45 点（`abaqus-research/evidence/2026-11-24-s48-t6-native`），Q8 为 9×9 点（`evidence/2026-11-24-s06-q8-tie`），离散 dual 与节点归一化由同一规则构造。实测映射对照：T6 `81×25` 到 `1e-12`（`tests/contact/s48_t6_fixture.h`，单测 `TieQuadWeights.T6_45MatchesIndependentlyMeasuredS48`），Q8 `21×65` 到 `1e-12`。

仍待验证：不同面积从面之间的归一化规则、T6 原生 dual 矩阵读取，以及采样点与权重的生成公式。按 `docs/testing.md`，本套件已补 `test_cases.json` 回归条目，并用 `python test_case/validate_solver.py --mode release --tag tie_2nd --promote-baseline` 晋升冻结基线（验证记录 [20261124T062622358531Z](../../../../../docs/validation/20261124T062622358531Z.md)）。
