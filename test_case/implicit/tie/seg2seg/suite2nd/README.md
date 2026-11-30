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
| s50_back_face_tension_2nd | 新增（背面） | C3D20 | 匹配 4×4×2，界面在主侧 S5 / 从侧 S3 | 绿灯 |

前 9 个用例：线弹性小变形（NLGEOM=NO）、平面界面、零初始间隙、ADJUST=NO、TYPE=SURFACE TO SURFACE、顶面 u3=1e-3 拉伸（NFIX/NLOAD 含边中点）。注册于根 `test_case/validation_cases.json`（tags `tie suite tie_2nd`）与根 `test_case/test_cases.json`（同名回归条目，比较 `baselines/novafea/` 冻结的 NovaFEA 输出，rtol=1e-5、atol=1e-8）。

s50 是「局部面编号」回归：网格、材料与载荷与 s01 完全相同，只把每个 C3D20 的局部节点序绕 ξ 轴旋转 90°（det=+1，几何与手性不变），于是界面落在主侧局部 S5（Abaqus 后面 3-4-8-7）与从侧局部 S3（1-2-6-5）。它覆盖 `TopologySystems::get_face_nodes_quadratic` 的 C3D20 背面面节点表：曾误取相邻右面的边中点（mid(1,2)=nodes[9]、mid(5,6)=nodes[13]，应为 mid(3,4)=nodes[10]、mid(7,8)=nodes[14]），使背面 mortar tie 用面外节点插值。修复后 s50 位移场与 s01 相差 2.6e-17（仅舍入），单元场按积分点集合一致（最大 5.7e-10，差异只是局部轴旋转导致的积分点顺序）。生成自检在 `gen_seg2seg_tie_2nd_suite.py::check_back_face_conn`（正 Jacobian、边中点、界面节点恰为局部面）。

## 验证状态（2026-11-24，9/9 通过）

运行 `python test_case/validate_solver.py --mode release --tag tie_2nd`：Abaqus 二阶参考全部重新生成，9 个用例全部通过。S48 位移最大绝对差 `4.76e-11`、单元场 `4.88e-4`；S49 分别为 `4.75e-11`、`4.88e-4`；S50 分别为 `4.76e-11`、`4.88e-4`；无超差分量。

S50 的晋升记录为 [20261124T070431175753Z](../../../../../docs/validation/20261124T070431175753Z.md)（`--tag tie_2nd` 随后整体复验通过，未重复晋升其他用例的基线）。

二阶从面采样按原生观测规则实现：T6 为每片 45 点（`abaqus-research/evidence/2026-11-24-s48-t6-native`），Q8 为 9×9 点（`evidence/2026-11-24-s06-q8-tie`），离散 dual 与节点归一化由同一规则构造。实测映射对照：T6 `81×25` 到 `1e-12`（`tests/contact/s48_t6_fixture.h`，单测 `TieQuadWeights.T6_45MatchesIndependentlyMeasuredS48`），Q8 `21×65` 到 `1e-12`。

仍待验证：不同面积从面之间的归一化规则、T6 原生 dual 矩阵读取，以及采样点与权重的生成公式。按 `docs/testing.md`，本套件已补 `test_cases.json` 回归条目，并用 `python test_case/validate_solver.py --mode release --tag tie_2nd --promote-baseline` 晋升冻结基线（验证记录 [20261124T062622358531Z](../../../../../docs/validation/20261124T062622358531Z.md)）。

## 扩展批（tie_2nd_ext）

对齐 Obsidian `novafea2026112402_线弹性小变形二阶单元面面绑定接触扩展.md` 的第一批。7 个用例写入 `validation_cases.json`（标签 `tie_2nd` 与 `tie_2nd_ext`），Abaqus 对照全部通过后同样补 `test_cases.json` 回归条目并晋升冻结基线。2026-11-25 首轮 `--tag tie_2nd_ext` 对比：s51–s54 通过；s55 位移通过、单元场最大绝对差 7.34；s56 位移 `1.22e-7`、单元场 21.7。此后保留间隙耦合改为角点线性梯度（Q8 取角点 Q4 梯度，T6 取角点 T3 梯度）并补 T6 线面求交，2026-11-27 release 全量验证 16 个 tie 用例全部通过。2026-11-30 用 `python test_case/validate_solver.py --mode release --tag tie_2nd_ext --promote-baseline --workers 1` 复跑 7 例（Abaqus 现场重算）：全部通过并晋升基线，记录 [20261130T005848595635Z](../../../../../docs/validation/20261130T005848595635Z.md)；s55 位移最大绝对差 `5.42e-11`、单元场 `2.39e-4`；s56 分别为 `6.16e-11`、`2.43e-4`。生成器自检（正 Jacobian、覆盖、从节点集合、压力一致节点力）在 `--check` 时通过。

| 用例 | 来源 | 相对来源的改动 |
| --- | --- | --- |
| s51_q8_pressure_2nd | S06 | 顶面压力 1000，二阶一致节点力，无规定位移 |
| s52_t6_pressure_2nd | S48 | 同上；T6 角点力为零 |
| s53_q8_perturb_2nd | S42 | 4% 扰动，顶面 `u3=1e-3·x/L` |
| s53_q8_flat_bend_2nd | S42 网格尺寸 | 零扰动弯曲对照 |
| s54_t6_unequal_area_2nd | S48 | 升阶前从体横向分界改为 `(0,.125,.5,.625,1)`，面积比 1:3，81 个从节点 |
| s55_q8_gap_noadjust_2nd | S05 | 上块 `+z` 0.05，`POSITION TOLERANCE=0.10`，`ADJUST=NO`，弯曲 |
| s56_t6_gap_noadjust_2nd | S48 | 同 s55 的间隙与弯曲 |

运行：回归 `symtest run -t seg2seg_tie_s5`；验证 `python test_case/validate_solver.py --mode release --tag tie_2nd_ext`。专项间隙探针和 `ADJUST=YES` 变体尚未注册。
