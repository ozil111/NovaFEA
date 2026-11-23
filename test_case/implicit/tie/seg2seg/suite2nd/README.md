# S2S Tie 二阶单元算例（suite2nd）

由 [gen_seg2seg_tie_2nd_suite.py](../../../tools/gen_seg2seg_tie_2nd_suite.py) 确定性生成，升阶自一阶 [suite](../suite/)；用例表对齐 Obsidian `novafea2026112302_开发线弹性小变形二阶单元面面绑定接触.md` 测试方案评审第 1、2 批。重新生成用 `python test_case/tools/gen_seg2seg_tie_2nd_suite.py`（`--check` 校验一致性）。

| 用例 | 一阶来源 | 单元 | 网格 | 状态 |
| --- | --- | --- | --- | --- |
| s01_match_tension_2nd | S01 | C3D20 | 匹配 4×4×2 两侧 | 红灯（绑定失败） |
| s02_match_merged_tension_2nd | S02 | C3D20 | 合并节点对照，无 *TIE | 绿灯 |
| s05_m2to1_tension_2nd | S05 | C3D20 | 2:1 细从粗主 | 红灯（绑定失败） |
| s06_m2to1_swap_tension_2nd | S06 | C3D20 | 2:1 粗从细主 | 红灯（绑定失败） |
| s46_tet_match_tension_2nd | S46 | C3D10 | 匹配 4×4×2（剖分 A） | 红灯（绑定失败） |
| s47_tet_match_merged_tension_2nd | S47 | C3D10 | 合并节点对照，无 *TIE | 绿灯 |
| s48_tet_m2to1_tension_2nd | S48 | C3D10 | 2:1 细从粗主 | 红灯（绑定失败） |
| s49_tet_m2to1_swap_tension_2nd | S49 | C3D10 | 2:1 粗从细主 | 红灯（绑定失败） |

全部用例：线弹性小变形（NLGEOM=NO）、平面界面、零初始间隙、ADJUST=NO、TYPE=SURFACE TO SURFACE、顶面 u3=1e-3 拉伸（NFIX/NLOAD 含边中点）。注册于根 `test_case/validation_cases.json`（tags `tie suite tie_2nd`）。

## 验证状态（2026-11-23，TDD 红灯）

运行 `python test_case/validate_solver.py --mode release --tag tie_2nd --workers 1`：Abaqus 二阶参考（disp/elements CSV）8/8 生成成功；NovaFEA 求解退出成功，但 6 个 Tie 用例在第 4 步与 Abaqus 对比失败，两个合并对照通过——证明 C3D20/C3D10 单元、导入导出与提取链路正确，失败源于绑定。

**首个失败环节**：TieMortar 将二阶面按一阶 T3/Q4 处理，从面仅绑定角点、边中点全部漏绑。s01 证据：界面共 65 节点（25 角点 + 40 边中点），日志输出 `Tie 1: mortar tie materialized: 25 tied / 0 untied slave node(s)`，40 个边中点未进入约束，界面位移按一阶插值传递导致与 Abaqus 二阶参考偏差。

实现二阶绑定后按 `docs/testing.md` 流程重跑并晋升；晋升前需按一阶套件模式补 `test_cases.json` 回归条目。
