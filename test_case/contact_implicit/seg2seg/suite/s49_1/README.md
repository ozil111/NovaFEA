# S49_1：从体缩小并错位

由 `s49_tet4_m2to1_swap_tension` 派生，简称 **S49_1**。用于观察主从网格相对位置改变后，S2S Tie 权重的变化。

从体全部节点按 `x' = 0.8*x + 0.037`、`y' = 0.8*y + 0.019` 变换，z 不变；主面保持不动，从面仍被完整覆盖。连接关系、材料、主从关系、`ADJUST=NO` 和原拉伸边界条件保留。`s49_1.inp` 与 2026-10-28 研究实验的 `shifted.inp` 字节一致。

## 当前进度

- Abaqus 权重辨识：已完成。研究脚本从本几何生成单独的 34 步基位移/仿射探针；本目录 INP 保留原拉伸工况，并非该探针输入。
- Abaqus 原生动态观察：已完成入口与调用栈跟踪、有界阶段调用汇总及无插桩结果核对；记录位于研究仓库当前工作区的 [动态证据批次](../../../../../../abaqus-research/evidence/2026-10-28-s49_1-dynamic/README.md)，尚待固定到新提交。上述 `bd597eb` 依据只覆盖先前的权重实验，不包含本次动态工作。
- NovaFea 拉伸对照：已注册为 `seg2seg_tie_s49_1`，由顶层 validation 配置导入；实际求解对照待运行，尚未晋升回归基准。
- 权重结果和解释统一维护于研究仓库，不在此重复维护。

研究依据固定于 `abaqus-research` 提交 `bd597eb`：

- [当前 Tie 模型](../../../../../../abaqus-research/model/preprocess/constraints/tie/README.md)
- [冻结实验及哈希清单](../../../../../../abaqus-research/evidence/2026-10-28-tie-shifted/)
- [探针生成脚本](../../../../../../abaqus-research/investigations/surface-tie-weights/probe_s49.py)

固定版本路径可用 `git -C ../abaqus-research show bd597eb:<路径>` 查看（从 NovaFea 根目录运行）。以上相对链接打开相邻研究工作区的当前文件。

`import_export.nova` 沿用 suite 约定，从 NovaFea 的 `test_case/` 目录作为工作目录使用。

从 NovaFea 根目录运行本例验证：

```powershell
.venv/Scripts/python.exe test_case/validate_solver.py --mode release -t seg2seg_tie_s49_1 --workers 1
```

沿用 S49 的位移和单元场 CSV 验收标准（相对容差 2%，绝对容差分别为 `1e-8`、`0.01`）。注册和配置校验不代表数值验证通过。
