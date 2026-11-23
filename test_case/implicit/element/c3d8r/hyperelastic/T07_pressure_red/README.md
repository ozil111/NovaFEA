# T07 单单元压力回归

2026-10-21 green 已完成。两个原始 red 在不改容差的条件下均通过，完整超弹回归 `12/12` 通过，单元测试 `40/40` 通过。生产修复在每次 Newton 迭代更新压力，并在同一次面积分中计算 `D=dFext/du`，采用 `Kint-D` 和非对称 SparseLU 求解。

修复后 10 和 50 增量版本的应力最大绝对误差分别为 `3.66e-17` 和 `3.12e-17`，位移最大误差均为 `3.88e-9`，受当前 CSV 六位有效数字限制。`test_cases.json` 已接入上级超弹默认回归。下文保留修复前的 red 证据。T07 大模型复验结果单独记录，不能从小模型 green 推断。

2026-10-21 已建立并运行两个 red，生产代码未修改。模型只有 8 个节点和 1 个 C3D8R，保留 T07 的 Neo Hooke 参数 `C10=0.457, D1=0.022`、面压 `P=1` 和 NLGEOM。它隔离压力与均匀体积响应，未保留 T07 的复杂几何、弯曲和沙漏变形。

## 已确认的结果

| 模型 | NovaFea | Abaqus 原生 | 当前 `uel_implicit.for` |
| --- | --- | --- | --- |
| `pressure.inp`，10 增量 | 完成，但三个正应力均为 `-1.00074`，理论值 `-1` | 完成，解析应力最大误差 `6.10e-11` | 完成，解析应力最大误差 `6.10e-11` |
| `pressure50.inp`，50 增量 | 前 46 增量收敛；第 47 增量从 `t=0.92` 向 `0.94` 推进时倒置，缩步至下限后中止 | 50 增量完成，解析应力最大误差 `8.99e-14` | 50 增量完成，解析应力最大误差 `9.82e-14` |

两份 UEL 输入由相邻项目 `inp_to_vuel.py --solver standard --uel-variables 60 --surface-skin PRESSURE` 生成，用 `src/uel_implicit.for` 实际编译求解。压力由零结构刚度的 SFM3D4 蒙皮传递，与 T07 的 UEL 转换路径一致。没有复制或修改相邻项目算法源码。入口继续包含 `standard/hyperelastic_driver.for` 等模块，源码哈希保存在 `reference/provenance.json`。

两个 red 最初在显式启用的 `validation_red.jsonc` 中。green 后配置改名为 `test_cases.json`，并接入默认超弹回归。期待值始终为成功求解和正确平衡，不使用 expected failure 或反转退出码。

## 独立验收依据

单位立方体三个坐标零面施加对应法向对称约束，三个正面施加同一压力。精确解为均匀等向压缩，`F=lambda*I`。偏应力和沙漏变形均为零。Neo Hooke 体积能为 `Wvol=(J-1)^2/D1`，因此：

```text
sigma11 = sigma22 = sigma33 = 2*(J-1)/D1 = -P
J = 1-D1*P/2 = 0.989
lambda = J^(1/3)
U_i = (lambda-1)*X_i
lambda-1 = -0.0036801938790174127
```

`check_equilibrium.py` 检查全部 8 个节点的三向位移和单积分点的全部 6 个应力分量，并拒绝缺失、重复或非有限值。位移绝对容差 `1e-7`，应力绝对容差 `1e-5`，均高于当前 NovaFea CSV 六位有效数字的舍入误差。四份独立参考均通过同一检查，原始末帧 CSV 和检查 JSON 保存在 `reference/`。

当前 10 增量 red 的实际差异为：

```text
S11: actual=-1.00074, expected=-1, abs_error=0.00074 > 1e-5
node 2 U1: actual=-0.00368293, expected=-0.003680193879,
           abs_error=2.73612e-06 > 1e-7
```

## 已定位与待定位

修复前 `system/nonlinearstatic_runner.cpp` 的 `build_force_vector_at(..., &u_trial)` 在 Newton 循环外执行一次，循环内继续使用该外力。源码顶部关于每迭代重算外力的注释与实际位置不符。green 已修正调用位置，并补齐一致压力切线。

独立的冻结面积预测满足每个加载时刻的标量平衡：

```text
[2*(lambda_n^3-1)/D1] * lambda_n^2 = -P_n * lambda_(n-1)^2
```

`step_study.py` 以二分法求该标量预测，并运行真实求解器。1 增量和 10 增量的预测位移与实测位移分别相差 `9.37e-10` 和 `4.38e-9`，小于 CSV 舍入尺度，见 `reference/step_study.json`。该结果支持 10 增量平衡偏差来自压力面积滞后。

50 增量版本在修复前复现了与 T07 接近的倒置、cutback、最小步长中止形式。修复后两个小模型均通过并已进入日常回归；本轮也核对了每迭代载荷更新和一致压力切线，并复验了相关超弹及全量默认回归。均匀变形对照不能替代非均匀单元算法验证，因此全尺寸 T07 仍需单独确认。

## 全尺寸 T07 状态

2026-10-21 的修复后全尺寸运行达到 `t=0.8`，随后开始 `t=0.9`，但在 7200 秒超时后被终止，没有导出结果 CSV。用户决定本轮先停在小模型 green。是否已修复全尺寸 T07 尚无结论；后续应从 Obsidian 案例笔记中的待办继续，完整运行到 `t=1.0` 后再比较 Abaqus 位移和 S/LE 场。

## 重跑回归

在 `NovaFea/test_case` 下执行。当前 Xiaotong 中的 `symtest` 启动器无法直接导入包，因此本次通过只读 `PYTHONPATH` 指向工作区现有源码，不改动环境安装。

```powershell
$env:PYTHONPATH = 'F:\workspace\symtest-cli\src'
$env:PYTHONIOENCODING = 'utf-8'
conda run --no-capture-output -n Xiaotong symtest run implicit/element/c3d8r/hyperelastic/T07_pressure_red/test_cases.json --no-config --no-parallel --text-report reports/t07_green/small_models.txt
```

当前应返回 0，报告 `Passed: 2, Failed: 0`。修复前应返回 1，报告 `Passed: 0, Failed: 2`，第一个在求解步骤倒置失败，第二个在物理验收步骤失败。仅出现导入错误、找不到文件或超时不算本次 red。

重跑压力步长实验及参考解检查：

```powershell
conda run --no-capture-output -n Xiaotong python implicit/element/c3d8r/hyperelastic/T07_pressure_red/step_study.py
conda run --no-capture-output -n Xiaotong python implicit/element/c3d8r/hyperelastic/T07_pressure_red/check_equilibrium.py implicit/element/c3d8r/hyperelastic/T07_pressure_red/reference/native
conda run --no-capture-output -n Xiaotong python implicit/element/c3d8r/hyperelastic/T07_pressure_red/check_equilibrium.py implicit/element/c3d8r/hyperelastic/T07_pressure_red/reference/uel
conda run --no-capture-output -n Xiaotong python implicit/element/c3d8r/hyperelastic/T07_pressure_red/check_equilibrium.py implicit/element/c3d8r/hyperelastic/T07_pressure_red/reference/native50
conda run --no-capture-output -n Xiaotong python implicit/element/c3d8r/hyperelastic/T07_pressure_red/check_equilibrium.py implicit/element/c3d8r/hyperelastic/T07_pressure_red/reference/uel50
```

步长实验的临时模型位于 `test_case/.work/t07_pressure_red/`，新实验报告写入 `test_case/reports/t07_pressure_study/`。`reference/` 保留修复前快照，重跑不覆盖它。`reference/red_report.txt` 和 `reference/nova50_solve.log` 保留原始失败内容，`reference/nova10.json` 保留平衡偏差。

## 重新生成 Abaqus 证据

在 `NovaFea` 根目录执行，`pressure50` 使用完全相同的命令替换名称即可。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
conda run --no-capture-output -n Xiaotong python ../abaqus_uel_vuel/run_abaqus.py test_case/implicit/element/c3d8r/hyperelastic/T07_pressure_red/pressure.inp --double --keep-sta
conda run --no-capture-output -n Xiaotong python ../abaqus_uel_vuel/inp_to_vuel.py test_case/implicit/element/c3d8r/hyperelastic/T07_pressure_red/pressure.inp test_case/implicit/element/c3d8r/hyperelastic/T07_pressure_red/pressure_uel.inp --E 2.7336714 --nu 0.49498979 --rho 1000 --uel-variables 60 --solver standard --surface-skin PRESSURE
conda run --no-capture-output -n Xiaotong python ../abaqus_uel_vuel/run_abaqus.py test_case/implicit/element/c3d8r/hyperelastic/T07_pressure_red/pressure_uel.inp --vuel --for ../abaqus_uel_vuel/src/uel_implicit.for --keep-sta
```

使用相邻项目 `extractODB/extract_validation_csv.py` 提取末帧 S/LE，UEL 额外传 `--vuel <debug.csv> --strain-var LE`。使用 `extractODB/extract_displacement_csv.py` 提取位移。原生前缀为 `reference/native`，UEL 为 `reference/uel`，50 增量对应 `native50` 和 `uel50`。本次均为 Abaqus 2019x，末帧时间由提取器确认是 `1.0`。已有源码和可执行文件的版本、哈希见 `reference/provenance.json`，本次未重新编译 NovaFea。
