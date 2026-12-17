/-
  一步完成型分析：线性静力与模态按自身完成条件建模（04 阶段）。

  对应 C++：`system/linearstatic_runner.cpp` 与 `system/modal_runner.cpp`。

  关键事实（与 02 阶段记录的设计问题一致）：这两条路径不使用状态层，
  也不逐步接受；它们的完成条件只取决于装配、求解与导出是否成功。
  因此“切换分析不会继承上一次的运动状态”对它们是自动成立的，
  代价是它们的结果无法与已接受状态互相校验。
-/
import NovaFEA.Core.Capability

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 一步完成型分析的完成条件输入。 -/
structure OneShot where
  kind : Analysis
  /-- 是否存在可求解的自由度（`ndof > 0`）。 -/
  hasDofs : Bool
  /-- 装配是否成功（刚度 / 质量尺寸检查等）。 -/
  assembleOk : Bool
  /-- 求解是否成功（线性求解或特征值提取）。 -/
  solveOk : Bool
  /-- 模态：总质量是否为正。 -/
  positiveMass : Bool
  /-- 模态：请求的模态数。 -/
  modes : Nat
  /-- 模态：子空间迭代是否收敛（未收敛时拒绝交付）。 -/
  eigenConverged : Bool
  /-- 结果导出是否成功（位移写回、频率 CSV、结果帧）。 -/
  exportOk : Bool
  deriving DecidableEq, Repr

/-- 一步完成型分析的结果。 -/
inductive OneShotOutcome where
  /-- 完成并交付结果。 -/
  | completed
  /-- 拒绝：装配或求解失败、模态缺质量或请求非法。 -/
  | rejected
  /-- 求解完成但结果导出失败。 -/
  | exportFailed
  deriving DecidableEq, Repr

/-- 严格的模态规格：子空间迭代未收敛时不得报告完成。
    旧策略只告警，与本规格不同；差异记录在 `Theorems/ProgressionGaps.lean`。 -/
def runOneShot (a : OneShot) : OneShotOutcome :=
  match a.kind with
  | .modal =>
      if !a.hasDofs || !a.positiveMass || a.modes = 0 || !a.assembleOk || !a.solveOk ||
          !a.eigenConverged then .rejected
      else if !a.exportOk then .exportFailed
      else .completed
  | .linearStatic =>
      if !a.hasDofs || !a.assembleOk || !a.solveOk then .rejected
      else if !a.exportOk then .exportFailed
      else .completed
  | _ => .rejected

end NovaFEA.Semantics
