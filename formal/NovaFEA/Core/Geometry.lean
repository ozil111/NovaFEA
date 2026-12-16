/-
  参考几何与 Tie ADJUST。

  对应 C++：`system/contact/TieMortarPreprocessor.cpp` 的 `apply_tie_adjust` 与
  `tiemortar::relocate_slave_nodes`（Puso 2004 Eq.26，alpha = 1）、
  `Component::Position` / `Component::PreAdjustPosition`，
  以及 `prepare::invalidate_previous_preparation` 中的参考几何还原。
  设计原则：P1（参考构形是本次离散问题的起点）、P2（派生数据依赖变化时失效）。

  简化（有意为之）：
  - 只建模 mortar tie 的 ADJUST。penalty tie 在 C++ 中忽略 `adjust`
    （`TiePairData::initial_offset` 冻结后没有任何读取者），这里不建模。
  - 坐标按节点的一维模型单位表达，不建模三维向量与单元几何合法性校验
    （C++ 只接受 tet4/hex8 入射单元，并检查中心、Gauss 点与角点 Jacobian）。
  - 权重是整数，权重和记在 `weightSum` 上，目标位置用整数除法。
    这与 C++ 的浮点加权平均同构，且足以区分“调整一次”和“调整两次”。
  - C++ 逐节点记录 `PreAdjustPosition`（只在该节点尚无备份时记录），
    这里按整份几何记录调整前坐标。还原语义相同，且不会丢失更早的备份。
  - 多个 tie 按声明顺序依次作用，后一个 tie 看到前一个 tie 调整后的几何
    （与 C++ 遍历视图的顺序一致）。
-/
import NovaFEA.Core.Identity

namespace NovaFEA.Core

/-- 一条 Tie 约束行：从节点按权重投影到主面节点上。 -/
structure TieRow where
  slave : NodeUid
  masters : List (NodeUid × Int)
  weightSum : Int
  deriving DecidableEq, Repr

/-- 从节点的目标位置：主节点坐标的加权和（`X'_A = Σ W_AB X_B`）。 -/
def TieRow.target (r : TieRow) (pos : NodeUid → Int) : Int :=
  (r.masters.map (fun m => m.2 * pos m.1)).sum / r.weightSum

/-- 作用一条约束行：只改写从节点的参考坐标，其余节点不动。 -/
def applyRow (r : TieRow) (pos : NodeUid → Int) : NodeUid → Int :=
  fun u => if u == r.slave then r.target pos else pos u

/-- 依次作用全部约束行。 -/
def applyRows : List TieRow → (NodeUid → Int) → (NodeUid → Int)
  | [], pos => pos
  | r :: rs, pos => applyRows rs (applyRow r pos)

/-- 几何的三层坐标：输入坐标、参考构形、调整前坐标。
    对应 `Component::InputPosition` / `Position` / `PreAdjustPosition`。 -/
structure Geometry where
  input : NodeUid → Int
  position : NodeUid → Int
  backup : Option (NodeUid → Int)

/-- 还原参考几何：有调整前坐标时恢复它并移除备份
    （`invalidate_previous_preparation` 的还原分支）。 -/
def restore (g : Geometry) : Geometry :=
  { g with position := g.backup.getD g.position, backup := none }

/-- Tie ADJUST：在当前参考几何上作用全部约束行，并记录调整前坐标。
    已有的备份保持不变，对应 C++ “只在节点尚无备份时记录”。 -/
def adjust (rows : List TieRow) (g : Geometry) : Geometry :=
  { g with
    position := applyRows rows g.position
    backup := match g.backup with
      | some b => some b
      | none => some g.position }

/-- 一次准备对几何的全部作用：先还原，再调整。 -/
def prepareGeometry (rows : List TieRow) (g : Geometry) : Geometry :=
  adjust rows (restore g)

theorem applyRow_untied (r : TieRow) (pos : NodeUid → Int) (u : NodeUid)
    (h : u ≠ r.slave) : applyRow r pos u = pos u := by
  simp [applyRow, beq_false_of_ne h]

/-- 调整不写输入坐标：输入坐标只有解析器能写。 -/
theorem adjust_keeps_input (rows : List TieRow) (g : Geometry) :
    (adjust rows g).input = g.input := rfl

theorem restore_keeps_input (g : Geometry) : (restore g).input = g.input := rfl

/-- 还原后再调整，与直接还原等价：调整留下的备份恰好是调整前的参考几何。 -/
theorem restore_adjust (rows : List TieRow) (g : Geometry) :
    restore (adjust rows g) = restore g := by
  cases g with
  | mk i p b =>
    cases b <;> rfl

theorem restore_restore (g : Geometry) : restore (restore g) = restore g := by
  cases g with
  | mk i p b =>
    cases b <;> rfl

/-- 重复准备等价于从原声明重新准备：再准备一次得到同一份参考几何。
    这是“还原 + 调整”顺序的直接后果；若不还原，第二次调整会在已调整的几何上重新积分权重。 -/
theorem prepareGeometry_idempotent (rows : List TieRow) (g : Geometry) :
    prepareGeometry rows (prepareGeometry rows g) = prepareGeometry rows g := by
  unfold prepareGeometry
  rw [restore_adjust, restore_restore]

end NovaFEA.Core
