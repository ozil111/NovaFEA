/-
  02 阶段的合法实例与反例。

  每个反例都区分一种“看起来合理但错误”的设计：
  - 重复调整参考几何（不还原就再次 ADJUST）；
  - 非法重编号（把两个对象压到同一个方程号）；
  - 按容器下标而不是稳定标识读历史；
  - 只按积分点序、丢掉单元身份；
  - 跨模型复用相同编号（读取不校验世代）。

  合法实例覆盖：双块拉伸算例的读数、合法置换下的读数不变、按稳定标识读历史与顺序无关。
-/
import NovaFEA.Theorems.Renumbering
import NovaFEA.Theorems.Reprepare

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 合法实例：双块拉伸算例的读数 -/

/-- 双块拉伸算例的作用域链：节点 5 属于下块顶面，节点 11 属于上块底面，
    两者初始坐标重合而编号不同。 -/
def twoBlockScope : NodeScope :=
  { toEntity := fun u => if u = 5 then some 20 else if u = 11 then some 21 else none
    toEquation := fun e => if e = 20 then some 12 else if e = 21 then some 33 else none }

/-- 按方程号存储的位移（模型单位 1e-5，对应 `pull_disp.csv` 中 u3 的量级）。 -/
def twoBlockU : Equation → Int :=
  fun d => if d = 12 then 20061 else if d = 33 then 24619 else 0

/-- 按稳定标识读到两个节点的位移。 -/
theorem twoBlock_reads :
    readNode twoBlockScope twoBlockU 5 = some 20061 ∧
    readNode twoBlockScope twoBlockU 11 = some 24619 := by decide

/-- 节点没有出现在模型里时读不到任何值。 -/
theorem twoBlock_unmapped_node : readNode twoBlockScope twoBlockU 7 = none := by decide

/-- 一个作用域链合法、因而前提可满足的实例。 -/
def shiftScope : NodeScope :=
  { toEntity := fun u => some (u.value + 100)
    toEquation := fun e => some (3 * e) }

theorem shiftScope_legal : shiftScope.Legal := by
  refine ⟨?_, ?_⟩
  · intro u₁ u₂ e h₁ h₂
    have h₁' : u₁.value + 100 = e := by simpa [shiftScope] using h₁
    have h₂' : u₂.value + 100 = e := by simpa [shiftScope] using h₂
    cases u₁; cases u₂
    exact congrArg Index.mk (Nat.add_right_cancel (h₁'.trans h₂'.symm))
  · intro e₁ e₂ d h₁ h₂
    have h₁' : 3 * e₁ = d := by simpa [shiftScope] using h₁
    have h₂' : 3 * e₂ = d := by simpa [shiftScope] using h₂
    exact Nat.mul_left_cancel (by decide) (h₁'.trans h₂'.symm)

/-! ## 合法实例：置换下的读数不变 -/

/-- 交换两个方程号的置换。 -/
def swapRenumbering : Renumbering :=
  { fwd := fun d => if d = 12 then 33 else if d = 33 then 12 else d
    bwd := fun d => if d = 12 then 33 else if d = 33 then 12 else d }

theorem swapRenumbering_legal : swapRenumbering.Legal := by
  constructor
  · intro n
    unfold swapRenumbering
    by_cases h₁ : n = 12 <;> by_cases h₂ : n = 33 <;> simp [h₁, h₂]
  · intro n
    unfold swapRenumbering
    by_cases h₁ : n = 12 <;> by_cases h₂ : n = 33 <;> simp [h₁, h₂]

/-- 句柄与方程号同时重编号后，按稳定标识读到的位移不变。 -/
theorem twoBlock_reads_after_renumbering :
    readNode (renumberBoth swapRenumbering swapRenumbering twoBlockScope)
        (renumberField swapRenumbering twoBlockU) 5 = some 20061 ∧
    readNode (renumberBoth swapRenumbering swapRenumbering twoBlockScope)
        (renumberField swapRenumbering twoBlockU) 11 = some 24619 := by decide

/-! ## 反例：非法重编号 -/

/-- 把所有方程号都压到 0 的“重编号”。 -/
def collapsingRenumbering : Renumbering := { fwd := fun _ => 0, bwd := fun _ => 0 }

/-- 它不是合法置换。 -/
theorem collapsing_is_illegal : ¬ collapsingRenumbering.Legal := by
  intro h
  have h12 : collapsingRenumbering.bwd (collapsingRenumbering.fwd 12) = 12 := h.1 12
  exact absurd h12 (by decide)

/-- 非法重编号破坏读数不变性：节点 5 的位移变成了别的值。 -/
theorem collapsing_breaks_invariance :
    readNode (renumberScope collapsingRenumbering twoBlockScope)
        (renumberField collapsingRenumbering twoBlockU) 5 ≠
      readNode twoBlockScope twoBlockU 5 := by decide

/-- 两个不同节点被压到同一个方程号：作用域链不再单射。 -/
theorem collapsing_scope_is_illegal :
    ¬ (renumberScope collapsingRenumbering twoBlockScope).Legal := by
  intro h
  have heq : (20 : EntityId) = 21 := h.2 20 21 0 (by decide) (by decide)
  exact absurd heq (by decide)

/-! ## 反例：重复调整参考几何 -/

/-- 两条按顺序作用的 Tie 约束行：节点 1 跟随节点 2，节点 2 跟随节点 3。 -/
def chainRows : List TieRow :=
  [ { slave := 1, masters := [(2, 1)], weightSum := 1 },
    { slave := 2, masters := [(3, 1)], weightSum := 1 } ]

/-- 声明的坐标：节点 1、2、3 分别在 0、10、20。 -/
def chainPos : NodeUid → Int :=
  fun u => if u = 1 then 0 else if u = 2 then 10 else if u = 3 then 20 else 0

def chainGeometry : Geometry :=
  { input := chainPos, position := chainPos, backup := none }

/-- 不还原就再次 ADJUST：从节点被再次移动。
    第一次调整后节点 1 在 10（跟随节点 2），第二次调整时节点 2 已被移到 20。 -/
theorem double_adjust_moves_again :
    applyRows chainRows (applyRows chainRows chainPos) 1 ≠
      applyRows chainRows chainPos 1 := by decide

/-- 通过准备入口重复调整则不会移动：还原后再调整得到同一参考几何。 -/
theorem reprepare_keeps_geometry :
    (prepareGeometry chainRows (prepareGeometry chainRows chainGeometry)).position =
      (prepareGeometry chainRows chainGeometry).position := by
  rw [prepareGeometry_idempotent]

/-- 调整确实改写了参考构形，输入坐标保持不变。 -/
theorem adjust_moves_reference_not_input :
    (prepareGeometry chainRows chainGeometry).position 1 = 10 ∧
    (prepareGeometry chainRows chainGeometry).input 1 = 0 := by decide

/-! ## 反例：按容器下标错配历史 -/

def twoHistories : List HistoryEntry :=
  [ { uid := 101, payload := 7 }, { uid := 102, payload := 9 } ]

/-- 容器顺序改变（重排、删除、重编号后的重建顺序）。 -/
def reorderedHistories : List HistoryEntry :=
  [ { uid := 102, payload := 9 }, { uid := 101, payload := 7 } ]

theorem twoHistories_uidsUnique : uidsUnique twoHistories = true := by decide

theorem reorderedHistories_uidsUnique : uidsUnique reorderedHistories = true := by decide

/-- 按稳定标识读取与容器顺序无关。 -/
theorem uid_read_is_order_independent :
    readByUid twoHistories 101 = some 7 ∧
    readByUid reorderedHistories 101 = some 7 ∧
    readByUid twoHistories 102 = some 9 ∧
    readByUid reorderedHistories 102 = some 9 := by decide

/-- 按容器下标读取则错配：同一个下标在重排后指向另一个单元的历史。 -/
theorem index_read_mismatches :
    readByIndex reorderedHistories 0 ≠ readByIndex twoHistories 0 := by decide

/-- 通用保证：标识唯一时，按稳定标识读到的就是那条历史本身。 -/
theorem uid_read_of_unique :
    readByUid twoHistories 101 = some 7 :=
  readByUid_of_unique twoHistories_uidsUnique
    (by decide : ({ uid := 101, payload := 7 } : HistoryEntry) ∈ twoHistories)

/-! ## 反例：只按积分点序、丢掉单元身份 -/

def twoIpHistories : List IpHistory :=
  [ { uid := 101, points := [7, 8] }, { uid := 102, points := [9, 10] } ]

def reorderedIpHistories : List IpHistory :=
  [ { uid := 102, points := [9, 10] }, { uid := 101, points := [7, 8] } ]

/-- 按（稳定标识，积分点序）读取与容器顺序无关。 -/
theorem ip_read_is_order_independent :
    readIp twoIpHistories 101 0 = some 7 ∧
    readIp reorderedIpHistories 101 0 = some 7 := by decide

/-- 只按积分点序在容器里定位，重排后读到另一个单元的积分点。 -/
theorem ip_index_read_mismatches :
    readIpByIndex reorderedIpHistories 0 0 ≠ readIpByIndex twoIpHistories 0 0 := by decide

/-! ## 反例：跨模型复用相同编号 -/

/-- 上一个模型求解后留下的节点镜像（世代 0）。 -/
def staleMirror : Derived (NodeUid → Int) :=
  { value := fun u => if u = 5 then 20061 else 0, stamp := ⟨1, 0, 0⟩ }

/-- 上一个模型的自由度映射（世代 0）。 -/
def staleScopeEntry : Derived NodeScope :=
  { value := twoBlockScope, stamp := ⟨1, 0, 0⟩ }

/-- 重新导入后世代为 1：旧镜像与旧映射都读不出来。 -/
theorem stale_data_rejected_after_reimport :
    readDerived ⟨1, 1, 0⟩ staleMirror = none ∧ readDerived ⟨1, 1, 0⟩ staleScopeEntry = none := by decide

/-- 只递增 epoch 而不校验读取时，新模型读到了上一个模型的位移：
    节点 5 在新模型里本应从初始条件开始。 -/
theorem cross_model_mirror_leak :
    (match unguardedRead staleMirror with
     | some m => some (m 5)
     | none => none) = some 20061 := by decide

/-- 同一份旧映射在不校验读取时被直接复用，跨模型沿用相同编号。 -/
theorem cross_model_scope_leak :
    unguardedRead staleScopeEntry = some twoBlockScope := rfl

/-- 读取条件确实取决于世代：同一份数据只在它自己的世代可读。 -/
theorem guarded_read_depends_on_generation :
    readDerived ⟨1, 1, 0⟩ ({ value := 7, stamp := ⟨1, 1, 0⟩ } : Derived Nat) = some 7 ∧
    readDerived ⟨1, 1, 0⟩ ({ value := 7, stamp := ⟨1, 0, 0⟩ } : Derived Nat) = none := by decide

/-- 旧策略遇到另一个同代模型会返回错误映射。 -/
def generationOnly {α : Type} (cur : Stamp) (d : Derived α) : Option α :=
  if d.stamp.generation = cur.generation then some d.value else none

theorem same_generation_collision :
    generationOnly ⟨2, 0, 0⟩ staleScopeEntry = some twoBlockScope ∧
    readDerived ⟨2, 0, 0⟩ staleScopeEntry = none := ⟨rfl, rfl⟩

end NovaFEA.Theorems
