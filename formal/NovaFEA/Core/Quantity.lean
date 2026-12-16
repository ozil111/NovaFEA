/-
  物理量、构形与分量语义。

  对应 C++：`data_center/components/mesh_components.h` 的 `InputPosition` / `Position` /
  `PreAdjustPosition` / `Displacement`，`system/state/StateManager.h` 的 `AcceptedState::u`，
  以及节点力组件 `ExternalForce` / `InternalForce` / `ContactForce`。
  设计原则：P1（含义不同的量应有可区分的表示；构形与坐标系要说明）。

  简化（有意为之）：
  - 数值用 `Int` 占位。模型只依赖相等性与加减，不依赖浮点语义。
  - 每个节点固定三个平动分量（全局笛卡尔 x/y/z），与 `DofMap::dofs_per_node = 3` 一致。
    旋转分量、局部坐标系与 `coord_sys` 在 C++ 中没有消费者，这里不建模。
  - 坐标、位移与力按“模型单位”表达，不建模单位制换算（C++ 没有单位层）。
  - 输入坐标在 C++ 中只写不读（`InputPosition` 没有读取者），这里仍保留它，
    因为“参考构形是否等于输入坐标”正是 Tie ADJUST 幂等性要讨论的问题。
-/

namespace NovaFEA.Core

/-- 全局笛卡尔坐标系下的三分量向量。 -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

instance : Inhabited Vec3 := ⟨{ x := 0, y := 0, z := 0 }⟩

def Vec3.add (a b : Vec3) : Vec3 := { x := a.x + b.x, y := a.y + b.y, z := a.z + b.z }

def Vec3.sub (a b : Vec3) : Vec3 := { x := a.x - b.x, y := a.y - b.y, z := a.z - b.z }

theorem Vec3.sub_add_self (a b : Vec3) : (a.add b).sub a = b := by
  cases a with
  | mk ax ay az =>
    cases b with
    | mk bx by_ bz =>
      simp only [Vec3.add, Vec3.sub, Vec3.mk.injEq]
      exact ⟨by omega, by omega, by omega⟩

theorem Vec3.add_assoc (a b c : Vec3) : (a.add b).add c = a.add (b.add c) := by
  cases a with
  | mk ax ay az =>
    cases b with
    | mk bx by_ bz =>
      cases c with
      | mk cx cy cz =>
        simp only [Vec3.add, Vec3.mk.injEq]
        exact ⟨by omega, by omega, by omega⟩

/-- 输入坐标：用户声明的坐标，只有输入解析器写入，导入后不再改写。 -/
structure InputCoord where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 参考构形：本次离散问题计算变形的起点（解析器写入，准备阶段可被 Tie ADJUST 修正）。 -/
structure RefCoord where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 位移：相对参考构形的总位移，不是增量。 -/
structure Displacement where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 节点力：全局笛卡尔分量。 -/
structure NodalForce where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 当前构形：参考构形加已接受位移。派生量，不单独存储。 -/
structure CurrentCoord where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 候选构形：参考构形加试算位移。 -/
structure TrialCoord where
  vec : Vec3
  deriving DecidableEq, Repr

/-- 当前构形由参考构形与已接受位移得到（`Position + Displacement`）。 -/
def currentOf (X : RefCoord) (u : Displacement) : CurrentCoord := ⟨X.vec.add u.vec⟩

/-- 候选构形由参考构形与试算位移得到（`Position + u_trial`）。 -/
def trialOf (X : RefCoord) (u : Displacement) : TrialCoord := ⟨X.vec.add u.vec⟩

/-- 由参考构形与当前构形还原位移。 -/
def displacementOf (X : RefCoord) (x : CurrentCoord) : Displacement := ⟨x.vec.sub X.vec⟩

/-- 位移叠加：两个增量步的位移之和仍是相对同一参考构形的总位移。 -/
def Displacement.add (a b : Displacement) : Displacement := ⟨a.vec.add b.vec⟩

/-- 残差：外力减内力（`NonlinearNewton.cpp` 的 `R = F_ext - F_int`）。 -/
def residualOf (fExt fInt : NodalForce) : NodalForce := ⟨fExt.vec.sub fInt.vec⟩

/-- 当前构形可以由参考构形与位移重建：位移不丢失。 -/
theorem displacementOf_currentOf (X : RefCoord) (u : Displacement) :
    displacementOf X (currentOf X u) = u := by
  cases X
  cases u
  exact congrArg Displacement.mk (Vec3.sub_add_self _ _)

/-- 位移是相对参考构形的总位移：再走一个增量步，当前构形等于原当前构形加该步位移。 -/
theorem currentOf_add (X : RefCoord) (u du : Displacement) :
    currentOf X (u.add du) = ⟨(currentOf X u).vec.add du.vec⟩ := by
  cases X
  cases u
  cases du
  exact congrArg CurrentCoord.mk (Vec3.add_assoc _ _ _).symm

/-- 参考构形不变时，同一位移给出同一当前构形；当前构形只依赖这两项。 -/
theorem currentOf_congr {X₁ X₂ : RefCoord} {u₁ u₂ : Displacement}
    (hX : X₁ = X₂) (hu : u₁ = u₂) : currentOf X₁ u₁ = currentOf X₂ u₂ := by
  subst hX; subst hu; rfl

theorem trial_matches_current_on_accept (X : RefCoord) (u : Displacement) :
    (trialOf X u).vec = (currentOf X u).vec := rfl

theorem residual_balance (ext int : NodalForce) :
    (residualOf ext int).vec.add int.vec = ext.vec := by
  cases ext; cases int
  simp [residualOf, Vec3.add, Vec3.sub]

end NovaFEA.Core
