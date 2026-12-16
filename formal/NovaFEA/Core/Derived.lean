/-
  派生数据、模型世代与读取条件。

  对应 C++：`registry.ctx()` 中的 `DofMap` / `SolvePlan` / 接触与 Tie 集合 /
  `ContactHistory` / `ContactDiagnostics`，节点上的状态镜像
  `Component::Displacement` / `Velocity` / `Acceleration` 与力暂存，
  以及 `state::StateManager::epoch_`。
  设计原则：P2（派生数据要声明依赖；依赖变化时更新、失效或阻止读取旧值）。

  C++ 通过 registry 所有权、清理和替换实现隔离。这里用逻辑标记检查被保留的旧副本。
-/
import NovaFEA.Core.Identity

namespace NovaFEA.Core

/-- 派生数据依赖的来源。 -/
inductive Dependency
  /-- 依赖模型声明（拓扑、连接、材料、载荷、约束）。 -/
  | model
  /-- 依赖离散问题（自由度映射、约束行、公式绑定、接触与 Tie 集合）。 -/
  | discreteProblem
  /-- 依赖已接受状态（节点镜像、接触诊断、输出缓存）。 -/
  | acceptedState
  deriving DecidableEq, Repr

/-- owner 在独立模型生命周期之间唯一。离散问题使用 revision 0，镜像随提交更新。 -/
structure Stamp where
  owner : Nat
  generation : Generation
  revision : Nat
  deriving DecidableEq, Repr

/-- 一项带世代的派生数据。 -/
structure Derived (α : Type) where
  value : α
  stamp : Stamp
  deriving DecidableEq, Repr

/-- 读取条件：必须匹配模型、世代和版本，否则拒绝读取。 -/
def readDerived {α : Type} (cur : Stamp) (d : Derived α) : Option α :=
  if d.stamp = cur then some d.value else none

/-- 不校验世代的读取（修订前策略：只递增 epoch，读取不设防）。 -/
def unguardedRead {α : Type} (d : Derived α) : Option α :=
  some d.value

theorem readDerived_none_of_ne {α : Type} (cur : Stamp) (d : Derived α)
    (h : d.stamp ≠ cur) : readDerived cur d = none := by
  unfold readDerived
  simp [h]

theorem readDerived_some_iff {α : Type} (cur : Stamp) (d : Derived α) (v : α) :
    readDerived cur d = some v ↔ d.stamp = cur ∧ d.value = v := by
  unfold readDerived
  by_cases h : d.stamp = cur
  · simp [h]
  · simp [h]

/-- 世代推进后，旧世代的数据不可读。 -/
theorem stale_unreadable {α : Type} (d : Derived α) (g : Generation) (owner rev : Nat)
    (h : d.stamp.generation ≤ g) : readDerived ⟨owner, g + 1, rev⟩ d = none := by
  apply readDerived_none_of_ne
  intro heq
  rw [heq] at h
  exact Nat.not_succ_le_self g h

/-- 只递增 epoch 而不校验读取时，旧数据照样可读。 -/
theorem unguarded_reads_stale {α : Type} (d : Derived α) : unguardedRead d = some d.value := rfl

/-- 一类派生数据的容器（对应 `registry.ctx()` 中的一类对象）。 -/
structure Cache (α : Type) where
  entries : List (Derived α)

/-- 当前世代下可读的全部数据。 -/
def Cache.read {α : Type} (cur : Stamp) (c : Cache α) : List α :=
  c.entries.filterMap (readDerived cur)

/-- 容器里的数据都不新于给定世代。 -/
def Cache.fresh {α : Type} (c : Cache α) (g : Generation) : Prop :=
  ∀ d ∈ c.entries, d.stamp.generation ≤ g

theorem mem_filterMap_witness {α β : Type} (f : α → Option β) {l : List α} {b : β}
    (h : b ∈ l.filterMap f) : ∃ a ∈ l, f a = some b := by
  induction l with
  | nil => nomatch h
  | cons x xs ih =>
    simp only [List.filterMap_cons] at h
    cases hfx : f x with
    | none =>
      simp only [hfx] at h
      obtain ⟨a, ha, hfa⟩ := ih h
      exact ⟨a, List.mem_cons_of_mem x ha, hfa⟩
    | some y =>
      simp only [hfx, List.mem_cons] at h
      rcases h with rfl | hm
      · exact ⟨x, List.mem_cons_self, hfx⟩
      · obtain ⟨a, ha, hfa⟩ := ih hm
        exact ⟨a, List.mem_cons_of_mem x ha, hfa⟩

/-- 合法读取只返回当前世代的数据。 -/
theorem cache_read_current {α : Type} (cur : Stamp) (c : Cache α) (v : α)
    (h : v ∈ c.read cur) : ∃ d ∈ c.entries, d.stamp = cur ∧ d.value = v := by
  obtain ⟨d, hd, hrd⟩ := mem_filterMap_witness (readDerived cur) h
  exact ⟨d, hd, (readDerived_some_iff cur d v).mp hrd⟩

/-- 即使旧数据仍然留在容器里，世代推进后也没有任何一项可读。 -/
theorem cache_read_stale_empty {α : Type} (c : Cache α) (g : Generation) (owner rev : Nat)
    (h : c.fresh g) : c.read ⟨owner, g + 1, rev⟩ = [] := by
  unfold Cache.read
  rw [List.filterMap_eq_nil_iff]
  intro d hd
  exact stale_unreadable d g owner rev (h d hd)

end NovaFEA.Core
