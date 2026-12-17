/-
  对象身份、作用域与映射。

  对应 C++：`Component::NodeUid` / `Component::ElementUid`（输入标签）、
  `entt::entity`（进程内实体句柄）、`DofMap`（实体 → 方程号）、
  `StateManager::node_key` / `element_key`（稳定标识转换接口）、
  `ContactState.h` 的接触状态索引，以及单元内节点序、积分点序等局部索引。
  设计原则：P3（区分对象身份和存储位置；跨作用域通过明确映射转换）。

  简化（有意为之）：
  - 每个节点只跟踪起始方程号，不逐分量建模（`DofMap::dofs_per_node = 3`，
    三个分量共用节点起始方程号，重编号作用于起始方程号）。
  - 实体句柄用 `Nat` 表示。C++ 的 `entt::entity` 含版本位，进程内稳定，跨进程不稳定；
    模型只表达“它是另一层身份，不等于输入标签”。
  - 方程号的重编号用显式的正反置换表示。合法置换的前提是两侧互为逆，
    这条前提在定理里显式出现，不靠“默认重编号是双射”蒙混过关。
-/
import NovaFEA.Core.Quantity

namespace NovaFEA.Core

inductive IndexKind where
  | node | element | localNode | integrationPoint

structure Index (kind : IndexKind) where
  value : Nat
  deriving DecidableEq, Repr

instance (k : IndexKind) (n : Nat) : OfNat (Index k) n := ⟨⟨n⟩⟩

/-- 输入标签：节点在模型中的稳定标识，重新导入后须在目标模型内重新解析。 -/
abbrev NodeUid := Index .node

/-- 输入标签：单元在模型中的稳定标识。 -/
abbrev ElementUid := Index .element

/-- 实体句柄：只在当前 registry 生命周期内有意义。 -/
abbrev EntityId := Nat

/-- 方程号：本次离散问题内未知量的编号。 -/
abbrev Equation := Nat

/-- 单元局部索引：单元内节点序、面内角点序。 -/
abbrev LocalIndex := Index .localNode

/-- 积分点序：单元局部，随单元历史载荷存在。 -/
abbrev IntegrationPoint := Index .integrationPoint

/-- 模型世代：重新导入、重新准备或重置状态时递增。 -/
abbrev Generation := Nat

/-- 一个标识的作用域。跨作用域的引用必须经过显式映射。 -/
inductive Scope
  /-- 输入标签（`NodeUid` / `ElementUid`）：模型级，跨进程稳定。 -/
  | modelInput
  /-- 实体句柄（`entt::entity`）：进程内稳定，重新导入后可能指向别的对象。 -/
  | processEntity
  /-- 方程号：本次离散问题内稳定，重新准备后重新分配。 -/
  | discreteProblem
  /-- 单元局部索引（节点序、积分点序、面内角点）：只在所属单元内有意义。 -/
  | elementLocal
  deriving DecidableEq, Repr

/-- 节点的作用域链：输入标签 → 实体句柄 → 方程号。
    对应 `NodeUid` 组件、`registry.create()` 产生的句柄与 `DofMap::node_to_dof_index`。 -/
structure NodeScope where
  toEntity : NodeUid → Option EntityId
  toEquation : EntityId → Option Equation

/-- 作用域链合法：两层映射都在有定义的范围内单射。
    单射是“不同对象不会撞到同一个存储位置”的前提（P3）。 -/
def NodeScope.Legal (s : NodeScope) : Prop :=
  (∀ u₁ u₂ e, s.toEntity u₁ = some e → s.toEntity u₂ = some e → u₁ = u₂) ∧
  (∀ e₁ e₂ d, s.toEquation e₁ = some d → s.toEquation e₂ = some d → e₁ = e₂)

/-- 按稳定标识读取一个按方程号存储的量（例如位移分量）。
    读取经过完整的作用域链：标签 → 句柄 → 方程号 → 存储位置。 -/
def readNode (s : NodeScope) (field : Equation → α) (uid : NodeUid) : Option α :=
  match s.toEntity uid with
  | none => none
  | some e =>
      match s.toEquation e with
      | none => none
      | some d => some (field d)

/-! ## 重编号 -/

/-- 一次重编号：正向与反向映射。合法性（互为逆）单独作为前提。 -/
structure Renumbering where
  fwd : Nat → Nat
  bwd : Nat → Nat

/-- 合法置换：正反两侧互为逆。 -/
def Renumbering.Legal (r : Renumbering) : Prop :=
  (∀ n, r.bwd (r.fwd n) = n) ∧ (∀ n, r.fwd (r.bwd n) = n)

theorem Renumbering.injective {r : Renumbering} (h : r.Legal) : Function.Injective r.fwd := by
  intro a b hab
  have h' : r.bwd (r.fwd a) = r.bwd (r.fwd b) := congrArg r.bwd hab
  simpa [h.1 a, h.1 b] using h'

theorem map_eq_some {α β : Type} (f : α → β) {o : Option α} {b : β}
    (h : o.map f = some b) : ∃ a, o = some a ∧ f a = b := by
  cases o with
  | none => simp at h
  | some a => exact ⟨a, rfl, Option.some.inj h⟩

/-- 方程号重编号后的作用域链：标签与句柄不变，只有方程号按置换改写。 -/
def renumberScope (r : Renumbering) (s : NodeScope) : NodeScope :=
  { toEntity := s.toEntity, toEquation := fun e => (s.toEquation e).map r.fwd }

/-- 方程号重编号后的存储：新的方程号读到的仍是原来那个方程号上的值。 -/
def renumberField (r : Renumbering) (f : Equation → α) : Equation → α :=
  fun d => f (r.bwd d)

/-- 句柄重编号后的作用域链：方程号层按反向置换改写，保持指向同一存储位置。 -/
def renumberEntities (r : Renumbering) (s : NodeScope) : NodeScope :=
  { toEntity := fun u => (s.toEntity u).map r.fwd
    toEquation := fun e => s.toEquation (r.bwd e) }

/-- 句柄与方程号同时重编号。 -/
def renumberBoth (r₁ r₂ : Renumbering) (s : NodeScope) : NodeScope :=
  { toEntity := fun u => (s.toEntity u).map r₁.fwd
    toEquation := fun e => (s.toEquation (r₁.bwd e)).map r₂.fwd }

/-- 读取链走通时的取值。 -/
theorem readNode_some {s : NodeScope} {f : Equation → α} {uid : NodeUid}
    {e : EntityId} {d : Equation}
    (he : s.toEntity uid = some e) (hd : s.toEquation e = some d) :
    readNode s f uid = some (f d) := by
  unfold readNode
  simp [he, hd]

/-- 输入标签没有对应实体时读不到任何值。 -/
theorem readNode_none_entity {s : NodeScope} {f : Equation → α} {uid : NodeUid}
    (he : s.toEntity uid = none) : readNode s f uid = none := by
  unfold readNode
  simp [he]

/-- 实体没有分配方程号时读不到任何值。 -/
theorem readNode_none_equation {s : NodeScope} {f : Equation → α} {uid : NodeUid}
    {e : EntityId} (he : s.toEntity uid = some e) (hd : s.toEquation e = none) :
    readNode s f uid = none := by
  unfold readNode
  simp [he, hd]

/-- 方程号重编号不改变按稳定标识读到的值。 -/
theorem readNode_renumber (r : Renumbering) (h : r.Legal) (s : NodeScope)
    (f : Equation → α) (uid : NodeUid) :
    readNode (renumberScope r s) (renumberField r f) uid = readNode s f uid := by
  cases he : s.toEntity uid with
  | none =>
    rw [readNode_none_entity (s := renumberScope r s) (f := renumberField r f) he,
        readNode_none_entity (s := s) (f := f) he]
  | some e =>
    cases hd : s.toEquation e with
    | none =>
      have hd' : (renumberScope r s).toEquation e = none := by simp [renumberScope, hd]
      rw [readNode_none_equation (s := renumberScope r s) (f := renumberField r f) he hd',
          readNode_none_equation (s := s) (f := f) he hd]
    | some d =>
      have hd' : (renumberScope r s).toEquation e = some (r.fwd d) := by simp [renumberScope, hd]
      rw [readNode_some (s := renumberScope r s) (f := renumberField r f) he hd',
          readNode_some (s := s) (f := f) he hd]
      simp [renumberField, h.1 d]

/-- 句柄重编号不改变按稳定标识读到的值。 -/
theorem readNode_renumber_entities (r : Renumbering) (h : r.Legal) (s : NodeScope)
    (f : Equation → α) (uid : NodeUid) :
    readNode (renumberEntities r s) f uid = readNode s f uid := by
  cases he : s.toEntity uid with
  | none =>
    have he' : (renumberEntities r s).toEntity uid = none := by simp [renumberEntities, he]
    rw [readNode_none_entity (s := renumberEntities r s) (f := f) he',
        readNode_none_entity (s := s) (f := f) he]
  | some e =>
    have he' : (renumberEntities r s).toEntity uid = some (r.fwd e) := by
      simp [renumberEntities, he]
    cases hd : s.toEquation e with
    | none =>
      have hd' : (renumberEntities r s).toEquation (r.fwd e) = none := by
        simp [renumberEntities, h.1 e, hd]
      rw [readNode_none_equation (s := renumberEntities r s) (f := f) he' hd',
          readNode_none_equation (s := s) (f := f) he hd]
    | some d =>
      have hd' : (renumberEntities r s).toEquation (r.fwd e) = some d := by
        simp [renumberEntities, h.1 e, hd]
      rw [readNode_some (s := renumberEntities r s) (f := f) he' hd',
          readNode_some (s := s) (f := f) he hd]

/-- 句柄与方程号同时重编号，按稳定标识读到的值仍不变。 -/
theorem readNode_renumber_both (r₁ r₂ : Renumbering) (h₁ : r₁.Legal) (h₂ : r₂.Legal)
    (s : NodeScope) (f : Equation → α) (uid : NodeUid) :
    readNode (renumberBoth r₁ r₂ s) (renumberField r₂ f) uid = readNode s f uid := by
  cases he : s.toEntity uid with
  | none =>
    have he' : (renumberBoth r₁ r₂ s).toEntity uid = none := by simp [renumberBoth, he]
    rw [readNode_none_entity (s := renumberBoth r₁ r₂ s) (f := renumberField r₂ f) he',
        readNode_none_entity (s := s) (f := f) he]
  | some e =>
    have he' : (renumberBoth r₁ r₂ s).toEntity uid = some (r₁.fwd e) := by
      simp [renumberBoth, he]
    cases hd : s.toEquation e with
    | none =>
      have hd' : (renumberBoth r₁ r₂ s).toEquation (r₁.fwd e) = none := by
        simp [renumberBoth, h₁.1 e, hd]
      rw [readNode_none_equation (s := renumberBoth r₁ r₂ s) (f := renumberField r₂ f) he' hd',
          readNode_none_equation (s := s) (f := f) he hd]
    | some d =>
      have hd' : (renumberBoth r₁ r₂ s).toEquation (r₁.fwd e) = some (r₂.fwd d) := by
        simp [renumberBoth, h₁.1 e, hd]
      rw [readNode_some (s := renumberBoth r₁ r₂ s) (f := renumberField r₂ f) he' hd',
          readNode_some (s := s) (f := f) he hd]
      simp [renumberField, h₂.1 d]

theorem Renumbering.bwd_injective {r : Renumbering} (h : r.Legal) : Function.Injective r.bwd := by
  intro a b hab
  have h' : r.fwd (r.bwd a) = r.fwd (r.bwd b) := congrArg r.fwd hab
  simpa [h.2 a, h.2 b] using h'

theorem renumberScope_legal {r : Renumbering} (hr : r.Legal) {s : NodeScope}
    (hs : s.Legal) : (renumberScope r s).Legal := by
  refine ⟨hs.1, ?_⟩
  intro e₁ e₂ d h₁ h₂
  obtain ⟨d₁, hd₁, hf₁⟩ := map_eq_some r.fwd h₁
  obtain ⟨d₂, hd₂, hf₂⟩ := map_eq_some r.fwd h₂
  have hdd : d₁ = d₂ := Renumbering.injective hr (hf₁.trans hf₂.symm)
  subst hdd
  exact hs.2 e₁ e₂ d₁ hd₁ hd₂

theorem renumberEntities_legal {r : Renumbering} (hr : r.Legal) {s : NodeScope}
    (hs : s.Legal) : (renumberEntities r s).Legal := by
  refine ⟨?_, ?_⟩
  · intro u₁ u₂ e h₁ h₂
    obtain ⟨e₁, he₁, hf₁⟩ := map_eq_some r.fwd h₁
    obtain ⟨e₂, he₂, hf₂⟩ := map_eq_some r.fwd h₂
    have hee : e₁ = e₂ := Renumbering.injective hr (hf₁.trans hf₂.symm)
    subst hee
    exact hs.1 u₁ u₂ e₁ he₁ he₂
  · intro e₁ e₂ d h₁ h₂
    exact Renumbering.bwd_injective hr (hs.2 (r.bwd e₁) (r.bwd e₂) d h₁ h₂)

/-! ## 状态条目的键：稳定标识与容器下标 -/

/-- 一条单元历史：按稳定标识 `ElementUid` 记录。
    对应 `AcceptedState::elements`（`unordered_map<ElementKey, ElementHistory>`）。 -/
structure HistoryEntry where
  uid : ElementUid
  payload : Int
  deriving DecidableEq, Repr

/-- 按稳定标识读取历史。 -/
def readByUid : List HistoryEntry → ElementUid → Option Int
  | [], _ => none
  | h :: hs, uid => if h.uid == uid then some h.payload else readByUid hs uid

/-- 按容器下标读取历史（错误的读取方式：下标不是对象身份）。 -/
def readByIndex (hs : List HistoryEntry) (i : Nat) : Option Int :=
  match hs[i]? with
  | none => none
  | some h => some h.payload

/-- 历史条目的稳定标识两两不同。 -/
def uidsUnique : List HistoryEntry → Bool
  | [] => true
  | h :: hs => !(hs.any (fun h' => h'.uid == h.uid)) && uidsUnique hs

theorem historyMemCases {h h' : HistoryEntry} {hs : List HistoryEntry}
    (hm : h' ∈ h :: hs) : h' = h ∨ h' ∈ hs := by
  cases hm with
  | head => exact Or.inl rfl
  | tail _ h => exact Or.inr h

theorem historyAnyOfMem (p : HistoryEntry → Bool) {hs : List HistoryEntry} {h : HistoryEntry}
    (hm : h ∈ hs) (hp : p h = true) : hs.any p = true := by
  rw [List.any_eq_true]
  exact ⟨h, hm, hp⟩

/-- 标识两两不同时，按稳定标识读到的就是那条历史本身。 -/
theorem readByUid_of_unique {hs : List HistoryEntry} {h : HistoryEntry}
    (hu : uidsUnique hs = true) (hm : h ∈ hs) :
    readByUid hs h.uid = some h.payload := by
  induction hs with
  | nil => nomatch hm
  | cons x xs ih =>
    simp only [uidsUnique, Bool.and_eq_true, Bool.not_eq_true'] at hu
    obtain ⟨hno, hu'⟩ := hu
    simp only [readByUid]
    by_cases hx : (x.uid == h.uid) = true
    · simp only [hx, ite_true]
      rcases historyMemCases hm with hxh | hxs
      · rw [hxh]
      · have hbeq : h.uid = x.uid := (beq_iff_eq.mp hx).symm
        have hdn : (h.uid == x.uid) = true := by simp [hbeq]
        have hany : xs.any (fun h' => h'.uid == x.uid) = true := historyAnyOfMem _ hxs hdn
        rw [hany] at hno
        nomatch hno
    · simp only [hx]
      rcases historyMemCases hm with hxh | hxs
      · have h1 : (x.uid == h.uid) = true := by simp [hxh]
        exact absurd h1 hx
      · exact ih hu' hxs

/-- 只要同一条历史在两个容器里、且两边标识都唯一，按稳定标识读到的载荷就相同：
    与容器顺序无关。 -/
theorem readByUid_perm_invariant {hs₁ hs₂ : List HistoryEntry} {h : HistoryEntry}
    (hu₁ : uidsUnique hs₁ = true) (hu₂ : uidsUnique hs₂ = true)
    (hm₁ : h ∈ hs₁) (hm₂ : h ∈ hs₂) :
    readByUid hs₁ h.uid = readByUid hs₂ h.uid := by
  rw [readByUid_of_unique hu₁ hm₁, readByUid_of_unique hu₂ hm₂]

/-! ## 积分点：单元局部作用域 -/

/-- 一个单元的按积分点历史。积分点序只在所属单元内有意义。 -/
structure IpHistory where
  uid : ElementUid
  points : List Int
  deriving DecidableEq, Repr

/-- 按（稳定标识，积分点序）读取：两个作用域都参与定位。 -/
def readIp : List IpHistory → ElementUid → IntegrationPoint → Option Int
  | [], _, _ => none
  | h :: hs, uid, ip => if h.uid == uid then h.points[ip.value]? else readIp hs uid ip

/-- 只按积分点序在容器里定位（错误的读取方式：丢掉了单元身份）。 -/
def readIpByIndex (hs : List IpHistory) (i : Nat) (ip : IntegrationPoint) : Option Int :=
  match hs[i]? with
  | none => none
  | some h => h.points[ip.value]?

/-- 元素任意重排，包含找不到单元或积分点的情况。 -/
theorem readIp_perm {xs ys : List IpHistory} (p : xs.Perm ys)
    (unique : (xs.map IpHistory.uid).Nodup) (uid : ElementUid) (ip : IntegrationPoint) :
    readIp xs uid ip = readIp ys uid ip := by
  induction p with
  | nil => rfl
  | cons h _ ih =>
    simp only [List.map_cons, List.nodup_cons] at unique
    simp only [readIp, ih unique.2]
  | swap x y xs =>
    simp at unique
    simp only [readIp]
    by_cases hx : x.uid = uid
    · have hy : y.uid ≠ uid := by rw [← hx]; exact unique.1.1
      simp [hx, hy]
    · simp [hx]
  | trans p _ ih₁ ih₂ =>
    exact (ih₁ unique).trans (ih₂ ((p.map IpHistory.uid).nodup_iff.mp unique))

end NovaFEA.Core
