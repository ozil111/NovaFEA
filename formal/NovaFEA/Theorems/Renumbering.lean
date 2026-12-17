/-
  重编号不变性：合法置换下，绑定与可观察结果按同一映射变换。

  对应 C++：`DofMap`（实体 → 方程号）、`SolvePlan::binding(entt::entity)`、
  `StateManager::element_key` / `node_key`，以及按 `NodeUid` / `ElementUid` 输出的结果。
  设计原则：P3（重排、删除、重编号后，约束、载荷、历史和输出仍须引用正确对象）。

  说明：C++ 目前没有方程重编号能力（`DofNumberingSystem` 按视图顺序分配，
  不做带宽优化），也没有实体重排。这里的定理约束的是“一旦引入重编号，
  绑定与读数必须怎样变换”，而不是对现有编号顺序的描述。
-/
import NovaFEA.Core.Identity
import NovaFEA.Semantics.Prepare

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 置换与布尔相等 -/

/-- 单射函数保持 `==` 的判定结果。 -/
theorem beq_congr_inj {f : Nat → Nat} (hf : Function.Injective f) (a b : Nat) :
    (f a == f b) = (a == b) := by
  by_cases h : a = b
  · subst h
    simp
  · have hne : f a ≠ f b := fun heq => h (hf heq)
    have h₁ : (f a == f b) = false := by
      apply Bool.eq_false_iff.mpr
      intro h'
      exact hne (beq_iff_eq.mp h')
    have h₂ : (a == b) = false := by
      apply Bool.eq_false_iff.mpr
      intro h'
      exact h (beq_iff_eq.mp h')
    rw [h₁, h₂]

/-! ## 实体重编号下的绑定 -/

/-- 实体重编号后的单元声明：只有实体句柄改变，输入标签与全部声明内容不变。 -/
def renameDecl (r : Renumbering) (e : ElementDecl) : ElementDecl :=
  { e with eid := r.fwd e.eid }

/-- 实体重编号后的单元绑定。 -/
def renameBinding (r : Renumbering) (b : ElementBinding) : ElementBinding :=
  { b with eid := r.fwd b.eid }

/-- 实体重编号后的模型。 -/
def renameModel (r : Renumbering) (m : Model) : Model :=
  { m with elements := m.elements.map (renameDecl r) }

/-- 重编号不改变声明的公式身份。 -/
theorem renameDecl_identity (r : Renumbering) (e : ElementDecl) :
    (renameDecl r e).identity = e.identity := rfl

/-- 重编号不改变声明的积分点数。 -/
theorem renameDecl_points (r : Renumbering) (e : ElementDecl) :
    (renameDecl r e).points = e.points := rfl

/-- 重编号不改变声明是否来自遗留推导。 -/
theorem renameDecl_isLegacy (r : Renumbering) (e : ElementDecl) :
    (renameDecl r e).isLegacy = e.isLegacy := rfl

/-- 公式解析不依赖实体句柄：重编号不改变选定的公式、积分点数与遗留标记。 -/
theorem resolveElement_renameDecl (reg : Registry) (r : Renumbering) (e : ElementDecl) :
    resolveElement reg (renameDecl r e) = resolveElement reg e := by
  unfold resolveElement
  rw [renameDecl_points, renameDecl_identity]

/-- 实体重编号后的声明产生的绑定，正是原绑定按同一置换变换。 -/
theorem bindElement_renameDecl (reg : Registry) (r : Renumbering) (e : ElementDecl) :
    bindElement reg (renameDecl r e) = renameBinding r (bindElement reg e) := by
  unfold bindElement
  rw [resolveElement_renameDecl]
  cases hres : resolveElement reg e with
  | none =>
    simp [renameBinding, renameDecl]
    exact ⟨renameDecl_points r e, renameDecl_isLegacy r e⟩
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp [renameDecl, renameBinding]

/-- 重编号后的模型准备出的离散问题，其绑定列表正是原绑定列表按同一置换变换。 -/
theorem buildPlan_renameModel (reg : Registry) (r : Renumbering) (m : Model)
    (a : Analysis) (env : Env) :
    (buildPlan reg (renameModel r m) a env).elements =
      (buildPlan reg m a env).elements.map (renameBinding r) := by
  simp only [buildPlan, renameModel, List.map_map]
  congr 1
  funext e
  exact bindElement_renameDecl reg r e

/-- 按实体句柄查找绑定时，重编号后的查找与原查找按同一置换对应。 -/
theorem findBindingIn_map_rename (r : Renumbering) (hr : r.Legal)
    (bs : List ElementBinding) (eid : EntityId) :
    findBindingIn (bs.map (renameBinding r)) (r.fwd eid) =
      (findBindingIn bs eid).map (renameBinding r) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.map_cons, findBindingIn, renameBinding]
    rw [beq_congr_inj (Renumbering.injective hr) b.eid eid]
    cases hb : (b.eid == eid) with
    | false => exact ih
    | true => rfl

/-- 重编号后的离散问题。 -/
def renamePlan (r : Renumbering) (p : DiscreteProblem) : DiscreteProblem :=
  { p with elements := p.elements.map (renameBinding r) }

/-- 消费者按句柄查找绑定：重编号前后一一对应。 -/
theorem findBinding_rename (r : Renumbering) (hr : r.Legal)
    (p : DiscreteProblem) (eid : EntityId) :
    findBinding (renamePlan r p) (r.fwd eid) = (findBinding p eid).map (renameBinding r) :=
  findBindingIn_map_rename r hr p.elements eid

/-- 重编号不改变绑定的可观察内容：输入标签、公式、积分点数、材料与内核选择都相同。 -/
theorem renameBinding_observable (r : Renumbering) (b : ElementBinding) :
    (renameBinding r b).uid = b.uid ∧
    (renameBinding r b).definition = b.definition ∧
    (renameBinding r b).points = b.points ∧
    (renameBinding r b).material = b.material ∧
    (renameBinding r b).nonlinearKernel = b.nonlinearKernel ∧
    (renameBinding r b).eid = r.fwd b.eid :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## 读数不变性 -/

/-- 合法置换下，按稳定标识读到的位移分量不变：
    方程号重编号、句柄重编号或两者同时重编号，读数都相同。 -/
theorem observable_invariant (r₁ r₂ : Renumbering) (h₁ : r₁.Legal) (h₂ : r₂.Legal)
    (s : NodeScope) (f : Equation → Int) (uid : NodeUid) :
    readNode (renumberBoth r₁ r₂ s) (renumberField r₂ f) uid = readNode s f uid :=
  readNode_renumber_both r₁ r₂ h₁ h₂ s f uid

/-- 合法置换保持作用域链合法：重编号不会让两个不同对象撞到同一存储位置。 -/
theorem renumbering_preserves_legal (r₁ r₂ : Renumbering) (h₁ : r₁.Legal) (h₂ : r₂.Legal)
    {s : NodeScope} (hs : s.Legal) :
    (renumberBoth r₁ r₂ s).Legal := by
  refine ⟨?_, ?_⟩
  · intro u₁ u₂ e hA hB
    obtain ⟨e₁, he₁, hf₁⟩ := map_eq_some r₁.fwd hA
    obtain ⟨e₂, he₂, hf₂⟩ := map_eq_some r₁.fwd hB
    have hee : e₁ = e₂ := Renumbering.injective h₁ (hf₁.trans hf₂.symm)
    subst hee
    exact hs.1 u₁ u₂ e₁ he₁ he₂
  · intro e₁ e₂ d hA hB
    obtain ⟨d₁, hd₁, hf₁⟩ := map_eq_some r₂.fwd hA
    obtain ⟨d₂, hd₂, hf₂⟩ := map_eq_some r₂.fwd hB
    have hdd : d₁ = d₂ := Renumbering.injective h₂ (hf₁.trans hf₂.symm)
    subst hdd
    have hb₁ : s.toEquation (r₁.bwd e₁) = some d₁ := by simpa [h₁.1 e₁] using hd₁
    have hb₂ : s.toEquation (r₁.bwd e₂) = some d₁ := by simpa [h₁.1 e₂] using hd₂
    exact Renumbering.bwd_injective h₁ (hs.2 (r₁.bwd e₁) (r₁.bwd e₂) d₁ hb₁ hb₂)

theorem rejections_rename (reg : Registry) (r : Renumbering) (a : Analysis)
    (es : List ElementDecl) :
    elementRejections reg a (es.map (renameDecl r)) = elementRejections reg a es := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp only [List.map_cons, elementRejections, ih, elementAccepted, elementRejection,
      resolveElement_renameDecl]
    rfl

/-- 包括拓扑失败、逐项拒绝、物化失败与完整计划。查询对应还要求置换合法。 -/
theorem prepare_renameModel (reg : Registry) (r : Renumbering) (m : Model)
    (a : Analysis) (env : Env) :
    prepare reg (renameModel r m) a env =
      (prepare reg m a env).map (renamePlan r) := by
  have hv : validate reg (renameModel r m) a = validate reg m a := by
    simp only [validate, renameModel, rejections_rename, paramRejections, List.isEmpty_map]
    rfl
  have hb : buildPlan reg (renameModel r m) a env = renamePlan r (buildPlan reg m a env) := by
    have he := buildPlan_renameModel reg r m a env
    simp only [buildPlan, renameModel] at he
    simp only [buildPlan, renameModel, he, renamePlan]
    rfl
  have hp : parseRejections (renameModel r m) = parseRejections m := rfl
  unfold prepare
  rw [hv, hb, hp]
  split <;> first | rfl | split <;> first | rfl | split <;> rfl

/-- 外、内力按同一置换存放后，稳定标签上的残差不变，缺失时仍缺失。 -/
theorem residual_renumber (r q : Renumbering) (hr : r.Legal) (hq : q.Legal)
    (s : NodeScope) (ext int : Equation → NodalForce) (u : NodeUid) :
    readNode (renumberBoth r q s)
      (fun i => residualOf (renumberField q ext i) (renumberField q int i)) u =
    readNode s (fun i => residualOf (ext i) (int i)) u :=
  readNode_renumber_both r q hr hq s (fun i => residualOf (ext i) (int i)) u

end NovaFEA.Theorems
