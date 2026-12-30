/-
  准备的正确性与完备性。

  对应 C++：`system/prepare/PrepareAnalysis.cpp` 与 `system/element/FormulationRegistry.cpp`。

  证明内容：
  - `validate_nil_iff`：静态检查全部通过，当且仅当模型属于 `Supported` 定义的范围；
  - `prepare_ok_iff`：准备成功，当且仅当环境就绪、模型受支持，且结果就是 `buildPlan`；
  - `prepare_sound`：准备成功产生的离散问题满足分析声明的全部静态前提（`WellFormed`），
    并如实绑定模型声明（`BindsModel`）；
  - `prepare_complete`：受支持范围内的模型不会被准备错误拒绝；
  - `prepared_bindings_resolvable`：准备后每个单元的绑定都可解析；
  - `prepare_ignores_unrelated_formulation`：新增与现有模型无关的公式不改变已有选择。
-/
import NovaFEA.Core.Support
import NovaFEA.Semantics.Prepare

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 列表与拒绝项 -/

theorem append_eq_nil_iff {α : Type} {l₁ l₂ : List α} :
    l₁ ++ l₂ = [] ↔ l₁ = [] ∧ l₂ = [] := by
  constructor
  · intro h
    cases l₁ with
    | nil => exact ⟨rfl, h⟩
    | cons _ _ => nomatch h
  · intro ⟨h₁, h₂⟩
    simp [h₁, h₂]

theorem rejectIf_nil_iff (c : Bool) (r : Rejection) :
    rejectIf c r = [] ↔ c = false := by
  cases c <;> simp [rejectIf]

theorem isEmpty_eq_true_iff {α : Type} (l : List α) : l.isEmpty = true ↔ l = [] := by
  cases l <;> simp

theorem parseRejections_nil_iff (m : Model) :
    parseRejections m = [] ↔ m.parseErrors = 0 := by
  unfold parseRejections
  cases m.parseErrors with
  | zero => simp
  | succ n => simp

/-! ## 逐单元检查与受支持条件 -/

/-- 能力检查与“分析要求的每项能力都被公式提供”等价。 -/
theorem capabilitiesOk_iff (d : Definition) (a : Analysis) :
    capabilitiesOk d a = true ↔ ∀ c, requires a c = true → d.provides.has c = true := by
  constructor
  · intro h c hc
    rw [capabilitiesOk] at h
    have h' : (!(requires a c) || d.provides.has c) = true := all_capability h c
    simp [hc] at h'
    exact h'
  · intro h
    rw [capabilitiesOk, List.all_eq_true]
    intro c _
    cases hc : requires a c
    · simp
    · simp [h c hc]

/-- 材料检查与 `MaterialSupported` 等价。 -/
theorem materialOk_iff (d : Definition) (a : Analysis) (m : MaterialFamilies) :
    materialOk d a m = true ↔ MaterialSupported d a m := by
  unfold materialOk MaterialSupported
  cases a <;> cases m.linearElastic <;> cases m.hyperelastic <;> cases m.hyperfoam <;>
    cases d.materials.linearElastic <;> cases d.materials.hyperelastic <;>
    cases d.materials.hyperfoam <;>
    simp [requiresLinearMaterial]

theorem resolve_according_to_declaration (reg : Registry) (e : ElementDecl) :
    resolveElement reg e = declaredResolution reg e := by
  have find (n : Name) : reg.find? (fun d => d.name == n) = lookup reg n := by
    induction reg with
    | nil => rfl
    | cons d ds ih => cases hn : (d.name == n) <;> simp [lookup, ih, hn]
  cases hi : e.identity with
  | declared n pts =>
    simp [declaredResolution, elementName, ElementDecl.isLegacy, resolveElement, hi, find]
    cases lookup reg n <;> rfl
  | legacy t pts =>
    cases hn : deriveLegacy t e.points with
    | none => simp [declaredResolution, elementName, resolveElement, hi, hn]
    | some n =>
      simp [declaredResolution, elementName, ElementDecl.isLegacy, resolveElement, hi, hn, find]
      cases lookup reg n <;> rfl

/-- 显式运动学请求不会被默认规则覆盖：选择结果中的运动学等于请求，除非请求为 `auto`。 -/
theorem selectNonlinearKernel_respects_request (d : Definition) (m : MaterialFamilies)
    (req : KinematicFormulation) (kin : KinematicFormulation) (k : NonlinearKernel)
    (h : selectNonlinearKernel d m req = some (kin, k)) :
    req = .auto ∨ kin = req := by
  unfold selectNonlinearKernel at h
  split at h
  · cases req with
    | auto => exact Or.inl rfl
    | ul => simp at h
    | tl => simp at h
  · cases req with
    | auto => exact Or.inl rfl
    | ul =>
      dsimp only at h
      split at h
      · simp at h
        exact Or.inr h.1.symm
      · simp at h
    | tl =>
      dsimp only at h
      split at h
      · simp at h
        exact Or.inr h.1.symm
      · simp at h

/-- 选择存在且公式声明了非线性内核时，解析出的内核非空。 -/
theorem selectedKernel_ne_none (d : Definition) (m : MaterialFamilies)
    (req : KinematicFormulation)
    (hsel : (selectNonlinearKernel d m req).isSome = true)
    (hd : (d.nonlinear != .none) = true) :
    (selectedKernel d m req != .none) = true := by
  cases hEq : selectNonlinearKernel d m req with
  | none => simp [hEq] at hsel
  | some sel =>
    obtain ⟨kin, k⟩ := sel
    unfold selectedKernel
    rw [hEq]
    dsimp only
    unfold selectNonlinearKernel at hEq
    split at hEq
    · cases req with
      | auto =>
        dsimp only at hEq
        split at hEq
        · simp at hEq
          rw [← hEq.2]
          decide
        · split at hEq
          · simp at hEq
            rw [← hEq.2]
            decide
          · split at hEq
            · simp at hEq
              rw [← hEq.2]
              decide
            · split at hEq
              · simp at hEq
                rw [← hEq.2]
                decide
              · simp at hEq
                rw [← hEq.2]
                exact hd
      | ul => simp at hEq
      | tl => simp at hEq
    · cases req with
      | auto =>
        dsimp only at hEq
        split at hEq
        · split at hEq
          · simp at hEq; rw [← hEq.2]; decide
          · simp at hEq; rw [← hEq.2]; decide
          · simp at hEq
        · split at hEq
          · simp at hEq; rw [← hEq.2]; decide
          · split at hEq
            · simp at hEq; rw [← hEq.2]; decide
            · simp at hEq
      | ul =>
        dsimp only at hEq
        split at hEq
        · simp at hEq; rw [← hEq.2]; decide
        · simp at hEq
      | tl =>
        dsimp only at hEq
        split at hEq
        · simp at hEq; rw [← hEq.2]; decide
        · simp at hEq

theorem requires_iff_needs (a : Analysis) (c : Capability) :
    requires a c = true ↔ Needs a c := by
  cases a <;> cases c <;> simp [requires, Needs]

theorem meshOk_iff (e : ElementDecl) (d : Definition) (pts : Nat) :
    meshOk e d pts = true ↔ MeshCompatible e d pts := by
  simp [meshOk, integrationRuleCompatible, MeshCompatible, IntegrationRuleDeclared]
  grind

/-- 单元通过静态检查，当且仅当它满足 `ElementSupported`。 -/
theorem elementAccepted_iff (reg : Registry) (a : Analysis) (e : ElementDecl) :
    elementAccepted reg a e = true ↔ ElementSupported reg a e := by
  unfold elementAccepted ElementSupported
  rw [← resolve_according_to_declaration]
  cases hres : resolveElement reg e with
  | none => simp
  | some t =>
    rcases t with ⟨d, pts, lg⟩

    constructor
    · intro h
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
      obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, hsel⟩, hreq⟩, h4⟩ := h
      refine ⟨(meshOk_iff e d pts).mp h1, ?_, ?_, hsel, hreq, ?_⟩
      · intro c hc
        exact (capabilitiesOk_iff d a).mp h2 c ((requires_iff_needs a c).mpr hc)
      · exact (materialOk_iff d a e.material).mp h3
      · intro ha
        intro hk
        have hbad := h4
        rw [ha] at hbad
        simp [hk] at hbad
    · intro ⟨h1, h2, h3, hsel, hreq, h4⟩
      simp only [Bool.and_eq_true, Bool.not_eq_true']
      refine ⟨⟨⟨⟨⟨(meshOk_iff e d pts).mpr h1, (capabilitiesOk_iff d a).mpr (fun c hc => h2 c ((requires_iff_needs a c).mp hc))⟩, (materialOk_iff d a e.material).mpr h3⟩, hsel⟩, hreq⟩, ?_⟩
      cases hbad :
          (a == .nonlinearStatic && selectedKernel d e.material e.kinematic == .none)
      · rfl
      · exfalso
        simp only [Bool.and_eq_true] at hbad
        obtain ⟨ha, hk⟩ := hbad
        have ha' : a = .nonlinearStatic := beq_iff_eq.mp ha
        have hk' : selectedKernel d e.material e.kinematic = .none := beq_iff_eq.mp hk
        exact h4 ha' hk'

/-- 单元拒绝项定位输入对象：主题总是该单元的 `ElementUid`。 -/
theorem elementRejection_subject (reg : Registry) (a : Analysis) (e : ElementDecl) :
    (elementRejection reg a e).subject = e.uid := by
  unfold elementRejection
  cases hres : resolveElement reg e with
  | none => rfl
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    by_cases h1 : meshOk e d pts = true
    · by_cases h2 : capabilitiesOk d a = true
      · by_cases h3 : materialOk d a e.material = true
        · by_cases h4 : ((selectNonlinearKernel d e.material e.kinematic).isSome &&
              kinematicRequestAllowed a e.kinematic) = true <;>
            simp [h1, h2, h3, h4]
        · simp [h1, h2, h3]
      · simp [h1, h2]
    · simp [h1]

/-- 单元拒绝项报告第一个失败的检查。 -/
theorem elementRejection_first_failure (reg : Registry) (a : Analysis) (e : ElementDecl)
    (h : elementAccepted reg a e = false) :
    (resolveElement reg e = none ∧
      (elementRejection reg a e).kind = .unresolvedFormulation) ∨
    (∃ d pts lg, resolveElement reg e = some (d, pts, lg) ∧
      meshOk e d pts = false ∧
      (elementRejection reg a e).kind = .meshRuleMismatch) ∨
    (∃ d pts lg, resolveElement reg e = some (d, pts, lg) ∧
      meshOk e d pts = true ∧ capabilitiesOk d a = false ∧
      (elementRejection reg a e).kind = .missingCapability) ∨
    (∃ d pts lg, resolveElement reg e = some (d, pts, lg) ∧
      meshOk e d pts = true ∧ capabilitiesOk d a = true ∧
      materialOk d a e.material = false ∧
      (elementRejection reg a e).kind = .materialRejected) ∨
    (∃ d pts lg, resolveElement reg e = some (d, pts, lg) ∧
      meshOk e d pts = true ∧ capabilitiesOk d a = true ∧
      materialOk d a e.material = true ∧
      !((selectNonlinearKernel d e.material e.kinematic).isSome &&
        kinematicRequestAllowed a e.kinematic) = true ∧
      (elementRejection reg a e).kind = .kinematicRejected) ∨
    (∃ d pts lg, resolveElement reg e = some (d, pts, lg) ∧
      meshOk e d pts = true ∧ capabilitiesOk d a = true ∧
      materialOk d a e.material = true ∧
      ((selectNonlinearKernel d e.material e.kinematic).isSome &&
        kinematicRequestAllowed a e.kinematic) = true ∧
      a = .nonlinearStatic ∧ selectedKernel d e.material e.kinematic = .none ∧
      (elementRejection reg a e).kind = .noNonlinearKernel) := by
  unfold elementAccepted at h
  unfold elementRejection
  cases hres : resolveElement reg e with
  | none => exact Or.inl ⟨rfl, rfl⟩
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp only [hres] at h
    by_cases h1 : meshOk e d pts = true
    · by_cases h2 : capabilitiesOk d a = true
      · by_cases h3 : materialOk d a e.material = true
        · by_cases h4 : ((selectNonlinearKernel d e.material e.kinematic).isSome &&
              kinematicRequestAllowed a e.kinematic) = true
          · right; right; right; right; right
            simp [h1, h2, h3, h4] at h
            refine ⟨d, pts, lg, rfl, h1, h2, h3, h4, h.1, h.2, ?_⟩
            simp [h1, h2, h3, h4]
          · right; right; right; right; left
            refine ⟨d, pts, lg, rfl, h1, h2, h3, ?_, ?_⟩
            · simp [h4]
            · simp [h1, h2, h3, h4]
        · right; right; right; left
          refine ⟨d, pts, lg, rfl, h1, h2, ?_, ?_⟩
          · simp [h3]
          · simp [h1, h2, h3]
      · right; right; left
        refine ⟨d, pts, lg, rfl, h1, ?_, ?_⟩
        · simp [h2]
        · simp [h1, h2]
    · right; left
      refine ⟨d, pts, lg, rfl, ?_, ?_⟩
      · simp [h1]
      · simp [h1]

theorem elementRejections_nil_iff (reg : Registry) (a : Analysis) (es : List ElementDecl) :
    elementRejections reg a es = [] ↔ ∀ e ∈ es, elementAccepted reg a e = true := by
  induction es with
  | nil =>
    simp [elementRejections]
  | cons e es ih =>
    simp only [elementRejections, append_eq_nil_iff]
    constructor
    · intro ⟨h1, h2⟩ e' he'
      rcases mem_cons_cases he' with rfl | hm
      · cases hacc : elementAccepted reg a e' with
        | true => rfl
        | false => simp [hacc] at h1
      · exact ih.mp h2 e' hm
    · intro h
      refine ⟨?_, ih.mpr (fun e' hm => h e' (List.mem_cons_of_mem e hm))⟩
      cases hacc : elementAccepted reg a e with
      | true => rfl
      | false =>
        have h' := h e List.mem_cons_self
        rw [hacc] at h'
        nomatch h'

/-! ## 接触、指定位移、载荷与参数 -/

theorem familyAllowed_iff (a : Analysis) (f : ContactFamily) :
    ContactFamilySupported a f = true ↔ FamilyAllowed a f := by
  cases a <;> cases f <;> simp [ContactFamilySupported, FamilyAllowed]

theorem contactHead_nil_iff (a : Analysis) (c : ContactDecl) :
    contactHeadRejections a c = [] ↔ ContactSupported a c := by
  unfold contactHeadRejections ContactSupported
  cases hf : c.family with
  | none => simp
  | some f =>

    simp only [← familyAllowed_iff]
    cases ContactFamilySupported a f <;> simp

theorem contactRejections_nil_iff (a : Analysis) (cs : List ContactDecl) :
    contactRejections a cs = [] ↔ ∀ c ∈ cs, ContactSupported a c := by
  induction cs with
  | nil => simp [contactRejections]
  | cons c cs ih =>
    simp only [contactRejections, append_eq_nil_iff]
    constructor
    · intro ⟨h1, h2⟩ c' hc'
      rcases mem_cons_cases hc' with rfl | hm
      · exact (contactHead_nil_iff a c').mp h1
      · exact ih.mp h2 c' hm
    · intro h
      refine ⟨(contactHead_nil_iff a c).mpr (h c List.mem_cons_self),
        ih.mpr (fun c' hm => h c' (List.mem_cons_of_mem c hm))⟩

theorem spcHead_nil_iff (a : Analysis) (s : SpcDecl) :
    spcHeadRejections a s = [] ↔ SpcSupported a s := by
  unfold spcHeadRejections
  rw [rejectIf_nil_iff]
  unfold SpcSupported
  by_cases ha : a = .explicit
  · subst ha
    simp [SpcSupportedExplicit, and_assoc]
  · have hne : (a == .explicit) = false := by simp [ha]
    simp [ha, hne]

theorem spcRejections_nil_iff (a : Analysis) (ss : List SpcDecl) :
    spcRejections a ss = [] ↔ ∀ s ∈ ss, SpcSupported a s := by
  induction ss with
  | nil => simp [spcRejections]
  | cons s ss ih =>
    simp only [spcRejections, append_eq_nil_iff]
    constructor
    · intro ⟨h1, h2⟩ s' hs'
      rcases mem_cons_cases hs' with rfl | hm
      · exact (spcHead_nil_iff a s').mp h1
      · exact ih.mp h2 s' hm
    · intro h
      refine ⟨(spcHead_nil_iff a s).mpr (h s List.mem_cons_self),
        ih.mpr (fun s' hm => h s' (List.mem_cons_of_mem s hm))⟩

theorem pressureRejections_nil_iff (ps : List PressureDecl) :
    pressureRejections ps = [] ↔ ∀ p ∈ ps, p.binds = true := by
  induction ps with
  | nil => simp [pressureRejections]
  | cons p ps ih =>
    simp only [pressureRejections, append_eq_nil_iff, rejectIf_nil_iff]
    constructor
    · intro ⟨h1, h2⟩ p' hp'
      rcases mem_cons_cases hp' with rfl | hm
      · cases hb : p'.binds with
        | true => rfl
        | false => simp [hb] at h1
      · exact ih.mp h2 p' hm
    · intro h
      refine ⟨?_, ih.mpr (fun p' hm => h p' (List.mem_cons_of_mem p hm))⟩
      cases hb : p.binds with
      | true => rfl
      | false =>
        have h' := h p List.mem_cons_self
        rw [hb] at h'
        nomatch h'

private theorem all_opt {α : Type} (o : Option α) (f : α → Bool) :
    o.all f = true ↔ optValid o (fun v => f v = true) := by
  cases o <;> simp [optValid]

private theorem all_convergence (o : Option ConvergenceDecl) :
    o.all convergenceOk = true ↔ optValid o ConvergenceDeclValid := by
  cases o <;> simp [optValid, convergenceOk, ConvergenceDeclValid, Scalar.finiteOk, and_assoc]

private theorem all_times (o : Option (List Scalar)) :
    o.all (fun ts => ts.all Scalar.positiveFinite) = true ↔
    optListValid o (fun t => t.positiveFinite = true) := by
  cases o <;> simp [optListValid]

theorem paramsOk_iff (m : Model) (a : Analysis) :
    paramsOk m a = true ↔ ParamsSupported m a := by
  cases a <;> simp [paramsOk, ParamsSupported, OutputParamsValid, NonlinearParamsValid,
    TimeDeclValid, ImplicitParamsValid, ModalParamsValid, all_times, all_convergence] <;>
    simp [all_opt] <;> grind

theorem paramRejections_nil_iff (m : Model) (a : Analysis) :
    paramRejections m a = [] ↔ m.elements ≠ [] ∧ ParamsSupported m a := by
  simp [paramRejections, rejectIf_nil_iff, paramsOk_iff]

theorem loads_ok (m : Model) :
    loadRejections m = [] ↔
    (∀ l ∈ m.nodalLoads, l.translational = true ∧ 0 < l.targetCount) ∧
    m.baseAccelerations = 0 := by
  simp [loadRejections, rejectIf_nil_iff, List.filterMap_eq_nil_iff, Nat.pos_iff_ne_zero]

/-! ## 静态检查与受支持范围 -/

/-- 静态检查全部通过，当且仅当模型属于 `Supported` 定义的范围。
    这是“准备不会错误接受”与“准备不会错误拒绝”两条保证的共同基础。 -/
theorem validate_nil_iff (reg : Registry) (m : Model) (a : Analysis) :
    validate reg m a = [] ↔ Supported reg m a := by
  unfold validate
  rw [append_eq_nil_iff, loads_ok, append_eq_nil_iff, append_eq_nil_iff, append_eq_nil_iff, append_eq_nil_iff,
      append_eq_nil_iff]
  constructor
  · intro ⟨⟨h5, hF⟩, hloads⟩
    obtain ⟨h4, hE⟩ := h5
    obtain ⟨h3, hD⟩ := h4
    obtain ⟨h2, hC⟩ := h3
    obtain ⟨hA, hB⟩ := h2
    have hP := (paramRejections_nil_iff m a).mp hF
    exact ⟨(parseRejections_nil_iff m).mp hA,
      hP.1,
      fun e he => (elementAccepted_iff reg a e).mp
        ((elementRejections_nil_iff reg a m.elements).mp hB e he),
      (contactRejections_nil_iff a m.contacts).mp hC,
      (spcRejections_nil_iff a m.spcs).mp hD,
      (pressureRejections_nil_iff m.pressures).mp hE,
      hP.2, hloads⟩
  · intro ⟨hA, hne, hB, hC, hD, hE, hF, hloads⟩
    refine ⟨?_, hloads⟩
    refine ⟨⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩
    · exact (parseRejections_nil_iff m).mpr hA
    · exact (elementRejections_nil_iff reg a m.elements).mpr
        (fun e he => (elementAccepted_iff reg a e).mpr (hB e he))
    · exact (contactRejections_nil_iff a m.contacts).mpr hC
    · exact (spcRejections_nil_iff a m.spcs).mpr hD
    · exact (pressureRejections_nil_iff m.pressures).mpr hE
    · exact (paramRejections_nil_iff m a).mpr ⟨hne, hF⟩

/-! ## 准备入口 -/

/-- 准备成功，当且仅当环境就绪、模型受支持，且结果就是 `buildPlan` 构造的离散问题。
    失败时不产生任何离散问题。 -/
theorem prepare_ok_iff (reg : Registry) (m : Model) (a : Analysis) (env : Env)
    (p : DiscreteProblem) :
    prepare reg m a env = .ok p ↔
      EnvReady env ∧ Supported reg m a ∧ p = buildPlan reg m a env := by
  unfold prepare
  by_cases h1 : (!env.topology) = true
  · -- 拓扑不可用：直接拒绝
    simp only [h1, ite_true]
    constructor
    · intro h
      nomatch h
    · intro ⟨⟨htop, _⟩, _, _⟩
      have hfalse : env.topology = false := by
        cases ht : env.topology
        · rfl
        · simp [ht] at h1
      rw [hfalse] at htop
      nomatch htop
  · simp only [h1]
    by_cases h2 : (validate reg m a).isEmpty = true
    · simp only [h2, ite_true]
      by_cases h3 : env.materialized = true
      · -- 静态检查通过且物化成功
        simp only [h3, ite_true]
        constructor
        · intro h
          cases h
          have htop : env.topology = true := by
            cases ht : env.topology
            · simp [ht] at h1
            · rfl
          exact ⟨⟨htop, h3⟩,
            (validate_nil_iff reg m a).mp ((isEmpty_eq_true_iff (validate reg m a)).mp h2),
            rfl⟩
        · intro ⟨_, _, hp⟩
          cases hp
          rfl
      · -- 物化失败
        simp only [h3]
        constructor
        · intro h
          nomatch h
        · intro ⟨⟨_, hmat⟩, _, _⟩
          exact absurd hmat h3
    · -- 静态检查未通过
      simp only [h2]
      constructor
      · intro h
        nomatch h
      · intro ⟨_, hsup, _⟩
        have hval : (validate reg m a).isEmpty = true :=
          (isEmpty_eq_true_iff (validate reg m a)).mpr ((validate_nil_iff reg m a).mpr hsup)
        exact absurd hval h2

/-- 准备正确性（不依赖注册表良构的部分）：成功时环境就绪、模型受支持、
    结果如实绑定模型声明。 -/
theorem prepare_sound_supported (reg : Registry) (m : Model) (a : Analysis) (env : Env)
    (p : DiscreteProblem) (h : prepare reg m a env = .ok p) :
    EnvReady env ∧ Supported reg m a ∧ BindsModel reg m p := by
  obtain ⟨henv, hsup, hp⟩ := (prepare_ok_iff reg m a env p).mp h
  refine ⟨henv, hsup, ?_⟩
  rw [hp]
  unfold BindsModel buildPlan
  simp

/-- 完备性：受支持范围内的模型在就绪环境中不会被准备错误拒绝。 -/
theorem prepare_complete (reg : Registry) (m : Model) (a : Analysis) (env : Env)
    (hsup : Supported reg m a) (henv : EnvReady env) :
    ∃ p, prepare reg m a env = .ok p :=
  ⟨buildPlan reg m a env, (prepare_ok_iff reg m a env _).mpr ⟨henv, hsup, rfl⟩⟩

/-! ## 绑定满足分析前提 -/

/-- 解析成功得到的定义一定来自注册表。 -/
theorem resolveElement_mem {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (h : resolveElement reg e = some (d, pts, lg)) : d ∈ reg := by
  unfold resolveElement at h
  cases hid : e.identity with
  | declared name p =>
    simp only [hid] at h
    cases hl : lookup reg name with
    | none => simp [hl] at h
    | some d' =>
      simp only [hl, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, _, _⟩ := h
      exact (lookup_mem hl).1
  | legacy topology p =>
    simp only [hid] at h
    cases hd : deriveLegacy topology e.points with
    | none => simp [hd] at h
    | some name =>
      simp only [hd] at h
      cases hl : lookup reg name with
      | none => simp [hl] at h
      | some d' =>
        simp only [hl, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, _, _⟩ := h
        exact (lookup_mem hl).1

/-- 公式绑定了非线性内核时，为材料选出的非线性内核同样非空。 -/
theorem nonlinearKernelFor_ne_none (d : Definition) (m : MaterialFamilies)
    (req : KinematicFormulation)
    (hsel : (selectNonlinearKernel d m req).isSome = true)
    (h : (d.nonlinear != .none) = true) :
    (selectedKernel d m req != .none) = true :=
  selectedKernel_ne_none d m req hsel h

theorem bindElement_definition {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (hres : resolveElement reg e = some (d, pts, lg)) :
    (bindElement reg e).definition = d := by
  unfold bindElement
  simp only [hres]

theorem bindElement_points {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (hres : resolveElement reg e = some (d, pts, lg)) :
    (bindElement reg e).points = pts := by
  unfold bindElement
  simp only [hres]

theorem bindElement_material {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (hres : resolveElement reg e = some (d, pts, lg)) :
    (bindElement reg e).material = e.material := by
  unfold bindElement
  simp only [hres]

theorem bindElement_nonlinearKernel {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (hres : resolveElement reg e = some (d, pts, lg)) :
    (bindElement reg e).nonlinearKernel = selectedKernel d e.material e.kinematic := by
  unfold bindElement
  simp only [hres]

/-- 公式为某项能力绑定了内核时，单元绑定也为该能力提供了内核。 -/
theorem bindingKernelBound_of_kernelBound {reg : Registry} {e : ElementDecl} {d : Definition}
    {pts : Nat} {lg : Bool} (hres : resolveElement reg e = some (d, pts, lg))
    (hsel : (selectNonlinearKernel d e.material e.kinematic).isSome = true)
    (c : Capability) (h : kernelBound d c = true) :
    bindingKernelBound (bindElement reg e) c = true := by
  unfold bindElement
  simp only [hres, bindingKernelBound]
  cases c with
  | linearStiffness => exact h
  | lumpedMass => exact h
  | internalForce => exact h
  | residual => exact nonlinearKernelFor_ne_none d e.material e.kinematic hsel h
  | tangent => exact nonlinearKernelFor_ne_none d e.material e.kinematic hsel h

/-- 受支持的单元声明产生的绑定满足分析前提。
    内核非空这一条依赖注册表良构（声明提供的能力必须绑定内核）。 -/
theorem elementSupported_bindingWellFormed {reg : Registry} {a : Analysis} {e : ElementDecl}
    (hreg : kernelsBoundB reg = true) (h : ElementSupported reg a e) :
    ElementBindingWellFormed a (bindElement reg e) := by
  unfold ElementSupported at h
  rw [← resolve_according_to_declaration] at h
  cases hres : resolveElement reg e with
  | none => simp [hres] at h
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp only [hres] at h
    obtain ⟨h1, h2, h3, hsel, hreq, h4⟩ := h
    have hmem : d ∈ reg := resolveElement_mem hres
    have hk : ∀ c, d.provides.has c = true → kernelBound d c = true :=
      (kernelsBoundB_iff reg).mp hreg d hmem
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · rw [bindElement_definition hres, bindElement_points hres]
      have hmesh := (meshOk_iff e d pts).mpr h1
      exact (Bool.and_eq_true _ _ |>.mp hmesh).2
    · intro c hc
      rw [bindElement_definition hres]
      have provided := h2 c ((requires_iff_needs a c).mp hc)
      exact ⟨provided, bindingKernelBound_of_kernelBound hres hsel c (hk c provided)⟩
    · rw [bindElement_definition hres, bindElement_material hres]
      exact h3
    · intro ha
      rw [bindElement_nonlinearKernel hres]
      exact h4 ha
    · rw [bindElement_nonlinearKernel hres, bindElement_definition hres,
        bindElement_material hres]
      cases hs : selectNonlinearKernel d e.material e.kinematic with
      | none => simp [hs] at hsel
      | some sel =>
        refine ⟨e.kinematic, sel, hs, ?_⟩
        simp [selectedKernel, hs]

/-! ## 分析控制满足合法性 -/

theorem resolveEndTime_positiveFinite {d : AnalysisDecl} (h : TimeDeclValid d) :
    (resolveEndTime d).positiveFinite = true := by
  unfold resolveEndTime
  cases ho : d.endTime with
  | none =>
    simp only [Option.getD_none]
    decide
  | some s =>
    simp only [Option.getD_some]
    have h1' : optValid (some s) (fun s => s.positiveFinite = true) := by
      simpa [ho, optValid] using h.1
    exact h1'

theorem resolveInitialDt_positiveFinite {d : AnalysisDecl} (h : TimeDeclValid d) :
    (resolveInitialDt d).positiveFinite = true := by
  unfold resolveInitialDt
  cases ho : d.initialDt with
  | none =>
    simp only [Option.getD_none]
    decide
  | some s =>
    simp only [Option.getD_some]
    have h2' : optValid (some s) (fun s => s.positiveFinite = true) := by
      simpa [ho, optValid] using h.2.1
    exact h2'

theorem resolveMinDt_positiveFinite {d : AnalysisDecl} (h : TimeDeclValid d) :
    (resolveMinDt d).positiveFinite = true := by
  unfold resolveMinDt
  cases ho : d.minDt with
  | none =>
    simp only [Option.getD_none]
    decide
  | some s =>
    simp only [Option.getD_some]
    have h3' : optValid (some s) (fun s => s.positiveFinite = true) := by
      simpa [ho, optValid] using h.2.2.1
    exact h3'

theorem resolveMaxDt_positiveFinite {d : AnalysisDecl} (h : TimeDeclValid d) :
    (resolveMaxDt d).positiveFinite = true := by
  unfold resolveMaxDt
  cases ho : d.maxDt with
  | none =>
    simp only [Option.getD_none]
    exact resolveEndTime_positiveFinite h
  | some s =>
    simp only [Option.getD_some]
    have h4' : optValid (some s) (fun s => s.positiveFinite = true) := by
      simpa [ho, optValid] using h.2.2.2.1
    exact h4'

theorem normalizedInitialDt_positiveFinite {d : AnalysisDecl} (h : TimeDeclValid d) :
    (normalizedInitialDt d).positiveFinite = true := by
  have he := resolveEndTime_positiveFinite h
  have hmx := resolveMaxDt_positiveFinite h
  have hi := resolveInitialDt_positiveFinite h
  unfold normalizedInitialDt
  by_cases c1 : (resolveInitialDt d).value ≤ 0 ∨
      (resolveEndTime d).value < (resolveInitialDt d).value
  · simp only [c1, ite_true]
    by_cases c2 : 0 < (resolveMaxDt d).value
    · simp only [c2, ite_true]
      by_cases c3 : (resolveMaxDt d).value < (resolveEndTime d).value
      · simp only [c3, ite_true]; exact hmx
      · simp only [c3, ite_false]; exact he
    · simp only [c2, ite_false]; exact he
  · simp only [c1, ite_false]
    by_cases c2 : 0 < (resolveMaxDt d).value
    · simp only [c2, ite_true]
      by_cases c3 : (resolveMaxDt d).value < (resolveInitialDt d).value
      · simp only [c3, ite_true]; exact hmx
      · simp only [c3, ite_false]; exact hi
    · simp only [c2, ite_false]; exact hi

theorem normalizedInitialDt_le_endTime {d : AnalysisDecl} :
    decide ((normalizedInitialDt d).value ≤ (resolveEndTime d).value) = true := by
  unfold normalizedInitialDt
  by_cases c1 : (resolveInitialDt d).value ≤ 0 ∨
      (resolveEndTime d).value < (resolveInitialDt d).value
  · simp only [c1, ite_true]
    by_cases c2 : 0 < (resolveMaxDt d).value
    · simp only [c2, ite_true]
      by_cases c3 : (resolveMaxDt d).value < (resolveEndTime d).value
      · simp only [c3, ite_true]
        exact decide_eq_true_eq.mpr (by omega)
      · simp only [c3, ite_false]
        exact decide_eq_true_eq.mpr (by omega)
    · simp only [c2, ite_false]
      exact decide_eq_true_eq.mpr (by omega)
  · simp only [c1, ite_false]
    have hi : (resolveInitialDt d).value ≤ (resolveEndTime d).value := by omega
    by_cases c2 : 0 < (resolveMaxDt d).value
    · simp only [c2, ite_true]
      by_cases c3 : (resolveMaxDt d).value < (resolveInitialDt d).value
      · simp only [c3, ite_true]
        exact decide_eq_true_eq.mpr (by omega)
      · simp only [c3, ite_false]
        exact decide_eq_true_eq.mpr (by omega)
    · simp only [c2, ite_false]
      exact decide_eq_true_eq.mpr (by omega)

theorem normalizedInitialDt_le_maxDt {d : AnalysisDecl} (h : TimeDeclValid d) :
    decide ((normalizedInitialDt d).value ≤ (resolveMaxDt d).value) = true := by
  have hmx := resolveMaxDt_positiveFinite h
  have hpos : 0 < (resolveMaxDt d).value := by
    unfold Scalar.positiveFinite at hmx
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hmx
    exact hmx.2
  unfold normalizedInitialDt
  simp only [hpos, ite_true]
  by_cases c1 : (resolveInitialDt d).value ≤ 0 ∨
      (resolveEndTime d).value < (resolveInitialDt d).value
  · simp only [c1, ite_true]
    by_cases c3 : (resolveMaxDt d).value < (resolveEndTime d).value
    · simp only [c3, ite_true]
      exact decide_eq_true_eq.mpr (by omega)
    · simp only [c3, ite_false]
      exact decide_eq_true_eq.mpr (by omega)
  · simp only [c1, ite_false]
    by_cases c3 : (resolveMaxDt d).value < (resolveInitialDt d).value
    · simp only [c3, ite_true]
      exact decide_eq_true_eq.mpr (by omega)
    · simp only [c3, ite_false]
      exact decide_eq_true_eq.mpr (by omega)

theorem convergenceOf_ok {d : AnalysisDecl}
    (h : optValid d.convergence ConvergenceDeclValid) :
    (convergenceOf d).declared = false ∨ ConvergenceValid (convergenceOf d) := by
  unfold convergenceOf
  cases hc : d.convergence with
  | none => left; rfl
  | some c =>
    right
    have h' : ConvergenceDeclValid c := by simpa [hc, optValid] using h
    unfold ConvergenceValid ConvergenceDeclValid at *
    exact h'

theorem extrapolationOf_ok {d : AnalysisDecl}
    (h : optValid d.extrapolation
      (fun x => x.minIncrementRatio.nonNegativeFinite = true)) :
    (extrapolationOf d).declared = false ∨
      (extrapolationOf d).minIncrementRatio.nonNegativeFinite = true := by
  unfold extrapolationOf
  cases hc : d.extrapolation with
  | none => left; rfl
  | some x =>
    right
    have h' : x.minIncrementRatio.nonNegativeFinite = true := by simpa [hc, optValid] using h
    exact h'

theorem outputTimes_ok {d : AnalysisDecl}
    (h : optListValid d.outputTimes (fun t => t.positiveFinite = true)) :
    ∀ t ∈ d.outputTimes.getD [], t.positiveFinite = true := by
  cases hc : d.outputTimes with
  | none => intro t ht; simp at ht
  | some ts =>
    intro t ht
    simp only [Option.getD_some] at ht
    have h' : ∀ t ∈ ts, t.positiveFinite = true := by simpa [hc, optListValid] using h
    exact h' t ht

/-- 分析实体存在时，模型声明的合法性传递到准备阶段实际使用的声明上；
    没有分析实体时使用默认声明，默认声明本身合法。 -/
theorem nonlinearParams_controlDecl (m : Model) (h : NonlinearParamsValid m) :
    TimeDeclValid (controlDecl m) ∧
    optValid (controlDecl m).convergence ConvergenceDeclValid ∧
    optValid (controlDecl m).extrapolation
      (fun x => x.minIncrementRatio.nonNegativeFinite = true) ∧
    optListValid (controlDecl m).outputTimes (fun t => t.positiveFinite = true) := by
  unfold NonlinearParamsValid at h
  by_cases hp : m.analysis.present = true
  · have hcd : controlDecl m = m.analysis := by
      unfold controlDecl
      simp [hp]
    rw [hcd]
    rcases h with hfalse | ⟨h1, h2, h3, h4⟩
    · rw [hp] at hfalse
      nomatch hfalse
    · exact ⟨h1, h2, h3, h4⟩
  · have hcd : controlDecl m = noAnalysis := by
      unfold controlDecl
      simp [hp]
    rw [hcd]
    refine ⟨by decide, by decide, by decide, by decide⟩

/-- 非线性静力的分析声明合法时，准备阶段绑定的控制满足 `ControlWellFormed`。 -/
theorem controlWellFormed_of_nonlinearParamsValid (m : Model) (h : NonlinearParamsValid m) :
    ControlWellFormed (controlOf m) := by
  obtain ⟨ht, hconv, hexp, hout⟩ := nonlinearParams_controlDecl m h
  refine ⟨resolveEndTime_positiveFinite ht,
    normalizedInitialDt_positiveFinite ht,
    resolveMinDt_positiveFinite ht,
    resolveMaxDt_positiveFinite ht,
    ht.2.2.2.2,
    normalizedInitialDt_le_endTime,
    normalizedInitialDt_le_maxDt ht,
    convergenceOf_ok hconv,
    extrapolationOf_ok hexp,
    outputTimes_ok hout⟩

theorem nonlinearParamsValid_of_supported {m : Model} {a : Analysis}
    (h : ParamsSupported m a) (ha : a = .nonlinearStatic) : NonlinearParamsValid m := by
  obtain ⟨h1, _, _, _⟩ := h
  rcases h1 with hne | hv
  · exact absurd ha hne
  · exact hv

/-! ## 准备正确性 -/

theorem mem_filterMap_exists {α β : Type} (f : α → Option β) {l : List α} {b : β}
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

/-- 准备正确性：成功产生的离散问题满足分析声明的全部静态前提，
    并如实绑定模型声明。
    注册表良构（声明提供的能力都绑定了内核）是内核非空这一条的前提，
    当前公式表满足它（`baseRegistry_wellFormed`）。 -/
theorem prepare_sound {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (hreg : kernelsBoundB reg = true)
    (h : prepare reg m a env = .ok p) :
    EnvReady env ∧ Supported reg m a ∧ WellFormed a p ∧ BindsModel reg m p := by
  obtain ⟨henv, hsup, hp⟩ := (prepare_ok_iff reg m a env p).mp h
  have hne : m.elements ≠ [] := hsup.2.1
  have helem : ∀ e ∈ m.elements, ElementSupported reg a e := hsup.2.2.1
  have hcontact : ∀ c ∈ m.contacts, ContactSupported a c := hsup.2.2.2.1
  have hparams : ParamsSupported m a := hsup.2.2.2.2.2.2.1
  refine ⟨henv, hsup, ?_, ?_⟩
  · rw [hp]
    unfold WellFormed buildPlan
    refine ⟨rfl, rfl, ?_, ?_, rfl, ?_, ?_, rfl⟩
    · cases he : m.elements with
      | nil => exact absurd he hne
      | cons _ _ => simp
    · intro b hb
      rw [List.mem_map] at hb
      obtain ⟨e, he, hbe⟩ := hb
      rw [← hbe]
      exact elementSupported_bindingWellFormed hreg (helem e he)
    · intro c hc
      obtain ⟨cd, hcd, hcf⟩ := mem_filterMap_exists contactBindingOf hc
      have hcs : ContactSupported a cd := hcontact cd hcd
      unfold contactBindingOf at hcf
      cases hf : cd.family with
      | none => simp [hf] at hcf
      | some f =>
        simp only [hf, Option.map_some, Option.some.injEq] at hcf
        rw [← hcf]
        unfold ContactSupported at hcs
        simp only [hf] at hcs
        exact (familyAllowed_iff a f).mpr hcs
    · intro ha
      refine ⟨by simp [ha], ?_⟩
      exact controlWellFormed_of_nonlinearParamsValid m
        (nonlinearParamsValid_of_supported hparams ha)
  · rw [hp]
    unfold BindsModel buildPlan
    simp

/-! ## 准备后必需绑定可解析 -/

theorem bindElement_eid (reg : Registry) (e : ElementDecl) :
    (bindElement reg e).eid = e.eid := by
  unfold bindElement
  cases resolveElement reg e <;> rfl

/-- 绑定在列表中时，按它的实体身份查找一定得到某个绑定。 -/
theorem findBindingIn_isSome {bs : List ElementBinding} {b : ElementBinding}
    (h : b ∈ bs) : ∃ b', findBindingIn bs b.eid = some b' ∧ b'.eid = b.eid := by
  induction bs with
  | nil => nomatch h
  | cons x xs ih =>
    simp only [findBindingIn]
    by_cases hx : (x.eid == b.eid) = true
    · simp only [hx, ite_true]
      exact ⟨x, rfl, beq_iff_eq.mp hx⟩
    · simp only [hx]
      rcases mem_cons_cases h with hbx | hm
      · have h1 : (x.eid == x.eid) = true := by simp
        rw [hbx] at hx
        rw [h1] at hx
        nomatch hx
      · obtain ⟨b', hb', heq⟩ := ih hm
        exact ⟨b', hb', heq⟩

/-- 实体身份两两不同时，按身份查到的就是那个绑定本身。 -/
theorem findBindingIn_of_unique {bs : List ElementBinding} {b : ElementBinding}
    (hu : eidsUnique bs = true) (h : b ∈ bs) :
    findBindingIn bs b.eid = some b := by
  induction bs with
  | nil => nomatch h
  | cons x xs ih =>
    simp only [eidsUnique, Bool.and_eq_true, Bool.not_eq_true'] at hu
    obtain ⟨hno, hu'⟩ := hu
    simp only [findBindingIn]
    by_cases hx : (x.eid == b.eid) = true
    · simp only [hx, ite_true]
      rcases mem_cons_cases h with hbx | hm
      · rw [hbx]
      · have hbeq : b.eid = x.eid := (beq_iff_eq.mp hx).symm
        have hdn : (b.eid == x.eid) = true := by simp [hbeq]
        have hany : xs.any (fun b' => b'.eid == x.eid) = true := any_of_mem _ hm hdn
        rw [hany] at hno
        nomatch hno
    · simp only [hx]
      rcases mem_cons_cases h with hbx | hm
      · have h1 : (x.eid == b.eid) = true := by simp [hbx]
        exact absurd h1 hx
      · exact ih hu' hm

theorem any_map_bindElement (reg : Registry) (es : List ElementDecl) (k : Nat) :
    (es.map (bindElement reg)).any (fun b => b.eid == k) =
      es.any (fun e => e.eid == k) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp [bindElement_eid, ih]

/-- 模型元素身份两两不同时，绑定列表中的身份也两两不同。 -/
theorem eidsUnique_map_bindElement (reg : Registry) (es : List ElementDecl)
    (h : declEidsUnique es = true) : eidsUnique (es.map (bindElement reg)) = true := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp only [declEidsUnique, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨hno, h'⟩ := h
    have hany := any_map_bindElement reg es e.eid
    show (!(es.map (bindElement reg)).any (fun b' => b'.eid == (bindElement reg e).eid) &&
        eidsUnique (es.map (bindElement reg))) = true
    rw [bindElement_eid, hany, ih h', hno]
    rfl

/-- 准备后每个单元声明的绑定都在离散问题里，且与解析结果一致。 -/
theorem prepared_bindings_resolvable {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare reg m a env = .ok p) :
    ∀ e ∈ m.elements, bindElement reg e ∈ p.elements ∧ (bindElement reg e).eid = e.eid := by
  obtain ⟨_, _, hp⟩ := (prepare_ok_iff reg m a env p).mp h
  have helems : p.elements = m.elements.map (bindElement reg) := by
    rw [hp]
    rfl
  intro e he
  refine ⟨?_, bindElement_eid reg e⟩
  rw [helems]
  exact List.mem_map_of_mem he

/-- 准备后消费者按实体身份查找绑定一定成功（`SolvePlan::binding` 不返回空）。 -/
theorem prepared_lookup_resolves {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare reg m a env = .ok p) (e : ElementDecl)
    (he : e ∈ m.elements) :
    ∃ b, findBinding p e.eid = some b ∧ b.eid = e.eid := by
  obtain ⟨hmem, heid⟩ := prepared_bindings_resolvable h e he
  unfold findBinding
  rw [← heid]
  exact findBindingIn_isSome hmem

/-- 模型元素身份两两不同时，消费者查到的正是该单元的绑定，不会错配到别的单元。 -/
theorem prepared_lookup_finds_binding {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare reg m a env = .ok p)
    (hu : declEidsUnique m.elements = true) (e : ElementDecl) (he : e ∈ m.elements) :
    findBinding p e.eid = some (bindElement reg e) := by
  obtain ⟨_, _, hp⟩ := (prepare_ok_iff reg m a env p).mp h
  have helems : p.elements = m.elements.map (bindElement reg) := by
    rw [hp]
    rfl
  have hu' : eidsUnique (m.elements.map (bindElement reg)) = true :=
    eidsUnique_map_bindElement reg m.elements hu
  have hmem : bindElement reg e ∈ m.elements.map (bindElement reg) :=
    List.mem_map_of_mem he
  unfold findBinding
  rw [helems, ← bindElement_eid reg e]
  exact findBindingIn_of_unique hu' hmem

/-- 成功计划中的节点绑定数是所有声明目标数之和，且没有未覆盖的声明。 -/
theorem prepared_nodal_coverage {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare reg m a env = .ok p) :
    p.nodalLoadBindings = (m.nodalLoads.map NodalLoadDecl.targetCount).sum ∧
      (∀ l ∈ m.nodalLoads, l.translational = true ∧ 0 < l.targetCount) ∧
      p.baseAccelerationCount = 0 := by
  obtain ⟨_, hs, rfl⟩ := (prepare_ok_iff reg m a env p).mp h
  obtain ⟨_, _, _, _, _, _, _, loads, accel⟩ := hs
  refine ⟨?_, loads, accel⟩
  simp only [buildPlan]
  congr 1
  apply List.map_congr_left
  intro l hl
  simp [(loads l hl).1]

theorem consumer_no_fallback (plan : Option DiscreteProblem) (eid : Nat) :
    consumerBinding plan eid = none ↔ ∀ p, plan = some p → findBinding p eid = none := by
  cases plan <;> simp [consumerBinding]

/-- 结果提取和装配按实体得到同一个绑定，其中拓扑与节点数由原模型决定。 -/
theorem prepared_consumer_shape {reg : Registry} {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare reg m a env = .ok p)
    (hu : declEidsUnique m.elements = true) (e : ElementDecl) (he : e ∈ m.elements) :
    ∃ b, consumerBinding (some p) e.eid = some b ∧ b.definition.topology = e.meshTopology ∧
      b.definition.nodes = e.nodeCount ∧ IntegrationRuleDeclared b.definition b.points := by
  refine ⟨bindElement reg e, prepared_lookup_finds_binding h hu e he, ?_⟩
  have ok := ((prepare_ok_iff reg m a env p).mp h).2.1.2.2.1 e he
  unfold ElementSupported at ok
  rw [← resolve_according_to_declaration] at ok
  cases hr : resolveElement reg e with
  | none => simp [hr] at ok
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp only [hr] at ok
    rw [bindElement_definition hr, bindElement_points hr]
    exact ⟨ok.1.1.symm, ok.1.2.1.symm, ok.1.2.2⟩

private theorem baseRegistry_hyperelastic_selection {d : Definition}
    (hmem : d ∈ baseRegistry) (hdmat : d.materials.hyperelastic = true)
    {m : MaterialFamilies} {req : KinematicFormulation}
    (hm : m.hyperelastic = true)
    (hsel : (selectNonlinearKernel d m req).isSome = true) :
    (d.name = .c3d8 ∧ selectedKernel d m req = .c3d8FullHyperelastic) ∨
    (d.name = .c3d8r ∧ selectedKernel d m req = .c3d8rHyperelastic) := by
  simp only [baseRegistry, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · cases req with
    | auto =>
      exact Or.inl ⟨rfl, by
        simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
              MaterialFamilies.isEmptyMask, emptyMaterialFamilies, hm]⟩
    | ul =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
    | tl =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
  · simp at hdmat
  · cases req with
    | auto =>
      exact Or.inr ⟨rfl, by
        simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
              MaterialFamilies.isEmptyMask, emptyMaterialFamilies, hm]⟩
    | ul =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
    | tl =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
  · simp at hdmat
  · simp at hdmat
  · simp at hdmat
  · simp at hdmat

private theorem baseRegistry_hyperfoam_selection {d : Definition}
    (hmem : d ∈ baseRegistry) (hdmat : d.materials.hyperfoam = true)
    {m : MaterialFamilies} {req : KinematicFormulation}
    (hm : m.hyperfoam = true) (hml : m.linearElastic = false)
    (hmh : m.hyperelastic = false)
    (hsel : (selectNonlinearKernel d m req).isSome = true) :
    (d.name = .c3d8 ∧ selectedKernel d m req = .c3d8FullHyperfoam) ∨
    (d.name = .c3d4 ∧ selectedKernel d m req = .tet4TL) ∨
    (d.name = .c3d8r ∧ selectedKernel d m req = .c3d8rHyperfoam) := by
  simp only [baseRegistry, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · cases req with
    | auto =>
      exact Or.inl ⟨rfl, by
        simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
              MaterialFamilies.isEmptyMask, emptyMaterialFamilies, hm, hmh]⟩
    | ul =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
    | tl =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
  · simp at hdmat
  · cases req with
    | auto =>
      exact Or.inr (Or.inr ⟨rfl, by
        simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
              MaterialFamilies.isEmptyMask, emptyMaterialFamilies, hm, hmh]⟩)
    | ul =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
    | tl =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, emptyMaterialFamilies] at hsel
  · cases req with
    | auto =>
      exact Or.inr (Or.inl ⟨rfl, by
        simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
              MaterialFamilies.isEmptyMask, MaterialFamilies.supports, hm, hml, hmh]⟩)
    | ul =>
      simp [selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, MaterialFamilies.supports,
            hm, hml, hmh] at hsel
    | tl =>
      simp [selectedKernel, selectNonlinearKernel, hasKinematicSupport,
            MaterialFamilies.isEmptyMask, MaterialFamilies.supports, hm, hml, hmh]
  · simp at hdmat
  · simp at hdmat
  · simp at hdmat

/-- 在当前注册表上，超弹声明必须选择真正的超弹内核，不能只保证内核非空。 -/
theorem prepared_hyperelastic_kernel {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare baseRegistry m a env = .ok p)
    (e : ElementDecl) (he : e ∈ m.elements) (hyper : e.material.hyperelastic = true) :
    a = .nonlinearStatic ∧
    ((bindElement baseRegistry e).nonlinearKernel = .c3d8rHyperelastic ∨
     (bindElement baseRegistry e).nonlinearKernel = .c3d8FullHyperelastic) := by
  have ok := ((prepare_ok_iff baseRegistry m a env p).mp h).2.1.2.2.1 e he
  unfold ElementSupported at ok
  rw [← resolve_according_to_declaration] at ok
  cases hr : resolveElement baseRegistry e with
  | none => simp [hr] at ok
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp only [hr] at ok
    obtain ⟨hmesh, hcap, hmat, hsel, hreq, h4⟩ := ok
    rcases hmat with ⟨_, no, _, _⟩ | ⟨hml, _, hmh, ha, supported⟩ | ⟨_, no, _, _, _⟩
    · simp [hyper] at no
    · rw [bindElement_nonlinearKernel hr]
      have hk := baseRegistry_hyperelastic_selection (resolveElement_mem hr) supported
        hyper hsel
      rcases hk with ⟨_, hk⟩ | ⟨_, hk⟩
      · exact ⟨ha, Or.inr hk⟩
      · exact ⟨ha, Or.inl hk⟩
    · simp [hyper] at no

/-- 在当前注册表上，Hyperfoam 声明必须选择 C3D4/C3D8/C3D8R 对应的内核。 -/
theorem prepared_hyperfoam_kernel {m : Model} {a : Analysis} {env : Env}
    {p : DiscreteProblem} (h : prepare baseRegistry m a env = .ok p)
    (e : ElementDecl) (he : e ∈ m.elements) (hf : e.material.hyperfoam = true) :
    a = .nonlinearStatic ∧
    ((bindElement baseRegistry e).nonlinearKernel = .tet4TL ∨
     (bindElement baseRegistry e).nonlinearKernel = .c3d8rHyperfoam ∨
     (bindElement baseRegistry e).nonlinearKernel = .c3d8FullHyperfoam) := by
  have ok := ((prepare_ok_iff baseRegistry m a env p).mp h).2.1.2.2.1 e he
  unfold ElementSupported at ok
  rw [← resolve_according_to_declaration] at ok
  cases hr : resolveElement baseRegistry e with
  | none => simp [hr] at ok
  | some t =>
    rcases t with ⟨d, pts, lg⟩
    simp only [hr] at ok
    obtain ⟨hmesh, hcap, hmat, hsel, hreq, h4⟩ := ok
    rcases hmat with ⟨_, _, no, _⟩ | ⟨_, _, no, _, _⟩ | ⟨hml, hmh, _, ha, supported⟩
    · simp [hf] at no
    · simp [hf] at no
    · rw [bindElement_nonlinearKernel hr]
      have hk := baseRegistry_hyperfoam_selection (resolveElement_mem hr) supported
        hf hml hmh hsel
      rcases hk with ⟨_, hk⟩ | ⟨_, hk⟩ | ⟨_, hk⟩
      · exact ⟨ha, Or.inr (Or.inr hk)⟩
      · exact ⟨ha, Or.inl hk⟩
      · exact ⟨ha, Or.inr (Or.inl hk)⟩

/-! ## 新增公式不改变已有模型的确定选择 -/

theorem lookup_append (r₁ r₂ : Registry) (n : Name) :
    lookup (r₁ ++ r₂) n =
      match lookup r₁ n with
      | some d => some d
      | none => lookup r₂ n := by
  induction r₁ with
  | nil => rfl
  | cons d ds ih =>
    simp only [List.cons_append, lookup]
    by_cases hx : (d.name == n) = true
    · simp only [hx, ite_true]
    · simp only [hx]
      exact ih

/-- 追加一个名字不同的定义，不改变任何名字的查找结果。 -/
theorem lookup_append_single (reg : Registry) (d : Definition) (n : Name)
    (h : d.name ≠ n) : lookup (reg ++ [d]) n = lookup reg n := by
  rw [lookup_append]
  cases lookup reg n with
  | some d' => rfl
  | none => simp [lookup, beq_false_of_ne h]

theorem resolveElement_append (reg : Registry) (d : Definition) (e : ElementDecl)
    (h : elementName e ≠ some d.name) :
    resolveElement (reg ++ [d]) e = resolveElement reg e := by
  unfold resolveElement elementName at *
  cases hid : e.identity with
  | declared name p =>
    simp only [hid] at h
    dsimp only
    have hne : d.name ≠ name := fun h' => h (congrArg some h'.symm)
    rw [lookup_append_single reg d name hne]
  | legacy topology p =>
    simp only [hid] at h
    dsimp only
    cases hd : deriveLegacy topology e.points with
    | none => rfl
    | some name =>
      simp only [hd] at h
      dsimp only
      have hne : d.name ≠ name := fun h' => h (congrArg some h'.symm)
      rw [lookup_append_single reg d name hne]

theorem elementAccepted_append (reg : Registry) (d : Definition) (a : Analysis)
    (e : ElementDecl) (h : elementName e ≠ some d.name) :
    elementAccepted (reg ++ [d]) a e = elementAccepted reg a e := by
  unfold elementAccepted
  rw [resolveElement_append reg d e h]

theorem elementRejection_append (reg : Registry) (d : Definition) (a : Analysis)
    (e : ElementDecl) (h : elementName e ≠ some d.name) :
    elementRejection (reg ++ [d]) a e = elementRejection reg a e := by
  unfold elementRejection
  rw [resolveElement_append reg d e h]

theorem elementRejections_append (reg : Registry) (d : Definition) (a : Analysis)
    (es : List ElementDecl) (h : ∀ e ∈ es, elementName e ≠ some d.name) :
    elementRejections (reg ++ [d]) a es = elementRejections reg a es := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp only [elementRejections]
    rw [elementAccepted_append reg d a e (h e List.mem_cons_self),
        elementRejection_append reg d a e (h e List.mem_cons_self),
        ih (fun e' hm => h e' (List.mem_cons_of_mem e hm))]

theorem bindElement_append (reg : Registry) (d : Definition) (e : ElementDecl)
    (h : elementName e ≠ some d.name) :
    bindElement (reg ++ [d]) e = bindElement reg e := by
  unfold bindElement
  rw [resolveElement_append reg d e h]

theorem map_bindElement_append (reg : Registry) (d : Definition) (es : List ElementDecl)
    (h : ∀ e ∈ es, elementName e ≠ some d.name) :
    es.map (bindElement (reg ++ [d])) = es.map (bindElement reg) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp only [List.map_cons]
    rw [bindElement_append reg d e (h e List.mem_cons_self),
        ih (fun e' hm => h e' (List.mem_cons_of_mem e hm))]

theorem validate_append (reg : Registry) (d : Definition) (m : Model) (a : Analysis)
    (h : ∀ e ∈ m.elements, elementName e ≠ some d.name) :
    validate (reg ++ [d]) m a = validate reg m a := by
  unfold validate
  rw [elementRejections_append reg d a m.elements h]

theorem buildPlan_append (reg : Registry) (d : Definition) (m : Model) (a : Analysis)
    (env : Env) (h : ∀ e ∈ m.elements, elementName e ≠ some d.name) :
    buildPlan (reg ++ [d]) m a env = buildPlan reg m a env := by
  unfold buildPlan
  simp only [map_bindElement_append reg d m.elements h]

/-- 新增与现有模型无关的公式（没有任何单元解析到它的名字），
    不改变已有模型的准备结果：选择、拒绝与离散问题都不变。
    无论新定义是否与已有名字重名都成立，因为查找返回第一个匹配项。 -/
theorem prepare_ignores_unrelated_formulation (reg : Registry) (d : Definition) (m : Model)
    (a : Analysis) (env : Env) (h : ∀ e ∈ m.elements, elementName e ≠ some d.name) :
    prepare (reg ++ [d]) m a env = prepare reg m a env := by
  unfold prepare
  rw [validate_append reg d m a h, buildPlan_append reg d m a env h]

end NovaFEA.Theorems
