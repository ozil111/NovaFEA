/-
  分析能力、单元公式注册表与组合条件（第一版）。

  对应 C++：`system/element/FormulationRegistry.h`、`system/element/FormulationRegistry.cpp`。
  设计原则：P1（拓扑与公式身份分离）、P6（分析声明所需能力，公式声明所供能力）。

  简化（有意为之）：
  - 公式名字用可判定的枚举表示。`other id` 代表注册表之外的名字，包含已识别但未实现的
    C3D8H、C3D10M、壳与梁等；拒绝理由的文字不建模，只建模“拒绝”与拒绝类别。
  - C++ 在 `find` / `recognized_unsupported` 中对名字做大小写归一化，这里视为解析阶段已完成归一。
  - 能力位用五个布尔量表示，对应 `Capability` 的五个 bit；材料家族用三个布尔量表示，
    对应 `MaterialBit`。二者与 C++ 的位掩码同构。
  - 运动学公式（`KinematicFormulation`）与材料组合表对应 C++ `Definition` 的
    `ul_materials`/`tl_materials`/`default_kinematic`；选择规则与
    `formulation::nonlinear_kernel_for` 一致。
-/

namespace NovaFEA.Core

/-- 单元公式声明提供、分析流程可能要求的能力。
    对应 `formulation::Capability`（`kLinearStiffness` 等五个位）。 -/
inductive Capability
  | linearStiffness
  | residual
  | tangent
  | lumpedMass
  | internalForce
  deriving DecidableEq, Repr

/-- 全部能力位，用于把“所需能力”展开成逐位检查。 -/
def Capability.all : List Capability :=
  [.linearStiffness, .residual, .tangent, .lumpedMass, .internalForce]

/-- 能力集合，对应 C++ 的 `std::uint32_t capabilities`。 -/
structure CapabilitySet where
  linearStiffness : Bool
  residual : Bool
  tangent : Bool
  lumpedMass : Bool
  internalForce : Bool
  deriving DecidableEq, Repr

def CapabilitySet.has (s : CapabilitySet) (c : Capability) : Bool :=
  match c with
  | .linearStiffness => s.linearStiffness
  | .residual => s.residual
  | .tangent => s.tangent
  | .lumpedMass => s.lumpedMass
  | .internalForce => s.internalForce

/-- 消耗单元能力的分析流程。对应 `formulation::AnalysisKind`。 -/
inductive Analysis
  | linearStatic
  | nonlinearStatic
  | modal
  | explicit
  deriving DecidableEq, Repr

/-- 绑定到公式能力上的具体内核。对应 `formulation::StiffnessKernel` 等枚举。
    `none` 表示该能力没有内核。 -/
inductive StiffnessKernel
  | none | c3d8r | c3d8 | c3d8i | tet4 | tet10 | hex20 | c3d6
  deriving DecidableEq, Repr

inductive MassKernel
  | none | hex8 | tet4 | wedge6
  deriving DecidableEq, Repr

inductive ForceKernel
  | none | c3d8r | tet4
  deriving DecidableEq, Repr

inductive NonlinearKernel
  | none
  | c3d8rLinearElastic
  | c3d8rHyperelastic
  | c3d8rHyperfoam
  | c3d8Full
  | c3d8FullHyperelastic
  | c3d8FullHyperfoam
  | c3d8iLinearElastic
  | tet4UL
  | tet4TL
  | tet10LinearElastic
  | hex20LinearElastic
  deriving DecidableEq, Repr

/-- 大变形运动学公式请求。`auto` 表示未显式指定（缺省规则）。 -/
inductive KinematicFormulation
  | auto
  | ul
  | tl
  deriving DecidableEq, Repr

/-- 公式身份（P1）：拓扑相同可以承载不同公式。
    `c3d20r` 只出现在遗留派生路径里，注册表没有实现；
    `other id` 代表其余输入名字（未实现或未知）。 -/
inductive Name
  | c3d8 | c3d8i | c3d8r | c3d4 | c3d10 | c3d20 | c3d6
  | c3d20r
  | other (id : Nat)
  deriving DecidableEq, Repr

/-- 材料家族。对应 `formulation::MaterialBit`：
    准备阶段按材料实体上是否存在 `LinearElasticParams` /
    `ReducedPolynomialParams` / `HyperfoamParams` 判定。两种超弹势分开建模。 -/
structure MaterialFamilies where
  linearElastic : Bool
  hyperelastic : Bool
  hyperfoam : Bool
  deriving DecidableEq, Repr

/-- 空材料族掩码（不支持任何材料族）。 -/
def emptyMaterialFamilies : MaterialFamilies :=
  { linearElastic := false, hyperelastic := false, hyperfoam := false }

/-- 材料族掩码是否支持给定的单一本构材料。 -/
def MaterialFamilies.supports (mask m : MaterialFamilies) : Bool :=
  (!m.linearElastic || mask.linearElastic) &&
  (!m.hyperelastic || mask.hyperelastic) &&
  (!m.hyperfoam || mask.hyperfoam)

/-- 材料族掩码是否为空（该公式没有显式运动学组合表）。 -/
def MaterialFamilies.isEmptyMask (m : MaterialFamilies) : Bool :=
  !m.linearElastic && !m.hyperelastic && !m.hyperfoam

/-- 一个公式按运动学公式支持的材料族组合。 -/
structure KinematicSupport where
  ul : MaterialFamilies
  tl : MaterialFamilies
  deriving DecidableEq, Repr

/-- 一个公式定义。对应 `formulation::Definition`。 -/
structure Definition where
  name : Name
  /-- 拓扑 id（`Component::ElementType::type_id`），如 308 = Hex8。 -/
  topology : Nat
  nodes : Nat
  /-- 公式自身的规范积分规则（`Definition::integration_points`）。 -/
  canonicalPoints : Nat
  provides : CapabilitySet
  materials : MaterialFamilies
  stiffness : StiffnessKernel
  mass : MassKernel
  internalForce : ForceKernel
  nonlinear : NonlinearKernel
  /-- UL/TL 支持组合；两个掩码都为空表示单内核公式，拒绝显式 UL/TL。 -/
  kinematicSupport : KinematicSupport :=
    { ul := emptyMaterialFamilies, tl := emptyMaterialFamilies }
  /-- 材料同时被 UL/TL 支持时的缺省偏好；`auto` 表示按材料唯一决定。 -/
  defaultKinematic : KinematicFormulation := .auto
  deriving DecidableEq, Repr

/-- 公式注册表。对应 `formulation::kDefinitions`。 -/
abbrev Registry := List Definition

/-- 按名字查找公式，返回第一个同名定义。
    对应 `formulation::find`（`FormulationRegistry.cpp:130-136`）。 -/
def lookup : Registry → Name → Option Definition
  | [], _ => none
  | d :: ds, n => if d.name == n then some d else lookup ds n

/-- 积分点数归一化：`npts > 0 ? npts : 1`。
    对应 `derive_legacy` 与 `integration_rule_compatible` 内部的同一归一化。 -/
def normalizePoints (points : Nat) : Nat :=
  if points > 0 then points else 1

/-- 由拓扑与积分点数推导公式名字（遗留输入的兼容路径）。
    对应 `formulation::derive_legacy`（`FormulationRegistry.cpp:168-230`）。
    不可表示的组合返回 `none`；C++ 在这些分支上同样拒绝，
    其中 Hexa20 + 8 点会给出名字 `C3D20R` 但仍拒绝，这里统一为 `none`。 -/
def deriveLegacy (topology : Nat) (points : Nat) : Option Name :=
  let n := normalizePoints points
  match topology with
  | 308 => some (if n > 1 then .c3d8 else .c3d8r)
  | 304 => if n == 1 then some .c3d4 else none
  | 310 => if n == 4 then some .c3d10 else none
  | 320 => if n == 27 then some .c3d20 else none
  | 306 => if n == 2 then some .c3d6 else none
  | _ => none

/-- 声明的积分规则是否与公式实现的规则相容。
    对应 `formulation::integration_rule_compatible`（`FormulationRegistry.cpp:242-258`）。 -/
def integrationRuleCompatible (d : Definition) (points : Nat) : Bool :=
  points > 0 && (points == d.canonicalPoints ||
    ((d.name == .c3d8 || d.name == .c3d8i) && points == 2))

/-- 分析流程要求的能力。对应 `formulation::required_capabilities`。 -/
def requires (a : Analysis) (c : Capability) : Bool :=
  match a, c with
  | .linearStatic, .linearStiffness => true
  | .nonlinearStatic, .residual => true
  | .nonlinearStatic, .tangent => true
  | .modal, .linearStiffness => true
  | .modal, .lumpedMass => true
  | .explicit, .lumpedMass => true
  | .explicit, .internalForce => true
  | _, _ => false

/-- 公式是否提供分析要求的全部能力。
    对应 `check` 中 `required & ~capabilities != kNone` 的判断。 -/
def capabilitiesOk (d : Definition) (a : Analysis) : Bool :=
  Capability.all.all (fun c => !(requires a c) || d.provides.has c)

/-- 除非线性静力外，其余分析都要求线弹性材料。
    对应 `required_materials` 与 `check` 中 `(have & required) == 0` 的判断。 -/
def requiresLinearMaterial : Analysis → Bool
  | .nonlinearStatic => false
  | _ => true

/-- 公式与材料家族、分析的相容性。
    对应 `formulation::check` 的材料部分（`FormulationRegistry.cpp:306-345`）。
    密度不声明本构，两套本构同时存在时拒绝。 -/
def materialOk (d : Definition) (a : Analysis) (m : MaterialFamilies) : Bool :=
  if m.linearElastic then
    !m.hyperelastic && !m.hyperfoam && d.materials.linearElastic
  else if m.hyperelastic then
    !m.hyperfoam && !requiresLinearMaterial a && d.materials.hyperelastic
  else
    m.hyperfoam && !requiresLinearMaterial a && d.materials.hyperfoam

/-- 公式是否维护显式 UL/TL 支持组合。 -/
def hasKinematicSupport (d : Definition) : Bool :=
  !d.kinematicSupport.ul.isEmptyMask || !d.kinematicSupport.tl.isEmptyMask

/-- 为已绑定的材料与运动学请求选择具体非线性内核与解析出的运动学公式。
    对应 C++ `formulation::nonlinear_kernel_for`：
    - 无运动学组合表的公式只接受 `auto`，沿用其单一内核（C3D8R/C3D8 超弹仍按材料选内核）；
    - C3D4 在线弹性下支持 UL（缺省）和显式 UL，在 Hyperfoam 下支持 TL（缺省）和显式 TL；
      显式请求不在支持组合中时返回 `none`，不回退到默认值。 -/
def selectNonlinearKernel (d : Definition) (m : MaterialFamilies)
    (req : KinematicFormulation) : Option (KinematicFormulation × NonlinearKernel) :=
  if !hasKinematicSupport d then
    match req with
    | .auto =>
        if d.nonlinear == .c3d8rLinearElastic && m.hyperelastic then
          some (.auto, .c3d8rHyperelastic)
        else if d.nonlinear == .c3d8rLinearElastic && m.hyperfoam then
          some (.auto, .c3d8rHyperfoam)
        else if d.nonlinear == .c3d8Full && m.hyperelastic then
          some (.auto, .c3d8FullHyperelastic)
        else if d.nonlinear == .c3d8Full && m.hyperfoam then
          some (.auto, .c3d8FullHyperfoam)
        else some (.auto, d.nonlinear)
    | _ => none
  else
    let ulOk := m.supports d.kinematicSupport.ul
    let tlOk := m.supports d.kinematicSupport.tl
    match req with
    | .auto =>
        if ulOk && tlOk then
          match d.defaultKinematic with
          | .ul => some (.ul, .tet4UL)
          | .tl => some (.tl, .tet4TL)
          | .auto => none
        else if ulOk then some (.ul, .tet4UL)
        else if tlOk then some (.tl, .tet4TL)
        else none
    | .ul => if ulOk then some (.ul, .tet4UL) else none
    | .tl => if tlOk then some (.tl, .tet4TL) else none

/-- 解析出的非线性内核；选择失败时为 `none`。 -/
def selectedKernel (d : Definition) (m : MaterialFamilies)
    (req : KinematicFormulation) : NonlinearKernel :=
  match selectNonlinearKernel d m req with
  | some (_, k) => k
  | none => .none

/-- 显式 UL/TL 只允许用于非线性静力（NLGEOM）；`auto` 对所有分析保持旧行为。 -/
def kinematicRequestAllowed (a : Analysis) (req : KinematicFormulation) : Bool :=
  (req == .auto) || (a == .nonlinearStatic)

/-- 该非线性内核是否实现几何切线应力来源选择。
    对应 `formulation::supports_geometry_stress_source`。 -/
def supportsGeometryStressSource : NonlinearKernel → Bool
  | .c3d8rLinearElastic | .c3d8Full | .hex20LinearElastic => true
  | _ => false

/-- 公式为某项能力绑定的内核是否非空。注册表自身的一致性条件：
    声明提供的能力必须真的有内核。准备阶段只对非线性内核显式复查（见 `elementCheck`），
    其余能力依赖这条表级不变量。 -/
def kernelBound (d : Definition) (c : Capability) : Bool :=
  match c with
  | .linearStiffness => d.stiffness != .none
  | .residual => d.nonlinear != .none
  | .tangent => d.nonlinear != .none
  | .lumpedMass => d.mass != .none
  | .internalForce => d.internalForce != .none

/-- 注册表中的名字两两不同（按注册顺序逐项检查）。 -/
def namesUnique : Registry → Bool
  | [] => true
  | d :: ds => !(ds.any (fun d' => d'.name == d.name)) && namesUnique ds

/-- 注册表里每个定义声明提供的能力都绑定了内核（逐项布尔检查，便于对具体表做判定）。 -/
def kernelsBoundB (reg : Registry) : Bool :=
  reg.all (fun d => Capability.all.all (fun c => !(d.provides.has c) || kernelBound d c))

/-- 注册表良构：名字唯一，且声明提供的能力都绑定了内核。 -/
def RegistryWellFormed (reg : Registry) : Prop :=
  namesUnique reg = true ∧ kernelsBoundB reg = true

/-- `Capability.all` 上的 `all` 覆盖每一个能力位。 -/
theorem all_capability {p : Capability → Bool} (h : Capability.all.all p = true)
    (c : Capability) : p c = true :=
  List.all_eq_true.mp h c (by cases c <;> decide)

theorem kernelsBoundB_iff (reg : Registry) :
    kernelsBoundB reg = true ↔
      ∀ d ∈ reg, ∀ c, d.provides.has c = true → kernelBound d c = true := by
  constructor
  · intro h d hd c hc
    have hd' : Capability.all.all (fun c => !(d.provides.has c) || kernelBound d c) = true :=
      List.all_eq_true.mp h d hd
    have hc' : (!(d.provides.has c) || kernelBound d c) = true := all_capability hd' c
    simp [hc] at hc'
    exact hc'
  · intro h
    rw [kernelsBoundB, List.all_eq_true]
    intro d hd
    rw [List.all_eq_true]
    intro c _
    by_cases hc : d.provides.has c = true
    · simp [hc, h d hd c hc]
    · have hcf : d.provides.has c = false := Bool.eq_false_iff.mpr hc
      simp [hcf]

/-- 仓库当前的公式表，逐条对应 `FormulationRegistry.cpp:29-85` 的 `kDefinitions`。 -/
def baseRegistry : Registry :=
  [ { name := .c3d8, topology := 308, nodes := 8, canonicalPoints := 8,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := true, internalForce := false },
      materials := { linearElastic := true, hyperelastic := true, hyperfoam := true },
      stiffness := .c3d8, mass := .hex8, internalForce := .none, nonlinear := .c3d8Full },
    { name := .c3d8i, topology := 308, nodes := 8, canonicalPoints := 8,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := true, internalForce := false },
      materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
      stiffness := .c3d8i, mass := .hex8, internalForce := .none,
      nonlinear := .c3d8iLinearElastic },
    { name := .c3d8r, topology := 308, nodes := 8, canonicalPoints := 1,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := true, internalForce := true },
      materials := { linearElastic := true, hyperelastic := true, hyperfoam := true },
      stiffness := .c3d8r, mass := .hex8, internalForce := .c3d8r,
      nonlinear := .c3d8rLinearElastic },
    { name := .c3d4, topology := 304, nodes := 4, canonicalPoints := 1,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := true, internalForce := true },
      materials := { linearElastic := true, hyperelastic := false, hyperfoam := true },
      stiffness := .tet4, mass := .tet4, internalForce := .tet4,
      nonlinear := .tet4UL,
      kinematicSupport :=
        { ul := { linearElastic := true, hyperelastic := false, hyperfoam := false },
          tl := { linearElastic := false, hyperelastic := false, hyperfoam := true } },
      defaultKinematic := .auto },
    { name := .c3d10, topology := 310, nodes := 10, canonicalPoints := 4,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := false, internalForce := false },
      materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
      stiffness := .tet10, mass := .none, internalForce := .none,
      nonlinear := .tet10LinearElastic },
    { name := .c3d20, topology := 320, nodes := 20, canonicalPoints := 27,
      provides := { linearStiffness := true, residual := true, tangent := true,
                    lumpedMass := false, internalForce := false },
      materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
      stiffness := .hex20, mass := .none, internalForce := .none,
      nonlinear := .hex20LinearElastic },
    { name := .c3d6, topology := 306, nodes := 6, canonicalPoints := 2,
      provides := { linearStiffness := true, residual := false, tangent := false,
                    lumpedMass := true, internalForce := false },
      materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
      stiffness := .c3d6, mass := .wedge6, internalForce := .none, nonlinear := .none } ]

/-! ## 注册表自身的性质 -/

/-- 当前公式表的名字两两不同。 -/
theorem baseRegistry_namesUnique : namesUnique baseRegistry = true := by decide

/-- 当前公式表里，声明提供的能力都绑定了内核。 -/
theorem baseRegistry_kernelsBoundB : kernelsBoundB baseRegistry = true := by decide

theorem baseRegistry_kernels_bound :
    ∀ d ∈ baseRegistry, ∀ c, d.provides.has c = true → kernelBound d c = true :=
  (kernelsBoundB_iff baseRegistry).mp baseRegistry_kernelsBoundB

/-- 当前公式表是良构的。 -/
theorem baseRegistry_wellFormed : RegistryWellFormed baseRegistry :=
  ⟨baseRegistry_namesUnique, baseRegistry_kernelsBoundB⟩

/-! ## 查找与名字唯一性 -/

/-- 成员关系的两种情形。 -/
theorem mem_cons_cases {α : Type} {a b : α} {l : List α} (h : a ∈ b :: l) :
    a = b ∨ a ∈ l := by
  cases h with
  | head => exact Or.inl rfl
  | tail _ h' => exact Or.inr h'

/-- 列表中存在满足谓词的元素时，`any` 为真。 -/
theorem any_of_mem {α : Type} (p : α → Bool) {l : List α} {x : α}
    (h : x ∈ l) (hp : p x = true) : l.any p = true := by
  rw [List.any_eq_true]
  exact ⟨x, h, hp⟩

/-- 查到的定义一定在注册表里，且名字与请求一致。 -/
theorem lookup_mem {reg : Registry} {n : Name} {d : Definition}
    (h : lookup reg n = some d) : d ∈ reg ∧ d.name = n := by
  induction reg with
  | nil => cases h
  | cons x xs ih =>
    simp only [lookup] at h
    by_cases hx : (x.name == n) = true
    · simp only [hx] at h
      cases h
      exact ⟨List.mem_cons_self, beq_iff_eq.mp hx⟩
    · simp only [hx] at h
      obtain ⟨hm, hn⟩ := ih h
      exact ⟨List.mem_cons_of_mem x hm, hn⟩

/-- 名字唯一时，注册表中唯一同名的定义就是查到的定义。
    这条性质说明公式选择是确定的：同一个名字不会随注册顺序选出不同定义。 -/
theorem lookup_of_mem {reg : Registry} {n : Name} {d : Definition}
    (huniq : namesUnique reg = true) (hmem : d ∈ reg) (hname : d.name = n) :
    lookup reg n = some d := by
  induction reg with
  | nil => nomatch hmem
  | cons x xs ih =>
    simp only [namesUnique, Bool.and_eq_true, Bool.not_eq_true'] at huniq
    obtain ⟨hno, huniq'⟩ := huniq
    simp only [lookup]
    by_cases hx : (x.name == n) = true
    · have hxn : x.name = n := beq_iff_eq.mp hx
      simp only [hx, ite_true]
      rcases mem_cons_cases hmem with hdx | hm
      · rw [hdx]
      · have hdx : d.name = x.name := hname.trans hxn.symm
        have hdn : (d.name == x.name) = true := by simp [hdx]
        have hany : xs.any (fun d' => d'.name == x.name) = true := any_of_mem _ hm hdn
        rw [hany] at hno
        nomatch hno
    · simp only [hx]
      rcases mem_cons_cases hmem with hdx | hm
      · have h1 : (d.name == n) = true := by simp [hname]
        rw [hdx] at h1
        exact absurd h1 hx
      · exact ih huniq' hm

end NovaFEA.Core
