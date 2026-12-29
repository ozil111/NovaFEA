/-
  07 阶段：用两次真实功能扩展检验整套设计。

  两次扩展都回放仓库已有变更，不新增生产功能：
  - 扩展 A（同拓扑新公式）：`547a075` 为 Hex8 拓扑新增 C3D8I 公式，
    `a105300` 为它补上残差/切线能力与大变形内核。
  - 扩展 B（新增历史量）：`b496cb7` 把 C3D8I 的历史载体从
    `C3D8FullLGState` 换成带累计总变形梯度 F̄ 的 `C3D8ILGState`。

  本文件只演练扩展 A：声明、准备、算子、状态、失败、输出、续算逐层
  列出必须修改的规格与可以复用的定理，并给出合法实例与反例。
  扩展 B 在 `Theorems/ExtensionHistory.lean`。

  契约索引见 `formal/CONTRACT_INDEX.md`。
-/
import NovaFEA.Theorems.PrepareGaps
import NovaFEA.Core.Checkpoint
import NovaFEA.Semantics.Restart

namespace NovaFEA.Theorems.Extension

open NovaFEA.Core NovaFEA.Semantics NovaFEA.Theorems

/-! ## 扩展 A 的三个注册表状态 -/

/-- `547a075` 之前的注册表：Hex8 拓扑上只有 C3D8 与 C3D8R，没有 C3D8I。 -/
def registryBeforeC3D8I : Registry :=
  baseRegistry.filter (fun d => !(d.name == .c3d8i))

/-- `547a075` 引入的 C3D8I：只有线性刚度与集中质量，没有残差/切线能力，
    也没有非线性内核。 -/
def c3d8iLinearOnly : Definition :=
  { name := .c3d8i, topology := 308, nodes := 8, canonicalPoints := 8,
    provides := { linearStiffness := true, residual := false, tangent := false,
                  lumpedMass := true, internalForce := false },
    materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
    stiffness := .c3d8i, mass := .hex8, internalForce := .none, nonlinear := .none }

/-- `a105300` 补完的 C3D8I：声明残差与切线能力，并绑定大变形内核。
    与仓库当前的 `baseRegistry` 中 C3D8I 条目一致。 -/
def c3d8iNonlinear : Definition :=
  { name := .c3d8i, topology := 308, nodes := 8, canonicalPoints := 8,
    provides := { linearStiffness := true, residual := true, tangent := true,
                  lumpedMass := true, internalForce := false },
    materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
    stiffness := .c3d8i, mass := .hex8, internalForce := .none,
    nonlinear := .c3d8iLinearElastic }

/-- 扩展后的注册表。 -/
def registryWithC3D8I : Registry := registryBeforeC3D8I ++ [c3d8iNonlinear]

/-- 显式声明 C3D8I 的单元（8 个积分点）。 -/
def c3d8iElem : ElementDecl := elem 1 1 (.declared .c3d8i 8) linearMaterial

def c3d8iModel : Model := model [c3d8iElem]

/-! ## 声明层：同拓扑新公式必须显式声明 -/

/-- 遗留推导永远推不出 C3D8I：同一 Hex8 拓扑、8 个积分点只能得到 C3D8。
    新公式不能靠遗留属性链被静默选中，必须由输入显式声明身份（P1、P6）。 -/
theorem deriveLegacy_never_yields_c3d8i (t p : Nat) :
    deriveLegacy t p ≠ some .c3d8i := by
  unfold deriveLegacy
  split
  · dsimp only
    split <;> simp
  · dsimp only
    split <;> simp
  · dsimp only
    split <;> simp
  · dsimp only
    split <;> simp
  · dsimp only
    split <;> simp
  · simp

/-- 扩展前，遗留推导在 Hex8 拓扑上只覆盖 C3D8 与 C3D8R。 -/
theorem legacy_hex8_covers_two_formulations :
    deriveLegacy 308 8 = some .c3d8 ∧ deriveLegacy 308 1 = some .c3d8r := by
  decide

/-- 扩展前的注册表里没有 C3D8I：显式声明它会被准备拒绝。 -/
theorem c3d8i_unresolved_before_extension :
    accepted (prepare registryBeforeC3D8I c3d8iModel .nonlinearStatic (readyEnv 24)) = false := by
  decide

/-- 扩展前的拒绝理由是“公式身份无法解析”，定位到该单元的输入标签。 -/
theorem c3d8i_rejected_as_unresolved :
    (elementRejection registryBeforeC3D8I .nonlinearStatic c3d8iElem).kind =
      .unresolvedFormulation ∧
    (elementRejection registryBeforeC3D8I .nonlinearStatic c3d8iElem).subject = 1 := by
  decide

/-! ## 准备层：新公式必须同时声明能力与内核 -/

/-- 扩展后的注册表仍然良构：名字唯一，声明提供的能力都绑定了内核。
    这是 `prepare_sound` 的前提，新增公式后必须重新确认。 -/
theorem registryWithC3D8I_wellFormed :
    namesUnique registryWithC3D8I = true ∧ kernelsBoundB registryWithC3D8I = true := by
  decide

/-- `547a075` 的状态：只有线性能力，非线性静力被能力检查拒绝。 -/
theorem c3d8i_linear_only_rejects_nonlinear :
    accepted (prepare (registryBeforeC3D8I ++ [c3d8iLinearOnly]) c3d8iModel
      .nonlinearStatic (readyEnv 24)) = false := by
  decide

/-- 拒绝理由是缺能力，而不是缺内核：能力检查排在材料与内核检查之前。 -/
theorem c3d8i_linear_only_reports_missing_capability :
    (elementRejection (registryBeforeC3D8I ++ [c3d8iLinearOnly]) .nonlinearStatic
      c3d8iElem).kind = .missingCapability := by
  decide

/-- 同一公式在线性静力与模态下可用：扩展没有破坏它已有能力对应的分析。 -/
theorem c3d8i_linear_only_serves_linear_and_modal :
    accepted (prepare (registryBeforeC3D8I ++ [c3d8iLinearOnly]) c3d8iModel
      .linearStatic (readyEnv 24)) = true ∧
    accepted (prepare (registryBeforeC3D8I ++ [c3d8iLinearOnly]) c3d8iModel
      .modal (readyEnv 24)) = true := by
  decide

/-- `a105300` 之后：非线性静力可用，绑定的是 C3D8I 大变形内核。 -/
theorem c3d8i_nonlinear_serves_nonlinear_static :
    accepted (prepare registryWithC3D8I c3d8iModel .nonlinearStatic (readyEnv 24)) = true ∧
    (bindElement registryWithC3D8I c3d8iElem).nonlinearKernel = .c3d8iLinearElastic := by
  decide

/-- C3D8I 的内核不实现几何切线应力来源选择：绑定如实反映这一点，
    消费者不会误以为可以切换。 -/
theorem c3d8i_has_no_geometry_stress_source :
    (bindElement registryWithC3D8I c3d8iElem).geometryStressSource = false := by
  decide

/-- 扩展没有改变显式分析的可用性：C3D8I 没有小应变内力核，显式仍被拒绝。 -/
theorem c3d8i_rejects_explicit :
    accepted (prepare registryWithC3D8I c3d8iModel .explicit (readyEnv 24)) = false := by
  decide

/-! ## 已有模型不受影响（复用 01 的扩展定理） -/

/-- 双块算例的两个单元都解析到 C3D8R，不解析到新公式的名字。 -/
theorem twoBlock_does_not_name_c3d8i :
    ∀ e ∈ twoBlockModel.elements, elementName e ≠ some .c3d8i := by
  decide

/-- 新增 C3D8I 不改变双块算例的准备结果：选择、拒绝与离散问题都不变。
    复用 01 的 `prepare_ignores_unrelated_formulation`。 -/
theorem c3d8i_extension_keeps_twoBlock :
    prepare registryWithC3D8I twoBlockModel .nonlinearStatic (readyEnv 48) =
      prepare registryBeforeC3D8I twoBlockModel .nonlinearStatic (readyEnv 48) :=
  prepare_ignores_unrelated_formulation registryBeforeC3D8I c3d8iNonlinear twoBlockModel
    .nonlinearStatic (readyEnv 48) twoBlock_does_not_name_c3d8i

/-! ## 反例：遗漏能力或内核 -/

/-- 声明残差与切线能力、但不绑定非线性内核的 C3D8I（`a105300` 漏改内核的情形）。 -/
def c3d8iDeclaredWithoutKernel : Definition :=
  { c3d8iNonlinear with nonlinear := .none }

/-- 遗漏内核的公式让注册表不再良构：`prepare_sound` 的前提失效。 -/
theorem c3d8i_without_kernel_breaks_registry :
    kernelsBoundB (registryBeforeC3D8I ++ [c3d8iDeclaredWithoutKernel]) = false := by
  decide

/-- 但准备阶段自己会拒绝它：非线性静力要求绑定非线性内核。
    C++ 在 `PrepareAnalysis.cpp` 有对应分支。 -/
theorem c3d8i_without_kernel_rejected_by_prepare :
    accepted (prepare (registryBeforeC3D8I ++ [c3d8iDeclaredWithoutKernel]) c3d8iModel
      .nonlinearStatic (readyEnv 24)) = false ∧
    (elementRejection (registryBeforeC3D8I ++ [c3d8iDeclaredWithoutKernel])
      .nonlinearStatic c3d8iElem).kind = .noNonlinearKernel := by
  decide

/-- 遗漏质量内核的 C3D8I：注册表不再良构。 -/
def c3d8iWithoutMassKernel : Definition := { c3d8iNonlinear with mass := .none }

theorem c3d8i_without_mass_kernel_breaks_registry :
    kernelsBoundB (registryBeforeC3D8I ++ [c3d8iWithoutMassKernel]) = false := by
  decide

/-- **设计缺口**：遗漏质量内核时准备阶段仍然成功。
    准备只检查公式声明的能力位，不检查该能力是否真的绑定了内核；
    绕过注册表静态检查时，C++ 的 `formulation::check` 同样只比较位掩码。
    模态分析随后会在 `MassSystem` 里遇到 `MassKernel::None`，
    只记一条告警并跳过该单元（`MassSystem.cpp` 的 `default` 分支），
    质量矩阵缺一个单元的贡献而不失败。 -/
theorem c3d8i_without_mass_kernel_passes_prepare :
    accepted (prepare (registryBeforeC3D8I ++ [c3d8iWithoutMassKernel]) c3d8iModel
      .modal (readyEnv 24)) = true ∧
    bindingKernelBound (bindElement (registryBeforeC3D8I ++ [c3d8iWithoutMassKernel])
      c3d8iElem) .lumpedMass = false := by
  decide

/-- 遗漏刚度内核同理：线性静力准备成功，绑定里没有刚度内核。
    绕过静态检查时，C++ 在 `AssemblySystem.cpp` 的 `StiffnessKernel::None` 分支抛异常，
    因此这一条不会静默出错，但失败推迟到装配阶段而不是准备阶段。 -/
theorem c3d8i_without_stiffness_kernel_passes_prepare :
    accepted (prepare (registryBeforeC3D8I ++ [{ c3d8iNonlinear with stiffness := .none }])
      c3d8iModel .linearStatic (readyEnv 24)) = true ∧
    bindingKernelBound (bindElement
      (registryBeforeC3D8I ++ [{ c3d8iNonlinear with stiffness := .none }]) c3d8iElem)
      .linearStiffness = false := by
  decide

/-! ## 状态层：公式决定历史载体 -/

/-- C3D8I 的历史载体是第三个 variant；`b496cb7` 之前复用全积分载体。
    扩展 B 检验这次替换。 -/
theorem c3d8i_history_variant_exists :
    historyKind (.incompatible 0) = .incompatible ∧
    historyKind (.full 0) = .full ∧
    historyKind (.reduced 0) = .reduced := by
  decide

/-! ## 续算层：新增公式必须更新期望的历史类型 -/

/-- 只含一个 C3D8I 单元的离散问题的恢复键：方程 0 属于节点 1 的分量 0，
    单元槽位是稳定标识 1，没有接触与 mortar 槽位。 -/
def c3d8iKeys (expected : HistoryKind) : RestoreKeys :=
  { expectedHistory := fun uid => if uid = 1 then some expected else none
    stamp := ⟨1, 2, 1, .nonlinear⟩
    uidOfEquation := fun d => if d = 0 then some ⟨1, 0⟩ else none
    elementSlots := [1]
    contactSlots := []
    faceIndexOf := fun _ _ => none
    mortarSlots := [] }

/-- 这个离散问题的检查点：单元 1 的历史是新 variant。 -/
def c3d8iCheckpoint : Checkpoint :=
  { stamp := ⟨1, 2, 1, .nonlinear⟩
    time := 0
    increment := 0
    u := [(⟨1, 0⟩, 0)]
    v := [(⟨1, 0⟩, 0)]
    a := [(⟨1, 0⟩, 0)]
    elements := [(1, .incompatible 0)]
    contact := []
    mortar := []
    control :=
      { nextDt := 0
        consecutiveFastIncrements := 0
        previousDt := 0
        previousU := []
        hasPreviousIncrement := false
        fluxSum := 0
        fluxCount := 0 } }

/-- 新公式的恢复键接受这个检查点。 -/
theorem c3d8i_checkpoint_accepted_by_new_formula :
    (checkedRestore (c3d8iKeys .incompatible) 1 c3d8iCheckpoint).toOption.isSome = true := by
  decide

/-- 沿用旧公式的恢复键（期望 `full`）会被拒绝：新增公式必须同步更新
    恢复端期望的历史类型，否则续算会拿到另一种载体的历史。
    Lean 恢复键假定调用者按公式给出 expectedHistory，尚无 C++ 文件恢复验证。 -/
theorem c3d8i_checkpoint_rejected_by_old_formula :
    (checkedRestore (c3d8iKeys .full) 1 c3d8iCheckpoint).toOption = none := by
  decide

/-- 对应静态注册表的编译期检查。保留原始 prepare 作为绕过检查的对照。 -/
def register (reg : Registry) : Option Registry :=
  if namesUnique reg && kernelsBoundB reg then some reg else none

theorem registered_prepare_sound {raw reg : Registry} {m : Model} {a : Analysis}
    {env : Env} {p : DiscreteProblem} (hr : register raw = some reg)
    (hp : prepare reg m a env = .ok p) :
    RegistryWellFormed reg ∧ EnvReady env ∧ Supported reg m a ∧
      WellFormed a p ∧ BindsModel reg m p := by
  unfold register at hr
  split at hr
  · rename_i valid
    cases hr
    exact ⟨Bool.and_eq_true_iff.mp valid, prepare_sound (Bool.and_eq_true_iff.mp valid).2 hp⟩
  · contradiction

theorem registration_checks_kernels :
    (register registryWithC3D8I).isSome = true ∧
    (register [c3d8iWithoutMassKernel]).isSome = false ∧
    (register [{ c3d8iNonlinear with stiffness := .none }]).isSome = false ∧
    (register [c3d8iDeclaredWithoutKernel]).isSome = false ∧
    (register [{ c3d8iNonlinear with provides :=
      { c3d8iNonlinear.provides with internalForce := true } }]).isSome = false := by decide

end NovaFEA.Theorems.Extension
