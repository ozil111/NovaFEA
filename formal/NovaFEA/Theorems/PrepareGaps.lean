/-
  准备阶段的边界算例、反例与设计缺口。

  对应 C++：`system/prepare/PrepareAnalysis.cpp`、`system/element/FormulationRegistry.cpp`、
  `system/load/LoadSystem.cpp`、`system/parser_abaqus/AbaqusParser.cpp`。

  每条定理要么是一个合法实例，要么是一个能区分好坏设计的反例。
  修订前的设计缺口集中在本文件后半部分，
  并在 `formal/README.md` 中逐条说明影响与取舍。
-/
import NovaFEA.Theorems.Prepare

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 算例构造 -/

def linearMaterial : MaterialFamilies := { linearElastic := true, hyperelastic := false, hyperfoam := false }
def hyperMaterial : MaterialFamilies := { linearElastic := false, hyperelastic := true, hyperfoam := false }
/-- 材料实体同时带 `LinearElasticParams` 与 `ReducedPolynomialParams`。
    修订前的 Abaqus 输入里 `*DENSITY` 会创建 `LinearElasticParams`（`AbaqusParser.cpp:635`），
    因此“`*DENSITY` + `*HYPERELASTIC`”的材料在准备阶段就是这种情形。 -/
def dualMaterial : MaterialFamilies := { linearElastic := true, hyperelastic := true, hyperfoam := false }
def noMaterial : MaterialFamilies := { linearElastic := false, hyperelastic := false, hyperfoam := false }
def hyperfoamMaterial : MaterialFamilies := { linearElastic := false, hyperelastic := false, hyperfoam := true }

/-- 当前注册表中的 C3D4 定义（用于独立核对运动学选择规则）。 -/
def c3d4Def : Definition :=
  { name := .c3d4, topology := 304, nodes := 4, canonicalPoints := 1,
    provides := { linearStiffness := true, residual := true, tangent := true,
                  lumpedMass := true, internalForce := true },
    materials := { linearElastic := true, hyperelastic := false, hyperfoam := true },
    stiffness := .tet4, mass := .tet4, internalForce := .tet4,
    nonlinear := .tet4UL,
    kinematicSupport :=
      { ul := { linearElastic := true, hyperelastic := false, hyperfoam := false },
        tl := { linearElastic := false, hyperelastic := false, hyperfoam := true } },
    defaultKinematic := .auto }

def elem (eid uid : Nat) (identity : Identity) (material : MaterialFamilies) : ElementDecl :=
  let topology := match identity with
    | .legacy t _ => t
    | .declared .c3d10 _ => 310
    | .declared .c3d20 _ => 320
    | .declared .c3d6 _ => 306
    | .declared .c3d4 _ => 304
    | .declared (.other 7) _ => 999
    | _ => 308
  { eid := eid, uid := uid, identity := identity, material := material,
    kinematic := .auto, source := 0,
    meshTopology := topology, nodeCount := if topology = 999 then 4 else topology - 300 }

/-- 带显式运动学公式请求的单元声明。 -/
def elemK (eid uid : Nat) (identity : Identity) (material : MaterialFamilies)
    (kinematic : KinematicFormulation) : ElementDecl :=
  { elem eid uid identity material with kinematic := kinematic }

def model (elements : List ElementDecl) : Model :=
  { parseErrors := 0, elements := elements, contacts := [], spcs := [], nodalLoads := [],
    pressures := [], baseAccelerations := 0, analysis := noAnalysis, output := noOutput }

def c3d8rElem : ElementDecl := elem 1 1 (.declared .c3d8r 1) linearMaterial
def c3d4HyperfoamElem : ElementDecl := elem 1 1 (.declared .c3d4 1) hyperfoamMaterial

def planOf (m : Model) (a : Analysis) (env : Env) : DiscreteProblem :=
  buildPlan baseRegistry m a env

/-- 双块算例的分析声明：`*STATIC` + NLGEOM，总时长 1.0、初始增量 0.1（模型单位 1e-5）。 -/
def twoBlockAnalysis : AnalysisDecl :=
  { present := true
    endTime := some ⟨100000, true⟩
    initialDt := some ⟨10000, true⟩
    minDt := none
    maxDt := none
    direct := false
    convergence := none
    extrapolation := none
    outputTimes := none
    eigenCount := none }

/-- 双块拉伸算例（`test_case/implicit/contact/tie_tension_two_block_nlgeom.jsonc`）的声明：
    两个没有显式公式身份的 Hex8 单元（属性链给出 1 个积分点）、线弹性材料、
    一个罚函数 Tie、一个齐次 SPC、一个节点载荷，以及 `*STATIC` + NLGEOM 的时间控制。 -/
def twoBlockModel : Model :=
  { parseErrors := 0
    elements := [ elem 1 1 (.legacy 308 (some 1)) linearMaterial,
                  elem 2 2 (.legacy 308 (some 1)) linearMaterial ]
    contacts := [{ cid := 1, family := some .tie, elimination := false }]
    spcs := [{ bid := 1, value := ⟨0, true⟩, constrainsTranslational := true }]
    nodalLoads := [{ lid := 1, targetCount := 4, translational := true }]
    pressures := []
    baseAccelerations := 0
    analysis := twoBlockAnalysis
    output := noOutput }

/-! ## 合法实例：正常入口跟踪到的双块算例 -/

/-- 双块算例在非线性静力下准备成功。 -/
theorem twoBlock_prepared :
    accepted (prepare baseRegistry twoBlockModel .nonlinearStatic (readyEnv 48)) = true := by
  decide

/-- 两个单元都被绑定到 C3D8R，身份来自遗留推导。
    与 `--explain` 报告的 `C3D8R`、`tie (penalty)` 一致。 -/
theorem twoBlock_binds_c3d8r_from_legacy :
    (bindElement baseRegistry (elem 1 1 (.legacy 308 (some 1)) linearMaterial)).definition.name =
      .c3d8r ∧
    (bindElement baseRegistry (elem 1 1 (.legacy 308 (some 1)) linearMaterial)).derivedLegacy =
      true := by
  decide

/-- 准备后的离散问题：`--explain` 能看到的那些绑定。 -/
theorem twoBlock_plan_bindings :
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).elements.length = 2 ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).support.tie = true ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).contacts.length = 1 ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).spcCount = 1 ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).nodalLoadBindings = 4 ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).nonlinearStaticBound = true ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).dofCount = 48 ∧
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).spcBindingSize = 48 := by
  decide

/-- 初始增量按声明保留（0.1 不超过总时长 1.0，也不超过最大增量）。 -/
theorem twoBlock_initial_increment_kept :
    (planOf twoBlockModel .nonlinearStatic (readyEnv 48)).nonlinearStatic.increment.initialDt =
      ⟨10000, true⟩ := by
  decide

/-! ## 同一拓扑的不同公式（P1） -/

/-- 同一 Hex8 拓扑承载不同公式：声明 1 点得到 C3D8R，声明 8 点得到 C3D8。 -/
theorem hex8_topology_backs_two_formulations :
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8r 1) linearMaterial)).definition.name =
      .c3d8r ∧
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8 8) linearMaterial)).definition.name =
      .c3d8 ∧
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8r 1) linearMaterial)).definition.topology =
      (bindElement baseRegistry (elem 1 1 (.declared .c3d8 8) linearMaterial)).definition.topology := by
  decide

/-- 遗留输入按积分点数推导公式：同一拓扑、同一分析，1 点与 8 点得到不同公式。 -/
theorem hex8_legacy_points_select_formulation :
    (bindElement baseRegistry (elem 1 1 (.legacy 308 (some 1)) linearMaterial)).definition.name =
      .c3d8r ∧
    (bindElement baseRegistry (elem 1 1 (.legacy 308 (some 8)) linearMaterial)).definition.name =
      .c3d8 := by
  decide

/-- 公式身份与积分规则必须一致：C3D8 声明 1 点被拒绝。 -/
theorem hex8_c3d8_with_one_point_rejected :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 1) linearMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-- C3D8R 声明 8 点同样被拒绝。 -/
theorem hex8_c3d8r_with_eight_points_rejected :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8r 8) linearMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-! ## 缺能力却被请求的分析（P6） -/

/-- 缺质量却请求模态：C3D10 没有质量核，被拒绝。 -/
theorem modal_rejects_formulation_without_mass :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d10 4) linearMaterial])
      .modal (readyEnv 24)) = false := by
  decide

/-- 同一公式在线性静力下可用，说明拒绝来自缺质量而不是公式本身。 -/
theorem linear_static_accepts_c3d10 :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d10 4) linearMaterial])
      .linearStatic (readyEnv 24)) = true := by
  decide

/-- 有质量与刚度的公式可以用于模态。 -/
theorem modal_accepts_c3d8r :
    accepted (prepare baseRegistry (model [c3d8rElem]) .modal (readyEnv 24)) = true := by
  decide

/-- C3D10 首版大变形内核提供残差与切线：隐式非线性不再被拒绝。
    对应 `FormulationRegistry.cpp` 中 `NonlinearKernel::Tet10LinearElastic`
    与 `tests/prepare/prepare_analysis_test.cpp` 的 `RejectsAnalysisWithoutRequiredCapability`。 -/
theorem nonlinear_accepts_c3d10 :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d10 4) linearMaterial])
      .nonlinearStatic (readyEnv 24)) = true := by
  decide

/-- C3D20 大变形内核提供残差与切线：隐式非线性不再被拒绝。
    对应 `FormulationRegistry.cpp` 中 `NonlinearKernel::Hex20LinearElastic`。
    缺切线仍被拒绝的实例见 `nonlinear_rejects_c3d6`。 -/
theorem nonlinear_accepts_c3d20 :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d20 27) linearMaterial])
      .nonlinearStatic (readyEnv 24)) = true := by
  decide

/-- C3D6 只有刚度与质量，同样不能用于非线性静力。 -/
theorem nonlinear_rejects_c3d6 :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d6 2) linearMaterial])
      .nonlinearStatic (readyEnv 24)) = false := by
  decide

/-- 有残差与切线的公式可以用于非线性静力。 -/
theorem nonlinear_accepts_c3d8r :
    accepted (prepare baseRegistry (model [c3d8rElem]) .nonlinearStatic (readyEnv 24)) = true := by
  decide

/-- 缺内力核却请求显式：C3D8 没有小应变内力核，被拒绝；C3D8R 有。 -/
theorem explicit_rejects_formulation_without_internal_force :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 8) linearMaterial])
      .explicit (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (model [c3d8rElem]) .explicit (readyEnv 24)) = true := by
  decide

/-! ## 约束家族与指定位移 -/

def spcModel (value : Scalar) (translational : Bool) : Model :=
  { (model [c3d8rElem]) with
    spcs := [{ bid := 1, value := value, constrainsTranslational := translational }] }

/-- 显式分析只能兑现齐次 SPC：非零指定位移被拒绝。 -/
theorem explicit_rejects_nonzero_spc :
    accepted (prepare baseRegistry (spcModel ⟨5, true⟩ true) .explicit (readyEnv 24)) = false := by
  decide

/-- 不含平动分量的约束在显式分析下会被静默忽略，因此被拒绝。 -/
theorem explicit_rejects_spc_without_translational_dof :
    accepted (prepare baseRegistry (spcModel ⟨0, true⟩ false) .explicit (readyEnv 24)) = false := by
  decide

/-- 齐次且约束平动自由度的 SPC 在显式分析下可用；隐式分析不受这项限制。 -/
theorem explicit_accepts_homogeneous_spc :
    accepted (prepare baseRegistry (spcModel ⟨0, true⟩ true) .explicit (readyEnv 24)) = true ∧
    accepted (prepare baseRegistry (spcModel ⟨5, true⟩ true) .nonlinearStatic (readyEnv 24)) = true := by
  decide

def contactModel (family : Option ContactFamily) : Model :=
  { (model [c3d8rElem]) with contacts := [{ cid := 1, family := family, elimination := false }] }

/-- mortar 接触只有非线性静力能应用：模态下被拒绝。 -/
theorem modal_rejects_mortar_contact :
    accepted (prepare baseRegistry (contactModel (some .mortar)) .modal (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (contactModel (some .mortar)) .nonlinearStatic (readyEnv 24)) =
      true := by
  decide

/-- 没有家族组件的接触定义没有可装配的贡献，被拒绝。 -/
theorem contact_without_family_rejected :
    accepted (prepare baseRegistry (contactModel none) .nonlinearStatic (readyEnv 24)) = false := by
  decide

/-! ## 拒绝的其它入口 -/

/-- 空模型被拒绝。 -/
theorem empty_model_rejected :
    accepted (prepare baseRegistry (model []) .linearStatic (readyEnv 0)) = false := by decide

/-- 解析阶段留下的 Error 诊断在准备阶段仍然拒绝，即使单元本身合法。 -/
theorem parse_error_rejected :
    accepted (prepare baseRegistry
      { (model [c3d8rElem]) with parseErrors := 1 } .linearStatic (readyEnv 24)) = false := by
  decide

/-- 拓扑数据不可用时立即拒绝。 -/
theorem topology_unavailable_rejected :
    accepted (prepare baseRegistry (model [c3d8rElem]) .linearStatic
      { (readyEnv 24) with topology := false }) = false := by
  decide

/-- 物化失败（自由度映射或接触预处理）时不产生离散问题。 -/
theorem materialization_failure_rejected :
    accepted (prepare baseRegistry (model [c3d8rElem]) .linearStatic
      { (readyEnv 24) with materialized := false }) = false := by
  decide

/-- 材料绑定不会回退：单元没有解析出材料实体时被拒绝，而不是沿用默认材料。 -/
theorem unbound_material_rejected :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8r 1) noMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-- 未实现的公式名字按名字拒绝，不会替换成相邻公式。 -/
theorem unknown_formulation_rejected :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared (.other 42) 1) linearMaterial])
      .linearStatic (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d20r 8) linearMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-! ## 缺绑定却回退推导 -/

/-- 遗留单元没有可用属性时，积分点数回退为 1，公式因此被推导为 C3D8R（减缩积分）。
    声明缺失没有被拒绝，而是静默选定了减缩积分。
    对照 `hex8_c3d8_with_one_point_rejected`：显式声明 C3D8 + 1 点会被拒绝。 -/
theorem legacy_without_property_falls_back_to_reduced_integration :
    (bindElement baseRegistry (elem 1 1 (.legacy 308 none) linearMaterial)).points = 1 ∧
    (bindElement baseRegistry (elem 1 1 (.legacy 308 none) linearMaterial)).definition.name =
      .c3d8r ∧
    accepted (prepare baseRegistry (model [elem 1 1 (.legacy 308 none) linearMaterial])
      .linearStatic (readyEnv 24)) = true := by
  decide

/-- 遗留单元的积分点数不可表示时仍然拒绝（例如 Tetra4 声明 8 点）。 -/
theorem legacy_unrepresentable_rule_rejected :
    accepted (prepare baseRegistry (model [elem 1 1 (.legacy 304 (some 8)) linearMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-! ## 设计缺口一：材料家族歧义 -/

/-- 只声明超弹的材料在 C3D8 上被接受并绑定 C3D8 超弹内核（线性静力仍拒绝）。 -/
theorem hyperelastic_only_material_accepted_on_c3d8 :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 8) hyperMaterial])
      .nonlinearStatic (readyEnv 24)) = true ∧
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8 8) hyperMaterial)).nonlinearKernel =
      .c3d8FullHyperelastic := by
  decide

/-- 线性静力不接受只声明超弹的材料。 -/
theorem hyperelastic_only_material_rejected_on_c3d8_linear_static :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 8) hyperMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-- Hyperfoam 在 C3D8 非线性静力下被接受并绑定 C3D8 Hyperfoam 内核。 -/
theorem hyperfoam_material_accepted_on_c3d8 :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d8 8) hyperfoamMaterial]) .nonlinearStatic
      (readyEnv 24)) = true ∧
    (bindElement baseRegistry
      (elem 1 1 (.declared .c3d8 8) hyperfoamMaterial)).nonlinearKernel =
      .c3d8FullHyperfoam := by
  decide

/-- Hyperfoam 只允许在 C3D4 + 非线性静力下使用。 -/
theorem hyperfoam_material_accepted_on_c3d4 :
    accepted (prepare baseRegistry (model [c3d4HyperfoamElem])
      .nonlinearStatic (readyEnv 12)) = true := by
  decide

/-- C3D8R 首版接入 Hyperfoam：非线性静力准备接受并绑定独立 C3D8RHyperfoam 内核。 -/
theorem hyperfoam_material_accepted_on_c3d8r :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d8r 1) hyperfoamMaterial]) .nonlinearStatic
      (readyEnv 24)) = true := by
  decide

theorem hyperfoam_material_binds_c3d8r_hyperfoam_kernel :
    (bindElement baseRegistry
      (elem 1 1 (.declared .c3d8r 1) hyperfoamMaterial)).nonlinearKernel =
      .c3d8rHyperfoam := by
  decide

/-- C3D4 不实现 ReducedPolynomial，防止“C3D4 意外放行 Reduced Polynomial”。 -/
theorem reduced_polynomial_material_rejected_on_c3d4 :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d4 1) hyperMaterial]) .nonlinearStatic
      (readyEnv 12)) = false := by
  decide

/-- 线性静力不接受 Hyperfoam。 -/
theorem hyperfoam_material_rejected_on_c3d4_linear_static :
    accepted (prepare baseRegistry (model [c3d4HyperfoamElem]) .linearStatic
      (readyEnv 12)) = false := by
  decide

/-- Hyperfoam 绑定到独立的 tet4TL 内核。 -/
theorem hyperfoam_material_binds_tet4_tl_kernel :
    (bindElement baseRegistry c3d4HyperfoamElem).nonlinearKernel = .tet4TL := by
  decide

/-! ## 运动学公式选择：C3D4 的 UL/TL 组合与拒绝 -/

/-- C3D4 + 线弹性缺省（Auto）沿用旧行为：绑定 UL 算子。 -/
theorem c3d4_linear_default_binds_ul :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d4 1) linearMaterial]) .nonlinearStatic
      (readyEnv 12)) = true ∧
    (bindElement baseRegistry
      (elem 1 1 (.declared .c3d4 1) linearMaterial)).nonlinearKernel = .tet4UL := by
  decide

/-- C3D4 + 线弹性显式 UL 与缺省绑定同一算子。 -/
theorem c3d4_linear_explicit_ul_binds_ul :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) linearMaterial .ul]) .nonlinearStatic
      (readyEnv 12)) = true ∧
    (bindElement baseRegistry
      (elemK 1 1 (.declared .c3d4 1) linearMaterial .ul)).nonlinearKernel = .tet4UL := by
  decide

/-- C3D4 + 线弹性显式 TL 不在支持组合中：准备拒绝，不回退到默认 UL。 -/
theorem c3d4_linear_explicit_tl_rejected :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) linearMaterial .tl]) .nonlinearStatic
      (readyEnv 12)) = false := by
  decide

/-- C3D4 + Hyperfoam 缺省（Auto）沿用旧行为：绑定 TL 算子。 -/
theorem c3d4_hyperfoam_default_binds_tl :
    accepted (prepare baseRegistry (model [c3d4HyperfoamElem]) .nonlinearStatic
      (readyEnv 12)) = true ∧
    (bindElement baseRegistry c3d4HyperfoamElem).nonlinearKernel = .tet4TL := by
  decide

/-- C3D4 + Hyperfoam 显式 TL 与缺省绑定同一算子。 -/
theorem c3d4_hyperfoam_explicit_tl_binds_tl :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) hyperfoamMaterial .tl]) .nonlinearStatic
      (readyEnv 12)) = true ∧
    (bindElement baseRegistry
      (elemK 1 1 (.declared .c3d4 1) hyperfoamMaterial .tl)).nonlinearKernel = .tet4TL := by
  decide

/-- C3D4 + Hyperfoam 显式 UL 不在支持组合中：准备拒绝，不回退到默认 TL。 -/
theorem c3d4_hyperfoam_explicit_ul_rejected :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) hyperfoamMaterial .ul]) .nonlinearStatic
      (readyEnv 12)) = false := by
  decide

/-- 显式运动学请求只用于 NLGEOM；线性静力显式 UL/TL 被拒绝，缺省保持旧行为。 -/
theorem c3d4_explicit_kinematic_rejected_outside_nonlinear :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) linearMaterial .ul]) .linearStatic
      (readyEnv 12)) = false ∧
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d4 1) linearMaterial .tl]) .linearStatic
      (readyEnv 12)) = false ∧
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d4 1) linearMaterial]) .linearStatic
      (readyEnv 12)) = true := by
  decide

/-- 其他单元不支持显式 UL/TL 请求，必须拒绝而不是静默忽略。 -/
theorem c3d8r_explicit_kinematic_rejected :
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d8r 1) linearMaterial .ul]) .nonlinearStatic
      (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry
      (model [elemK 1 1 (.declared .c3d8r 1) linearMaterial .tl]) .nonlinearStatic
      (readyEnv 24)) = false := by
  decide

/-- 显式请求不会被缺省规则覆盖：选择结果中的运动学与请求一致。 -/
theorem explicit_kinematic_request_not_overridden :
    selectNonlinearKernel c3d4Def
      { linearElastic := false, hyperelastic := false, hyperfoam := true } .tl =
        some (.tl, .tet4TL) ∧
    selectNonlinearKernel c3d4Def
      { linearElastic := true, hyperelastic := false, hyperfoam := false } .ul =
        some (.ul, .tet4UL) ∧
    lookup baseRegistry .c3d4 = some c3d4Def := by
  decide

/-- 同一材料可被多个 property 引用：两个单元共享线弹性材料，各自缺省/显式 UL 都接受。 -/
theorem shared_material_per_element_kinematic :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d4 1) linearMaterial,
              elemK 2 2 (.declared .c3d4 1) linearMaterial .ul]) .nonlinearStatic
      (readyEnv 24)) = true := by
  decide

/-- 同一材料下，一个单元显式不支持的运动学请求会使整个准备失败。 -/
theorem shared_material_unsupported_request_rejected :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared .c3d4 1) linearMaterial,
              elemK 2 2 (.declared .c3d4 1) linearMaterial .tl]) .nonlinearStatic
      (readyEnv 24)) = false := by
  decide

/-- 旧检查只在没有线弹性时检查超弹，导致同一材料随公式选择不同本构。 -/
def oldMaterialCheck (d : Definition) (m : MaterialFamilies) : Bool :=
  (m.linearElastic || m.hyperelastic) &&
  (!m.hyperelastic || m.linearElastic || d.materials.hyperelastic) &&
  (!m.linearElastic || d.materials.linearElastic)

theorem dual_material_rejected :
    oldMaterialCheck (bindElement baseRegistry c3d8rElem).definition dualMaterial = true ∧
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 8) dualMaterial])
      .nonlinearStatic (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8r 1) dualMaterial])
      .nonlinearStatic (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8r 1) hyperMaterial])
      .nonlinearStatic (readyEnv 24)) = true := by
  decide

/-- 同一份歧义材料在 C3D8 上同样绑定超弹内核（材料冲突仍由准备阶段拒绝）。 -/
theorem dual_material_binds_hyperelastic_kernel_on_c3d8 :
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8 8) dualMaterial)).nonlinearKernel =
      .c3d8FullHyperelastic := by
  decide

/-- 同一份歧义材料在 C3D8R 上却绑定超弹内核：内核选择依赖公式而不是材料声明。 -/
theorem dual_material_binds_hyperelastic_kernel_on_c3d8r :
    (bindElement baseRegistry (elem 1 1 (.declared .c3d8r 1) dualMaterial)).nonlinearKernel =
      .c3d8rHyperelastic := by
  decide

/-! ## 设计缺口二：声明的节点载荷被静默丢弃 -/

def unboundLoadModel : Model :=
  { (model [c3d8rElem]) with nodalLoads := [{ lid := 1, targetCount := 0, translational := true }] }

/-- 没有目标的载荷必须拒绝。 -/
theorem prepare_rejects_unbound_nodal_load :
    accepted (prepare baseRegistry unboundLoadModel .linearStatic (readyEnv 24)) = false := by
  decide

/-- 绕过检查直接调用 buildPlan 的旧反例：可读说明会报告 1 个载荷，实际绑定 0 个。 -/
theorem unbound_nodal_load_counted_but_not_bound :
    (planOf unboundLoadModel .linearStatic (readyEnv 24)).nodalLoadCount = 1 ∧
    (planOf unboundLoadModel .linearStatic (readyEnv 24)).nodalLoadBindings = 0 := by
  decide

theorem unsupported_acceleration_rejected :
    accepted (prepare baseRegistry { twoBlockModel with baseAccelerations := 1 }
      .nonlinearStatic (readyEnv 48)) = false := by decide

theorem wrong_mesh_rejected :
    accepted (prepare baseRegistry (model [{ c3d8rElem with meshTopology := 304 }])
      .linearStatic (readyEnv 24)) = false ∧
    accepted (prepare baseRegistry (model [{ c3d8rElem with nodeCount := 7 }])
      .linearStatic (readyEnv 24)) = false := by decide

/-! ## 设计缺口三：声明的积分规则被静默替换 -/

/-- 修订前 C3D8 声明 27 个积分点被接受（实现只要求不少于 2 点），
    但内核实际使用 2×2×2 规则。 -/
theorem c3d8_rejects_unimplemented_integration_rule :
    accepted (prepare baseRegistry (model [elem 1 1 (.declared .c3d8 27) linearMaterial])
      .linearStatic (readyEnv 24)) = false := by
  decide

/-- 27 点不是 C3D8 声明过的任何一种积分规则。 -/
theorem c3d8_27_points_is_not_a_declared_rule :
    ¬ IntegrationRuleDeclared
        (bindElement baseRegistry (elem 1 1 (.declared .c3d8 27) linearMaterial)).definition 27 := by
  unfold IntegrationRuleDeclared
  decide

/-! ## 设计缺口四：非有限的分析参数只在非线性静力下被拒绝 -/

def infiniteEndTimeAnalysis : AnalysisDecl :=
  { present := true
    endTime := some ⟨100000, false⟩
    initialDt := none
    minDt := none
    maxDt := none
    direct := false
    convergence := none
    extrapolation := none
    outputTimes := none
    eigenCount := none }

def infiniteEndTimeModel : Model :=
  { (model [c3d8rElem]) with analysis := infiniteEndTimeAnalysis }

/-- 修订前线性静力只检查正值。现在非有限的总时长被拒绝。 -/
theorem infinite_end_time_rejected_by_linear_static :
    accepted (prepare baseRegistry infiniteEndTimeModel .linearStatic (readyEnv 24)) = false := by
  decide

/-- 同一份声明在非线性静力下被拒绝：那条路径检查有限性。 -/
theorem infinite_end_time_rejected_by_nonlinear_static :
    accepted (prepare baseRegistry infiniteEndTimeModel .nonlinearStatic (readyEnv 24)) = false := by
  decide

/-! ## 注册表扩展：无关公式与重名冲突 -/

def unrelatedFormula : Definition :=
  { name := .other 7, topology := 999, nodes := 4, canonicalPoints := 1,
    provides := { linearStiffness := true, residual := false, tangent := false,
                  lumpedMass := false, internalForce := false },
    materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
    stiffness := .tet4, mass := .none, internalForce := .none, nonlinear := .none }

/-- 新增与现有模型无关的公式不改变双块算例的准备结果（`prepare_ignores_unrelated_formulation` 的实例）。 -/
theorem unrelated_formula_keeps_existing_choice :
    prepare (baseRegistry ++ [unrelatedFormula]) twoBlockModel .nonlinearStatic (readyEnv 48) =
      prepare baseRegistry twoBlockModel .nonlinearStatic (readyEnv 48) := by
  apply prepare_ignores_unrelated_formulation
  intro e he
  simp only [twoBlockModel, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · decide
  · decide

/-- 新公式使原本被拒绝的模型变得可用：这是扩展点而不是冲突。 -/
theorem new_formula_enables_previously_rejected_model :
    accepted (prepare baseRegistry
      (model [elem 1 1 (.declared (.other 7) 1) linearMaterial]) .linearStatic (readyEnv 24)) =
        false ∧
    accepted (prepare (baseRegistry ++ [unrelatedFormula])
      (model [elem 1 1 (.declared (.other 7) 1) linearMaterial]) .linearStatic (readyEnv 24)) =
        true := by
  decide

/-- 与已有公式重名、但能力不同的定义。 -/
def duplicateC3D8R : Definition :=
  { name := .c3d8r, topology := 308, nodes := 8, canonicalPoints := 1,
    provides := { linearStiffness := false, residual := false, tangent := false,
                  lumpedMass := false, internalForce := false },
    materials := { linearElastic := true, hyperelastic := false, hyperfoam := false },
    stiffness := .none, mass := .none, internalForce := .none, nonlinear := .none }

/-- 重名冲突：同一个模型的结果取决于注册顺序，`find` 返回第一个匹配项，
    此处故意绕过唯一性要求，生产注册表用编译期断言排除重名。 -/
theorem duplicate_name_depends_on_registration_order :
    accepted (prepare (duplicateC3D8R :: baseRegistry) (model [c3d8rElem]) .linearStatic
      (readyEnv 24)) = false ∧
    accepted (prepare (baseRegistry ++ [duplicateC3D8R]) (model [c3d8rElem]) .linearStatic
      (readyEnv 24)) = true := by
  decide

/-- 当前公式表满足名字唯一性，因此现有模型的选择是确定的。 -/
theorem base_registry_selection_is_deterministic :
    namesUnique baseRegistry = true := baseRegistry_namesUnique

/-- 旧策略从输入重新推导，能掩盖结果输出所需的计划绑定已丢失。 -/
theorem missing_binding_must_not_rederive :
    let p := { planOf twoBlockModel .nonlinearStatic (readyEnv 48) with elements := [] }
    let e := elem 1 1 (.legacy 308 (some 1)) linearMaterial
    consumerBinding (some p) e.eid = none ∧
    ((findBinding p e.eid).getD (bindElement baseRegistry e)).definition.name = .c3d8r := by
  decide

theorem invalid_output_interval_rejected :
    let m := { twoBlockModel with output := { present := true, interval := some ⟨1, false⟩ } }
    accepted (prepare baseRegistry m .nonlinearStatic (readyEnv 48)) = false := by decide

theorem alias_and_rotational_load :
    let m := model [elem 1 1 (.declared .c3d8i 2) linearMaterial]
    accepted (prepare baseRegistry m .linearStatic (readyEnv 24)) = true ∧
    accepted (prepare baseRegistry { m with nodalLoads :=
      [{ lid := 1, targetCount := 4, translational := false }] }
      .linearStatic (readyEnv 24)) = false := by decide

/-- 只去掉切线，保留残差与非空内核，排除由其它条件触发的拒绝。 -/
theorem tangent_alone_is_required :
    let d := (bindElement baseRegistry c3d8rElem).definition
    let broken := { d with provides := { d.provides with tangent := false } }
    let m := model [c3d8rElem]
    accepted (prepare [d] m .nonlinearStatic (readyEnv 24)) = true ∧
    validate [broken] m .nonlinearStatic = [{ kind := .missingCapability, subject := 1 }] := by
  decide

end NovaFEA.Theorems
