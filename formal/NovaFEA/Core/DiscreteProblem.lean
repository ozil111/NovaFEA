/-
  离散问题（Discrete Problem）：程序实际在解什么。

  对应 C++：`prepare::SolvePlan`（`system/prepare/PrepareAnalysis.h:137-173`）及其绑定，
  加上物化后的自由度映射、接触/Tie 集合与约束行。

  本文件只描述“一份离散问题由什么组成、什么叫做合法”，不描述准备过程。
  准备过程在 `Semantics/Prepare.lean`；模型范围的独立规格在 `Core/Support.lean`。
-/
import NovaFEA.Core.Model

namespace NovaFEA.Core

/-- 一个单元的离散绑定。对应 `prepare::ElementBinding`。 -/
structure ElementBinding where
  eid : Nat
  uid : Nat
  definition : Definition
  points : Nat
  derivedLegacy : Bool
  source : Nat
  material : MaterialFamilies
  nonlinearKernel : NonlinearKernel
  stiffnessKernel : StiffnessKernel
  massKernel : MassKernel
  forceKernel : ForceKernel
  geometryStressSource : Bool
  deriving DecidableEq, Repr

/-- 一个接触定义的离散绑定。对应 `SolvePlan` 中 tie / general / mortar 的条目。 -/
structure ContactBinding where
  cid : Nat
  family : ContactFamily
  elimination : Bool
  deriving DecidableEq, Repr

/-- 非线性静力的增量推进规则。对应 `prepare::IncrementControl`。 -/
structure IncrementControl where
  endTime : Scalar
  initialDt : Scalar
  minDt : Scalar
  maxDt : Scalar
  direct : Bool
  deriving DecidableEq, Repr

/-- 平衡迭代收敛判据。对应 `prepare::ConvergenceControl`。 -/
structure ConvergenceControl where
  declared : Bool
  residualRatio : Scalar
  correctionRatio : Scalar
  initialAvgFlux : Scalar
  userAvgFlux : Scalar
  fluxEpsilon : Scalar
  zeroFluxResidual : Scalar
  zeroFluxCorrection : Scalar
  linearResidualRatio : Scalar
  deriving DecidableEq, Repr

/-- 增量初值外推规则。对应 `prepare::ExtrapolationControl`。
    `declared` 记录模型是否声明了外推；C++ 用默认值 0.1 且不校验，模型据此区分。 -/
structure ExtrapolationControl where
  declared : Bool
  enabled : Bool
  minIncrementRatio : Scalar
  deriving DecidableEq, Repr

/-- 非线性静力在准备阶段确定的分析控制。对应 `prepare::NonlinearStaticControl`。 -/
structure NonlinearStaticControl where
  increment : IncrementControl
  convergence : ConvergenceControl
  extrapolation : ExtrapolationControl
  outputTimes : List Scalar
  deriving DecidableEq, Repr

/-- 分析能实际应用的约束家族。对应 `prepare::ConstraintSupport`。 -/
structure ConstraintSupport where
  tie : Bool
  generalContact : Bool
  mortarContact : Bool
  deriving DecidableEq, Repr

/-- 离散问题：未知量、公式与材料绑定、约束与接触规则、分析控制。 -/
structure DiscreteProblem where
  analysis : Analysis
  /-- 分析要求的能力集合（`SolvePlan::required_capabilities`）。 -/
  required : CapabilitySet
  elements : List ElementBinding
  support : ConstraintSupport
  contacts : List ContactBinding
  spcCount : Nat
  /-- 声明的节点载荷数（`SolvePlan::nodal_loads.count`）。 -/
  nodalLoadCount : Nat
  /-- 实际产生绑定的节点载荷数（`nodal_load_bindings.size()`）。 -/
  nodalLoadBindings : Nat
  pressureCount : Nat
  baseAccelerationCount : Nat
  /-- 物化后的自由度总数。 -/
  dofCount : Nat
  /-- SPC 约束标记的长度。 -/
  spcBindingSize : Nat
  tieRowCount : Nat
  gapRowCount : Nat
  nonlinearStatic : NonlinearStaticControl
  /-- 该计划是否绑定了非线性静力控制（`SolvePlan::nonlinear_static_bound`）。 -/
  nonlinearStaticBound : Bool
  deriving DecidableEq, Repr

/-! ## 绑定的构造 -/

/-- 单元声明解析时使用的公式名字：显式身份取声明的名字，遗留身份取推导出的名字。 -/
def elementName (e : ElementDecl) : Option Name :=
  match e.identity with
  | .declared name _ => some name
  | .legacy topology _ => deriveLegacy topology e.points

/-- 解析单元的公式身份。
    对应 `formulation::resolve_element`：显式身份按名字查注册表；
    遗留身份先由拓扑与积分点数推导名字，再查注册表。返回公式、声明的积分点数与是否遗留推导。 -/
def resolveElement (reg : Registry) (e : ElementDecl) :
    Option (Definition × Nat × Bool) :=
  match e.identity with
  | .declared name _ => (lookup reg name).map (fun d => (d, e.points, false))
  | .legacy topology _ =>
      match deriveLegacy topology e.points with
      | none => none
      | some name => (lookup reg name).map (fun d => (d, e.points, true))

/-- 未解析单元的占位定义。只让绑定构造保持全函数；
    已接受的离散问题里不会出现它（`ElementBindingWellFormed` 会排除它）。 -/
def unboundDefinition : Definition :=
  { name := .other 0, topology := 0, nodes := 0, canonicalPoints := 0,
    provides := { linearStiffness := false, residual := false, tangent := false,
                  lumpedMass := false, internalForce := false },
    materials := { linearElastic := false, hyperelastic := false, hyperfoam := false },
    stiffness := .none, mass := .none, internalForce := .none, nonlinear := .none }

/-- 一个单元声明产生的绑定。准备阶段逐项检查通过后，这些绑定进入离散问题；
    装配与各 runner 只消费它们，不再从积分点数或模型声明重新推导（P6）。 -/
def bindElement (reg : Registry) (e : ElementDecl) : ElementBinding :=
  match resolveElement reg e with
  | some (d, pts, legacy) =>
      let kernel := selectedKernel d e.material e.kinematic
      { eid := e.eid, uid := e.uid, definition := d, points := pts,
        derivedLegacy := legacy, source := e.source, material := e.material,
        nonlinearKernel := kernel,
        stiffnessKernel := d.stiffness, massKernel := d.mass,
        forceKernel := d.internalForce,
        geometryStressSource := supportsGeometryStressSource kernel }
  | none =>
      { eid := e.eid, uid := e.uid, definition := unboundDefinition, points := e.points,
        derivedLegacy := e.isLegacy, source := e.source, material := e.material,
        nonlinearKernel := .none, stiffnessKernel := .none, massKernel := .none,
        forceKernel := .none, geometryStressSource := false }

/-- 一个接触声明产生的绑定；没有家族组件的接触不产生绑定（准备阶段已拒绝）。 -/
def contactBindingOf (c : ContactDecl) : Option ContactBinding :=
  c.family.map (fun f => { cid := c.cid, family := f, elimination := c.elimination })

/-- 在绑定列表中按实体身份查找，返回第一个匹配项。
    对应 `SolvePlan::element_index` 的查找（`PrepareAnalysis.h:169-172`）。 -/
def findBindingIn : List ElementBinding → Nat → Option ElementBinding
  | [], _ => none
  | b :: bs, eid => if b.eid == eid then some b else findBindingIn bs eid

/-- 消费者按实体身份查找绑定。对应 `SolvePlan::binding(entt::entity)`。 -/
def findBinding (p : DiscreteProblem) (eid : Nat) : Option ElementBinding :=
  findBindingIn p.elements eid

/-- 绑定列表中的实体身份两两不同。 -/
def eidsUnique : List ElementBinding → Bool
  | [] => true
  | b :: bs => !(bs.any (fun b' => b'.eid == b.eid)) && eidsUnique bs

/-- 模型元素声明的实体身份两两不同（`entt::entity` 在求解进程内唯一）。 -/
def declEidsUnique : List ElementDecl → Bool
  | [] => true
  | e :: es => !(es.any (fun e' => e'.eid == e.eid)) && declEidsUnique es

/-! ## 分析控制 -/

/-- C++ 的默认控制：总时长 1.0、初始增量 0.1、最小增量 1e-5（模型单位 1e-5）。 -/
def defaultEndTime : Scalar := ⟨100000, true⟩
def defaultInitialDt : Scalar := ⟨10000, true⟩
def defaultMinDt : Scalar := ⟨1, true⟩

/-- 没有分析实体时沿用默认控制（`bind_nonlinear_static_control` 的早退分支）。 -/
def controlDecl (m : Model) : AnalysisDecl :=
  if m.analysis.present then m.analysis else noAnalysis

def resolveEndTime (d : AnalysisDecl) : Scalar := d.endTime.getD defaultEndTime
def resolveInitialDt (d : AnalysisDecl) : Scalar := d.initialDt.getD defaultInitialDt
def resolveMinDt (d : AnalysisDecl) : Scalar := d.minDt.getD defaultMinDt
/-- 最大增量缺省时取总时长（`inc.max_dt = inc.endtime`）。 -/
def resolveMaxDt (d : AnalysisDecl) : Scalar := d.maxDt.getD (resolveEndTime d)

/-- 初始增量的归一化：缺省或超过总时长时取总时长，再受最大增量约束。
    对应 `PrepareAnalysis.cpp:180-186`：
    `if (initial_dt <= 0.0 || initial_dt > endtime) initial_dt = endtime;`
    `if (max_dt > 0.0) initial_dt = min(initial_dt, max_dt);` -/
def normalizedInitialDt (d : AnalysisDecl) : Scalar :=
  let e := resolveEndTime d
  let mx := resolveMaxDt d
  let i := resolveInitialDt d
  let i' := if i.value ≤ 0 ∨ e.value < i.value then e else i
  if 0 < mx.value then (if mx.value < i'.value then mx else i') else i'

/-- 未声明收敛判据时的占位（求解器沿用内置判据，模型不建模这些缺省数值）。 -/
def zeroScalar : Scalar := ⟨0, true⟩

def undeclaredConvergence : ConvergenceControl :=
  { declared := false, residualRatio := zeroScalar, correctionRatio := zeroScalar,
    initialAvgFlux := zeroScalar, userAvgFlux := zeroScalar, fluxEpsilon := zeroScalar,
    zeroFluxResidual := zeroScalar, zeroFluxCorrection := zeroScalar,
    linearResidualRatio := zeroScalar }

/-- 声明产生的收敛判据绑定。 -/
def convergenceOf (d : AnalysisDecl) : ConvergenceControl :=
  match d.convergence with
  | none => undeclaredConvergence
  | some c =>
      { declared := true, residualRatio := c.residualRatio,
        correctionRatio := c.correctionRatio, initialAvgFlux := c.initialAvgFlux,
        userAvgFlux := c.userAvgFlux, fluxEpsilon := c.fluxEpsilon,
        zeroFluxResidual := c.zeroFluxResidual,
        zeroFluxCorrection := c.zeroFluxCorrection,
        linearResidualRatio := c.linearResidualRatio }

/-- 声明产生的外推规则绑定。 -/
def extrapolationOf (d : AnalysisDecl) : ExtrapolationControl :=
  match d.extrapolation with
  | none => { declared := false, enabled := false, minIncrementRatio := zeroScalar }
  | some x =>
      { declared := true, enabled := x.enabled,
        minIncrementRatio := x.minIncrementRatio }

/-- 模型声明产生的非线性静力控制。 -/
def controlOf (m : Model) : NonlinearStaticControl :=
  let d := controlDecl m
  { increment :=
      { endTime := resolveEndTime d
        initialDt := normalizedInitialDt d
        minDt := resolveMinDt d
        maxDt := resolveMaxDt d
        direct := d.direct }
    convergence := convergenceOf d
    extrapolation := extrapolationOf d
    outputTimes := d.outputTimes.getD [] }

/-! ## 分析要求与约束支持 -/

/-- 分析要求的能力集合（`SolvePlan::required_capabilities` 的内容）。 -/
def capabilitySetOf (a : Analysis) : CapabilitySet :=
  { linearStiffness := requires a .linearStiffness
    residual := requires a .residual
    tangent := requires a .tangent
    lumpedMass := requires a .lumpedMass
    internalForce := requires a .internalForce }

/-- 分析能否应用某个约束家族。
    对应 `PrepareAnalysis.cpp:501-506`：tie 对显式以外的分析可用，
    一般接触只对非线性静力与显式可用，mortar 接触只对非线性静力可用。 -/
def ContactFamilySupported (a : Analysis) : ContactFamily → Bool
  | .tie => a != .explicit
  | .general => a == .nonlinearStatic || a == .explicit
  | .mortar => a == .nonlinearStatic

/-- 分析声明的约束支持（`SolvePlan::support`）。 -/
def analysisSupport (a : Analysis) : ConstraintSupport :=
  { tie := ContactFamilySupported a .tie
    generalContact := ContactFamilySupported a .general
    mortarContact := ContactFamilySupported a .mortar }

/-- 显式分析能兑现的 SPC：齐次且约束了平动自由度。
    对应 `PrepareAnalysis.cpp:611-638`。 -/
def SpcSupportedExplicit (s : SpcDecl) : Bool :=
  s.value.finite && decide (s.value.value = 0) && s.constrainsTranslational

/-! ## 离散问题合法的规格 -/

/-- 一个材料只能选择一个本构家族（线弹 / ReducedPolynomial / Hyperfoam）。密度独立于本构。 -/
def MaterialSupported (d : Definition) (a : Analysis) (m : MaterialFamilies) : Prop :=
  (m.linearElastic = true ∧ m.hyperelastic = false ∧ m.hyperfoam = false ∧
    d.materials.linearElastic = true) ∨
  (m.linearElastic = false ∧ m.hyperelastic = true ∧ m.hyperfoam = false ∧
    a = .nonlinearStatic ∧ d.materials.hyperelastic = true) ∨
  (m.linearElastic = false ∧ m.hyperelastic = false ∧ m.hyperfoam = true ∧
    a = .nonlinearStatic ∧ d.materials.hyperfoam = true)

/-- 绑定是否为某项能力提供了内核。 -/
def bindingKernelBound (b : ElementBinding) (c : Capability) : Bool :=
  match c with
  | .linearStiffness => b.stiffnessKernel != .none
  | .residual => b.nonlinearKernel != .none
  | .tangent => b.nonlinearKernel != .none
  | .lumpedMass => b.massKernel != .none
  | .internalForce => b.forceKernel != .none

/-- 一个内核是否可由某个请求在给定公式与材料下被选择（绑定与选择的相容性）。 -/
def KernelSelectable (d : Definition) (m : MaterialFamilies)
    (k : NonlinearKernel) : Prop :=
  ∃ req sel, selectNonlinearKernel d m req = some sel ∧ sel.2 = k

/-- 一个单元绑定满足分析的静态前提：
    积分规则与公式相容；分析要求的每项能力都由公式提供且绑定了内核；
    材料与公式、分析相容；非线性静力必须绑定非线性内核；绑定内核可被该公式与材料选择。 -/
def ElementBindingWellFormed (a : Analysis) (b : ElementBinding) : Prop :=
  integrationRuleCompatible b.definition b.points = true ∧
  (∀ c, requires a c = true → b.definition.provides.has c = true ∧ bindingKernelBound b c = true) ∧
  MaterialSupported b.definition a b.material ∧
  (a = .nonlinearStatic → b.nonlinearKernel ≠ .none) ∧
  KernelSelectable b.definition b.material b.nonlinearKernel

/-- 声明的收敛判据是否合法（`PrepareAnalysis.cpp:201-229`）。 -/
def ConvergenceValid (c : ConvergenceControl) : Prop :=
  c.residualRatio.positiveFinite = true ∧
  c.correctionRatio.positiveFinite = true ∧
  c.initialAvgFlux.positiveFinite = true ∧
  c.userAvgFlux.finiteOk = true ∧
  c.fluxEpsilon.nonNegativeFinite = true ∧
  c.zeroFluxResidual.nonNegativeFinite = true ∧
  c.zeroFluxCorrection.positiveFinite = true ∧
  c.linearResidualRatio.nonNegativeFinite = true

/-- 非线性静力控制的合法性：增量参数为正的有限数、最小不超过最大、
    初始增量不超过总时长与最大增量；声明的收敛判据与外推比例合法；输出时刻为正的有限数。 -/
def ControlWellFormed (ctl : NonlinearStaticControl) : Prop :=
  ctl.increment.endTime.positiveFinite = true ∧
  ctl.increment.initialDt.positiveFinite = true ∧
  ctl.increment.minDt.positiveFinite = true ∧
  ctl.increment.maxDt.positiveFinite = true ∧
  decide (ctl.increment.minDt.value ≤ ctl.increment.maxDt.value) = true ∧
  decide (ctl.increment.initialDt.value ≤ ctl.increment.endTime.value) = true ∧
  decide (ctl.increment.initialDt.value ≤ ctl.increment.maxDt.value) = true ∧
  (ctl.convergence.declared = false ∨ ConvergenceValid ctl.convergence) ∧
  (ctl.extrapolation.declared = false ∨
    ctl.extrapolation.minIncrementRatio.nonNegativeFinite = true) ∧
  (∀ t ∈ ctl.outputTimes, t.positiveFinite = true)

/-- 离散问题合法：分析与所需能力一致；至少有一个单元绑定；每个绑定满足分析前提；
    约束支持与分析一致；绑定的接触家族都被分析支持；非线性静力的控制已绑定且合法；
    SPC 绑定与自由度编号同尺寸。 -/
def WellFormed (a : Analysis) (p : DiscreteProblem) : Prop :=
  p.analysis = a ∧
  p.required = capabilitySetOf a ∧
  p.elements ≠ [] ∧
  (∀ b ∈ p.elements, ElementBindingWellFormed a b) ∧
  p.support = analysisSupport a ∧
  (∀ c ∈ p.contacts, ContactFamilySupported a c.family = true) ∧
  (a = .nonlinearStatic → p.nonlinearStaticBound = true ∧ ControlWellFormed p.nonlinearStatic) ∧
  p.spcBindingSize = p.dofCount

/-- 离散问题如实绑定模型声明：单元绑定逐个来自模型元素，接触绑定来自声明的家族，
    载荷与约束的计数来自声明。 -/
def BindsModel (reg : Registry) (m : Model) (p : DiscreteProblem) : Prop :=
  p.elements = m.elements.map (bindElement reg) ∧
  p.contacts = m.contacts.filterMap contactBindingOf ∧
  p.spcCount = m.spcs.length ∧
  p.nodalLoadCount = m.nodalLoads.length ∧
  p.nodalLoadBindings = (m.nodalLoads.map (fun l => if l.translational then l.targetCount else 0)).sum ∧
  p.pressureCount = m.pressures.length ∧
  p.baseAccelerationCount = m.baseAccelerations ∧
  p.nonlinearStatic = controlOf m

end NovaFEA.Core
