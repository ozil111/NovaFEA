/-
  准备（Prepare）：把模型声明落实为离散问题，并拒绝不相容的组合。

  对应 C++：`system/prepare/PrepareAnalysis.cpp` 的 `prepare()`（315-814 行）。
  设计原则：P6（分析声明所需，公式声明所供；准备阶段拒绝不相容组合并定位输入对象）。

  分支顺序与 C++ 一致：解析阶段的 Error 诊断先提升为准备阶段的拒绝；
  拓扑不可用时立即返回；随后逐单元解析与检查、接触家族、指定位移、载荷绑定、
  分析与输出参数；全部通过后才物化离散问题。
  物化失败（自由度映射或接触/Tie 预处理）同样是拒绝，不产生离散问题。

  简化：
  - 分析与输出参数的校验在模型里由布尔检查合并为一次拒绝，
    C++ 逐项列出失败的参数名；接受与拒绝的判定相同，条目粒度不建模。
  - 拒绝项的 `subject` 用输入对象的编号表示：单元用 `ElementUid`，
    接触用 `ctid`，指定位移用 `bid`，载荷用 `LoadID`。
-/
import NovaFEA.Core.DiscreteProblem

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 拒绝类别。 -/
inductive RejectionKind
  | parseError
  | topologyUnavailable
  | unresolvedFormulation
  | meshRuleMismatch
  | unboundNodalLoad
  | unsupportedAcceleration
  | missingCapability
  | materialRejected
  | kinematicRejected
  | noNonlinearKernel
  | contactFamilyUnsupported
  | contactWithoutFamily
  | explicitSpcRejected
  | pressureBindingFailed
  | emptyModel
  | invalidAnalysisParameter
  | materializationFailed
  deriving DecidableEq, Repr

/-- 一条拒绝：`kind` 说明缺什么能力或违反哪条规则，`subject` 定位输入对象。 -/
structure Rejection where
  kind : RejectionKind
  subject : Nat
  deriving DecidableEq, Repr

/-- 条件成立时产生一条拒绝。 -/
def rejectIf (cond : Bool) (r : Rejection) : List Rejection :=
  if cond then [r] else []

/-! ## 逐单元解析与检查 -/

/-- 一个单元是否通过全部静态检查。
    对应 `PrepareAnalysis.cpp:367-490` 的循环体：解析公式身份 → 积分规则相容 →
    能力检查 → 材料检查 → 非线性静力必须有非线性内核。 -/
def meshOk (e : ElementDecl) (d : Definition) (pts : Nat) : Bool :=
  e.meshTopology == d.topology && e.nodeCount == d.nodes && integrationRuleCompatible d pts

def elementAccepted (reg : Registry) (a : Analysis) (e : ElementDecl) : Bool :=
  match resolveElement reg e with
  | none => false
  | some (d, pts, _) =>
      meshOk e d pts && capabilitiesOk d a && materialOk d a e.material &&
      (selectNonlinearKernel d e.material e.kinematic).isSome &&
      kinematicRequestAllowed a e.kinematic &&
      !(a == .nonlinearStatic &&
        selectedKernel d e.material e.kinematic == .none)

/-- 单元被拒绝时报告的第一条原因。
    对应 C++ 中依次 `continue` 的分支；`subject` 是输入标签 `ElementUid`。 -/
def elementRejection (reg : Registry) (a : Analysis) (e : ElementDecl) : Rejection :=
  match resolveElement reg e with
  | none => { kind := .unresolvedFormulation, subject := e.uid }
  | some (d, pts, _) =>
      if !meshOk e d pts then
        { kind := .meshRuleMismatch, subject := e.uid }
      else if !capabilitiesOk d a then
        { kind := .missingCapability, subject := e.uid }
      else if !materialOk d a e.material then
        { kind := .materialRejected, subject := e.uid }
      else if !((selectNonlinearKernel d e.material e.kinematic).isSome &&
                kinematicRequestAllowed a e.kinematic) then
        { kind := .kinematicRejected, subject := e.uid }
      else
        { kind := .noNonlinearKernel, subject := e.uid }

/-- 逐单元收集拒绝（全部失败单元各一条，与 C++ 的错误累积一致）。 -/
def elementRejections (reg : Registry) (a : Analysis) : List ElementDecl → List Rejection
  | [] => []
  | e :: es =>
      (if elementAccepted reg a e then [] else [elementRejection reg a e])
        ++ elementRejections reg a es

/-! ## 接触、指定位移与载荷 -/

/-- 一个接触定义的拒绝项。
    对应 `PrepareAnalysis.cpp:527-557`：没有家族组件的接触没有可装配的贡献，直接拒绝。 -/
def contactHeadRejections (a : Analysis) (c : ContactDecl) : List Rejection :=
  match c.family with
  | none => [{ kind := .contactWithoutFamily, subject := c.cid }]
  | some f =>
      if ContactFamilySupported a f then []
      else [{ kind := .contactFamilyUnsupported, subject := c.cid }]

/-- 逐个接触定义收集拒绝。 -/
def contactRejections (a : Analysis) : List ContactDecl → List Rejection
  | [] => []
  | c :: cs => contactHeadRejections a c ++ contactRejections a cs

/-- 一个指定位移声明的拒绝项。
    对应 `PrepareAnalysis.cpp:611-638`：显式分析只能兑现齐次 SPC，
    非零指定位移与不含平动分量的约束都会被静默忽略，因此在准备阶段拒绝。 -/
def spcHeadRejections (a : Analysis) (s : SpcDecl) : List Rejection :=
  rejectIf (a == .explicit && !(SpcSupportedExplicit s))
    { kind := .explicitSpcRejected, subject := s.bid }

/-- 逐个指定位移声明收集拒绝。 -/
def spcRejections (a : Analysis) : List SpcDecl → List Rejection
  | [] => []
  | s :: ss => spcHeadRejections a s ++ spcRejections a ss

/-- 面压力绑定失败的声明。对应 `PrepareAnalysis.cpp:595-601`。 -/
def pressureRejections : List PressureDecl → List Rejection
  | [] => []
  | p :: ps =>
      (rejectIf (!p.binds) { kind := .pressureBindingFailed, subject := p.lid })
        ++ pressureRejections ps

/-! ## 解析诊断、空模型与参数 -/

/-- 解析阶段留下的 Error 诊断提升为准备阶段的拒绝。
    对应 `report_parse_errors`（`PrepareAnalysis.cpp:70-109`）。 -/
def parseRejections (m : Model) : List Rejection :=
  if m.parseErrors > 0 then [{ kind := .parseError, subject := 0 }] else []

def convergenceOk (c : ConvergenceDecl) : Bool :=
  c.residualRatio.positiveFinite && c.correctionRatio.positiveFinite &&
  c.initialAvgFlux.positiveFinite && c.userAvgFlux.finite &&
  c.fluxEpsilon.nonNegativeFinite && c.zeroFluxResidual.nonNegativeFinite &&
  c.zeroFluxCorrection.positiveFinite && c.linearResidualRatio.nonNegativeFinite

def paramsOk (m : Model) (a : Analysis) : Bool :=
  let d := m.analysis
  (!m.output.present || m.output.interval.all Scalar.positiveFinite) &&
  (!d.present ||
    (d.endTime.all Scalar.positiveFinite && d.initialDt.all Scalar.positiveFinite &&
     (a != .modal || d.eigenCount.all (fun n => n > 0)) &&
     (a != .nonlinearStatic ||
       (d.minDt.all Scalar.positiveFinite && d.maxDt.all Scalar.positiveFinite &&
        decide ((resolveMinDt d).value ≤ (resolveMaxDt d).value) &&
        d.convergence.all convergenceOk &&
        d.extrapolation.all (fun x => x.minIncrementRatio.nonNegativeFinite) &&
        d.outputTimes.all (fun ts => ts.all Scalar.positiveFinite)))))

/-- 空模型与分析与输出参数的合法性。
    对应 `PrepareAnalysis.cpp:640-696`。 -/
def paramRejections (m : Model) (a : Analysis) : List Rejection :=
  (rejectIf m.elements.isEmpty { kind := .emptyModel, subject := 0 }) ++
  (rejectIf (!paramsOk m a)
    { kind := .invalidAnalysisParameter, subject := 0 })

def loadRejections (m : Model) : List Rejection :=
  (m.nodalLoads.filterMap fun l =>
    if l.translational && l.targetCount != 0 then none
    else some { kind := .unboundNodalLoad, subject := l.lid }) ++
  rejectIf (m.baseAccelerations != 0) { kind := .unsupportedAcceleration, subject := 0 }

/-- 全部静态检查产生的拒绝。 -/
def validate (reg : Registry) (m : Model) (a : Analysis) : List Rejection :=
  parseRejections m ++
  elementRejections reg a m.elements ++
  contactRejections a m.contacts ++
  spcRejections a m.spcs ++
  pressureRejections m.pressures ++
  paramRejections m a ++ loadRejections m

/-! ## 物化与入口 -/

/-- 检查全部通过后构造离散问题。
    对应 `PrepareAnalysis.cpp:703-811`：自由度映射、接触/Tie 集合、SPC 绑定与约束行
    都在这一步物化，结果存入 `registry.ctx()`；`--explain` 与求解观察同一份离散问题。 -/
def buildPlan (reg : Registry) (m : Model) (a : Analysis) (env : Env) : DiscreteProblem :=
  { analysis := a
    required := capabilitySetOf a
    elements := m.elements.map (bindElement reg)
    support := analysisSupport a
    contacts := m.contacts.filterMap contactBindingOf
    spcCount := m.spcs.length
    nodalLoadCount := m.nodalLoads.length
    nodalLoadBindings := (m.nodalLoads.map (fun l => if l.translational then l.targetCount else 0)).sum
    pressureCount := m.pressures.length
    baseAccelerationCount := m.baseAccelerations
    dofCount := env.dofCount
    spcBindingSize := env.dofCount
    tieRowCount := env.tieRowCount
    gapRowCount := env.gapRowCount
    nonlinearStatic := controlOf m
    nonlinearStaticBound := decide (a = .nonlinearStatic) }

/-- 准备入口。成功时返回离散问题，失败时返回全部拒绝。
    拓扑不可用时立即返回；静态检查全部通过后才物化。
    失败时不留下离散问题（`clear_plan` 已在入口处丢弃上一份计划）。 -/
def prepare (reg : Registry) (m : Model) (a : Analysis) (env : Env) :
    Except (List Rejection) DiscreteProblem :=
  if !env.topology then
    .error (parseRejections m ++ [{ kind := .topologyUnavailable, subject := 0 }])
  else if (validate reg m a).isEmpty then
    if env.materialized then .ok (buildPlan reg m a env)
    else .error [{ kind := .materializationFailed, subject := 0 }]
  else
    .error (validate reg m a)

/-- 准备是否成功（用于具体算例与反例的判定）。 -/
def accepted (r : Except (List Rejection) DiscreteProblem) : Bool :=
  match r with
  | .ok _ => true
  | .error _ => false

/-- 单元结果提取与装配共用计划绑定。缺少计划或绑定时不回退到元素声明。 -/
def consumerBinding (plan : Option DiscreteProblem) (eid : Nat) : Option ElementBinding :=
  plan.bind fun p => findBinding p eid

end NovaFEA.Semantics
