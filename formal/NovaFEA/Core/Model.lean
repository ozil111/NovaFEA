/-
  模型（Model）：用户声明了什么。

  对应 C++：`data_center/components/*` 中的实体组件，以及 `prepare::prepare` 读取它们的那些视图。
  设计原则：P1（保留声明与来源）、P3（输入标签与实体身份分开）。

  简化（有意为之）：
  - 数值声明用 `Scalar` 表示：`value` 是模型单位下的整数，`finite` 表示是否为有限数。
    时间量的模型单位取 1e-5，使 C++ 的默认值（总时长 1.0、初始增量 0.1、最小增量 1e-5）
    在模型里保持同一比例；收敛判据等无量纲量只校验声明值，不建模未声明时的求解器缺省判据。
  - 接触定义在输入侧只附加一个家族组件（`AbaqusParser.cpp:1227`、`JsonParser.cpp:1168/1213/1357`），
    因此这里用 `Option ContactFamily` 表示，没有家族即 prepare 拒绝的“无类型接触”。
  - 节点载荷的目标数与平动自由度可用性由绑定环境给出。
  - 面压力的绑定结果用 `binds` 表示：`LoadSystem::bind_surface_pressures` 的错误（量值非有限、
    没有目标面、单元不存在或编号歧义、只支持 Hex8/Hex20 面、面号越界）汇总后由 prepare 拒绝。
  - 基础加速度只统计数量，不建模其内容。
-/
import NovaFEA.Core.Capability

namespace NovaFEA.Core

/-- 数值声明。 -/
structure Scalar where
  value : Int
  finite : Bool
  deriving DecidableEq, Repr

/-- 正的有限数：`is_finite(v) && v > 0`。 -/
def Scalar.positiveFinite (s : Scalar) : Bool :=
  s.finite && decide (0 < s.value)

/-- 非负的有限数：`is_finite(v) && v >= 0`。 -/
def Scalar.nonNegativeFinite (s : Scalar) : Bool :=
  s.finite && decide (0 ≤ s.value)

/-- 有限数：`is_finite(v)`。 -/
def Scalar.finiteOk (s : Scalar) : Bool :=
  s.finite

/-- 正数：只比较大小，不检查有限性（仅用于复现旧策略）。 -/
def Scalar.positive (s : Scalar) : Bool :=
  decide (0 < s.value)

/-- 单元公式身份的声明方式。
    `declared` 对应 `Component::ElementFormulation`（输入显式给出公式名与积分点数）；
    `legacy` 对应只有 `ElementType` + 属性链的旧输入，`points` 为 `none` 表示没有可用属性。 -/
inductive Identity
  | declared (name : Name) (points : Nat)
  | legacy (topology : Nat) (points : Option Nat)
  deriving DecidableEq, Repr

/-- 一个单元声明。
    `eid` 是实体身份（`entt::entity`，准备后按它查找绑定），
    `uid` 是输入标签（`Component::ElementUid`），二者作用域不同（P3）。
    `material` 是拓扑数据解析出的材料家族，即材料实体上两套参数组件是否存在。
    `source` 是输入位置标识，只用于诊断定位。 -/
structure ElementDecl where
  eid : Nat
  uid : Nat
  meshTopology : Nat
  nodeCount : Nat
  identity : Identity
  material : MaterialFamilies
  /-- 大变形运动学公式请求（对应 property 的 `kinematic_formulation`）。
      `auto` 表示未显式指定，使用公式的缺省规则。 -/
  kinematic : KinematicFormulation := .auto
  source : Nat
  deriving DecidableEq, Repr

/-- 单元声明的积分点数。
    对应 `formulation::element_integration_points`：显式身份取自身声明值；
    遗留路径取属性链上的值，没有可用属性时回退为 1（减缩积分）。 -/
def ElementDecl.points (e : ElementDecl) : Nat :=
  match e.identity with
  | .declared _ pts => pts
  | .legacy _ pts => match pts with
    | none => 1
    | some p => p

/-- 身份是否来自遗留推导。对应 `ElementBinding::derived_legacy`。 -/
def ElementDecl.isLegacy (e : ElementDecl) : Bool :=
  match e.identity with
  | .declared _ _ => false
  | .legacy _ _ => true

/-- 接触家族。对应 `Component::ContactGeneral` / `ContactTie` / `ContactMortar`。 -/
inductive ContactFamily
  | general
  | tie
  | mortar
  deriving DecidableEq, Repr

/-- 一个接触定义。`family = none` 表示没有任何家族组件。
    `elimination` 只对 tie 有意义：消元（mortar）还是罚函数。 -/
structure ContactDecl where
  cid : Nat
  family : Option ContactFamily
  elimination : Bool
  deriving DecidableEq, Repr

/-- 一个指定位移（SPC）声明。`constrainsTranslational` 表示是否约束了至少一个平动自由度。 -/
structure SpcDecl where
  bid : Nat
  value : Scalar
  constrainsTranslational : Bool
  deriving DecidableEq, Repr

/-- 一个节点载荷声明。目标按节点计数。 -/
structure NodalLoadDecl where
  lid : Nat
  targetCount : Nat
  translational : Bool
  deriving DecidableEq, Repr

/-- 一个面压力声明。`binds = false` 表示绑定阶段报错。 -/
structure PressureDecl where
  lid : Nat
  binds : Bool
  deriving DecidableEq, Repr

/-- 收敛判据声明（`*CONTROLS`）。对应 `Component::ConvergenceControl` 的八个字段。 -/
structure ConvergenceDecl where
  residualRatio : Scalar
  correctionRatio : Scalar
  initialAvgFlux : Scalar
  userAvgFlux : Scalar
  fluxEpsilon : Scalar
  zeroFluxResidual : Scalar
  zeroFluxCorrection : Scalar
  linearResidualRatio : Scalar
  deriving DecidableEq, Repr

/-- 增量初值外推声明（`*STEP, EXTRAPOLATION` 与 `*CONTROLS` 的 D_E）。 -/
structure ExtrapolationDecl where
  enabled : Bool
  minIncrementRatio : Scalar
  deriving DecidableEq, Repr

/-- 分析声明（`*STEP` / `*STATIC` / `*MODAL` 等）。
    `present = false` 表示模型没有分析实体，prepare 沿用默认控制且不做校验。 -/
structure AnalysisDecl where
  present : Bool
  endTime : Option Scalar
  initialDt : Option Scalar
  minDt : Option Scalar
  maxDt : Option Scalar
  direct : Bool
  convergence : Option ConvergenceDecl
  extrapolation : Option ExtrapolationDecl
  outputTimes : Option (List Scalar)
  eigenCount : Option Nat
  deriving DecidableEq, Repr

/-- 输出声明（`*OUTPUT`）。 -/
structure OutputDecl where
  present : Bool
  interval : Option Scalar
  deriving DecidableEq, Repr

/-- 模型：用户声明的全部内容。
    `parseErrors` 是解析阶段留下的 Error 诊断条数，prepare 把它们提升为准备阶段的拒绝。 -/
structure Model where
  parseErrors : Nat
  elements : List ElementDecl
  contacts : List ContactDecl
  spcs : List SpcDecl
  nodalLoads : List NodalLoadDecl
  pressures : List PressureDecl
  baseAccelerations : Nat
  analysis : AnalysisDecl
  output : OutputDecl
  deriving DecidableEq, Repr

/-- 没有分析实体、没有输出实体的声明。 -/
def noAnalysis : AnalysisDecl :=
  { present := false, endTime := none, initialDt := none, minDt := none, maxDt := none,
    direct := false, convergence := none, extrapolation := none, outputTimes := none,
    eigenCount := none }

def noOutput : OutputDecl := { present := false, interval := none }

/-- 准备阶段依赖的环境结果：拓扑数据是否可用，以及物化离散问题是否成功。
    这些不是模型声明，而是导入与几何处理的产物，作为环境假设进入模型。
    SPC 约束标记的长度由 `SpcInfo::build(registry, ndof)` 按自由度总数构造，
    因此不在环境里单独给出。 -/
structure Env where
  /-- `TopologySystems::extract_topology` 是否成功。 -/
  topology : Bool
  /-- 自由度总数（`DofMap::num_total_dofs`）。 -/
  dofCount : Nat
  /-- mortar tie 的 dof 空间约束行数。 -/
  tieRowCount : Nat
  /-- 保留间隙行数。 -/
  gapRowCount : Nat
  /-- 自由度映射与四个接触/Tie 预处理是否全部成功。 -/
  materialized : Bool
  deriving DecidableEq, Repr

/-- 环境就绪：拓扑可用，物化成功。 -/
def EnvReady (env : Env) : Prop :=
  env.topology = true ∧ env.materialized = true

/-- 一个就绪的环境例子，用于具体算例与反例。 -/
def readyEnv (dofs : Nat) : Env :=
  { topology := true, dofCount := dofs, tieRowCount := 0, gapRowCount := 0,
    materialized := true }

end NovaFEA.Core
