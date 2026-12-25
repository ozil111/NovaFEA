/-
  受支持范围（Supported）：模型与分析的组合在什么条件下成立。

  本文件是独立于准备算法的规格：每一条都是对模型声明的数学规则，
  不引用 `Semantics/Prepare.lean` 中的任何判定函数。
  `Theorems/Prepare.lean` 证明准备算法恰好接受这个范围。

  公式元数据与输入解析结果为共同数据。所需能力、拓扑、积分及载荷条件由规格独立描述。
-/
import NovaFEA.Core.DiscreteProblem

namespace NovaFEA.Core

/-- 可选声明的合法性：`none` 表示没有声明，无需校验。 -/
def optValid {α : Type} (o : Option α) (p : α → Prop) : Prop :=
  match o with
  | none => True
  | some s => p s

instance optValidDecidable {α : Type} (o : Option α) (p : α → Prop)
    [∀ s, Decidable (p s)] : Decidable (optValid o p) :=
  match o with
  | none => isTrue trivial
  | some s => inferInstanceAs (Decidable (p s))

/-- 可选列表声明的合法性。 -/
def optListValid {α : Type} (o : Option (List α)) (p : α → Prop) : Prop :=
  match o with
  | none => True
  | some ts => ∀ t ∈ ts, p t

instance optListValidDecidable {α : Type} (o : Option (List α)) (p : α → Prop)
    [∀ t, Decidable (p t)] : Decidable (optListValid o p) :=
  match o with
  | none => isTrue trivial
  | some ts => inferInstanceAs (Decidable (∀ t ∈ ts, p t))

/-- 与实现的位掩码检查独立的分析需求表。 -/
def Needs (a : Analysis) (c : Capability) : Prop :=
  match a with
  | .linearStatic => c = .linearStiffness
  | .nonlinearStatic => c = .residual ∨ c = .tangent
  | .modal => c = .linearStiffness ∨ c = .lumpedMass
  | .explicit => c = .lumpedMass ∨ c = .internalForce

def IntegrationRuleDeclared (d : Definition) (points : Nat) : Prop :=
  0 < points ∧ (points = d.canonicalPoints ∨
    (points = 2 ∧ (d.name = .c3d8 ∨ d.name = .c3d8i)))

def MeshCompatible (e : ElementDecl) (d : Definition) (pts : Nat) : Prop :=
  e.meshTopology = d.topology ∧ e.nodeCount = d.nodes ∧ IntegrationRuleDeclared d pts

/-- 按声明要求的身份从支持表取定义，不能在查不到显式名字时改用拓扑推导。 -/
def declaredResolution (reg : Registry) (e : ElementDecl) : Option (Definition × Nat × Bool) := do
  let name ← elementName e
  let d ← reg.find? (fun d => d.name == name)
  return (d, e.points, e.isLegacy)

/-- 单元声明受支持：公式身份可解析、积分规则与公式相容、
    分析要求的每项能力都由公式提供、材料与公式和分析相容、
    运动学请求可被该公式与材料选择且只对 NLGEOM 显式指定、
    非线性静力必须绑定非线性内核。 -/
def ElementSupported (reg : Registry) (a : Analysis) (e : ElementDecl) : Prop :=
  match declaredResolution reg e with
  | none => False
  | some (d, pts, _) =>
      MeshCompatible e d pts ∧
      (∀ c, Needs a c → d.provides.has c = true) ∧
      MaterialSupported d a e.material ∧
      (selectNonlinearKernel d e.material e.kinematic).isSome = true ∧
      kinematicRequestAllowed a e.kinematic = true ∧
      (a = .nonlinearStatic → selectedKernel d e.material e.kinematic ≠ .none)

def FamilyAllowed (a : Analysis) (f : ContactFamily) : Prop :=
  match a with
  | .linearStatic | .modal => f = .tie
  | .explicit => f = .general
  | .nonlinearStatic => True

/-- 接触定义受支持：声明了家族，且该家族是分析能应用的。 -/
def ContactSupported (a : Analysis) (c : ContactDecl) : Prop :=
  match c.family with
  | none => False
  | some f => FamilyAllowed a f

/-- 指定位移受支持：只有显式分析限制 SPC，其余分析不做要求。 -/
def SpcSupported (a : Analysis) (s : SpcDecl) : Prop :=
  a ≠ .explicit ∨ (s.value.finite = true ∧ s.value.value = 0 ∧ s.constrainsTranslational = true)

/-- 声明的时间参数合法：声明值必须是正的有限数，最小增量不超过最大增量。
    缺省值按 `resolveMinDt` / `resolveMaxDt` 取默认。 -/
def TimeDeclValid (d : AnalysisDecl) : Prop :=
  optValid d.endTime (fun s => s.positiveFinite = true) ∧
  optValid d.initialDt (fun s => s.positiveFinite = true) ∧
  optValid d.minDt (fun s => s.positiveFinite = true) ∧
  optValid d.maxDt (fun s => s.positiveFinite = true) ∧
  decide ((resolveMinDt d).value ≤ (resolveMaxDt d).value) = true

/-- 声明的收敛判据合法（逐项对应 `PrepareAnalysis.cpp:209-228`）。 -/
def ConvergenceDeclValid (c : ConvergenceDecl) : Prop :=
  c.residualRatio.positiveFinite = true ∧
  c.correctionRatio.positiveFinite = true ∧
  c.initialAvgFlux.positiveFinite = true ∧
  c.userAvgFlux.finiteOk = true ∧
  c.fluxEpsilon.nonNegativeFinite = true ∧
  c.zeroFluxResidual.nonNegativeFinite = true ∧
  c.zeroFluxCorrection.positiveFinite = true ∧
  c.linearResidualRatio.nonNegativeFinite = true

/-- 非线性静力的分析声明合法。没有分析实体时沿用默认控制，不做校验。 -/
def NonlinearParamsValid (m : Model) : Prop :=
  m.analysis.present = false ∨
    (TimeDeclValid m.analysis ∧
     optValid m.analysis.convergence ConvergenceDeclValid ∧
     optValid m.analysis.extrapolation
       (fun x => x.minIncrementRatio.nonNegativeFinite = true) ∧
     optListValid m.analysis.outputTimes (fun t => t.positiveFinite = true))

/-- 其余分析的时间声明合法：声明值必须为有限正数。 -/
def ImplicitParamsValid (m : Model) : Prop :=
  m.analysis.present = false ∨
    (optValid m.analysis.endTime (fun s => s.positiveFinite = true) ∧
     optValid m.analysis.initialDt (fun s => s.positiveFinite = true))

/-- 模态的特征值个数必须为正。 -/
def ModalParamsValid (m : Model) (a : Analysis) : Prop :=
  a ≠ .modal ∨ m.analysis.present = false ∨
    optValid m.analysis.eigenCount (fun n => 0 < n)

/-- 输出间隔必须为有限正数。 -/
def OutputParamsValid (m : Model) : Prop :=
  m.output.present = false ∨ optValid m.output.interval (fun s => s.positiveFinite = true)

/-- 分析与输出声明的合法性。 -/
def ParamsSupported (m : Model) (a : Analysis) : Prop :=
  (a ≠ .nonlinearStatic ∨ NonlinearParamsValid m) ∧
  (a = .nonlinearStatic ∨ ImplicitParamsValid m) ∧
  ModalParamsValid m a ∧
  OutputParamsValid m

instance instDecidableTimeDeclValid (d : AnalysisDecl) : Decidable (TimeDeclValid d) := by
  unfold TimeDeclValid; infer_instance

instance instDecidableConvergenceDeclValid (c : ConvergenceDecl) :
    Decidable (ConvergenceDeclValid c) := by
  unfold ConvergenceDeclValid; infer_instance

instance instDecidableNonlinearParamsValid (m : Model) : Decidable (NonlinearParamsValid m) := by
  unfold NonlinearParamsValid; infer_instance

instance instDecidableImplicitParamsValid (m : Model) : Decidable (ImplicitParamsValid m) := by
  unfold ImplicitParamsValid; infer_instance

instance instDecidableModalParamsValid (m : Model) (a : Analysis) :
    Decidable (ModalParamsValid m a) := by
  unfold ModalParamsValid; infer_instance

instance instDecidableOutputParamsValid (m : Model) : Decidable (OutputParamsValid m) := by
  unfold OutputParamsValid; infer_instance

instance instDecidableParamsSupported (m : Model) (a : Analysis) :
    Decidable (ParamsSupported m a) := by
  unfold ParamsSupported; infer_instance

/-- 模型与分析的组合受支持（当前仓库支持范围）。
    解析阶段没有留下 Error 诊断；至少有一个单元；每个单元、接触、指定位移和面压力
    都满足对应规则；分析与输出声明合法。 -/
def Supported (reg : Registry) (m : Model) (a : Analysis) : Prop :=
  m.parseErrors = 0 ∧
  m.elements ≠ [] ∧
  (∀ e ∈ m.elements, ElementSupported reg a e) ∧
  (∀ c ∈ m.contacts, ContactSupported a c) ∧
  (∀ s ∈ m.spcs, SpcSupported a s) ∧
  (∀ p ∈ m.pressures, p.binds = true) ∧
  ParamsSupported m a ∧
  (∀ l ∈ m.nodalLoads, l.translational = true ∧ 0 < l.targetCount) ∧
  m.baseAccelerations = 0

end NovaFEA.Core

