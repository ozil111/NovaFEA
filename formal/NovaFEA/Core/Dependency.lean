/-
  从算子依赖推导检查点内容：已接受状态的哪些字段被谁读取（05 阶段）。

  对应 C++：
  - `system/nonlinearstatic/NonlinearAssembly.cpp`：单元内核读已接受单元历史与试位移；
  - `system/contact/ImplicitContact.cpp`：接触求值读锚点、牵引与法向乘子，
    ALM 增广读生效乘子与暂存乘子；
  - `system/nonlinearstatic_runner.cpp`：控制流读时间、增量号、控制器历史与位移；
  - `system/explicit/ExplicitSolver.cpp`：显式积分读已接受的 u / v，重算 a；
  - `system/nonlinearstatic/NonlinearStaticOutput.cpp`：帧输出读时间与位移。

  设计原则：P2（一个值能否丢弃，由它能否从权威输入以所需精度重建决定）、
  P4（算子说明物理输入与读写范围）。

  说明：03 阶段的 `ContactKernel` 只读法向乘子与暂存乘子。这里把接触求值实际读取的
  锚点和牵引也声明出来。滑移标志与加速度供边界状态观察。
-/
import NovaFEA.Core.Checkpoint

namespace NovaFEA.Core

/-! ## 字段引用 -/

/-- 已接受状态里可以被读取的字段。 -/
inductive FieldRef where
  /-- 计算进度。 -/
  | time
  | increment
  /-- 运动量。 -/
  | displacement
  | velocity
  | acceleration
  /-- 单元历史（按稳定标识）。 -/
  | elementHistory (uid : Nat)
  /-- 接触锚点：是否锚定、锚点面下标、投影权重与锚点原点。 -/
  | contactAnchor (slave : Nat)
  /-- 接触牵引（库仑摩擦的切向力）。 -/
  | contactTraction (slave : Nat)
  /-- 接触粘滑状态。 -/
  | contactSlip (slave : Nat)
  /-- 接触生效法向乘子。 -/
  | contactMultiplier (slave : Nat)
  /-- ALM 暂存乘子（已接受状态里读不到）。 -/
  | stagedMultiplier (slave : Nat)
  /-- mortar 生效乘子。 -/
  | mortarMultiplier (slave : Nat)
  /-- 增量控制器历史。 -/
  | nextDt
  | fastIncrements
  | previousDt
  | previousU
  | hasPrevious
  | fluxSum
  | fluxCount
  deriving DecidableEq, Repr

/-- 一次读取的取值。 -/
inductive Observed where
  | int (i : Int)
  | nat (n : Nat)
  | flag (b : Bool)
  | vector (l : List Int)
  | history (h : ElementHistory)
  | anchor (anchored : Bool) (face : Int) (weights : List Int) (offset : List Int)
  deriving DecidableEq, Repr

/-- 按字段读取已接受状态。读不到的字段返回 `none`。 -/
def Fields.observe (f : Fields) : FieldRef → Option Observed
  | .time => some (.int f.time)
  | .increment => some (.nat f.increment)
  | .displacement => some (.vector f.u)
  | .velocity => some (.vector f.v)
  | .acceleration => some (.vector f.a)
  | .elementHistory uid => (findBy Prod.fst f.elements uid).map (fun p => .history p.2)
  | .contactAnchor slave =>
      (listGet? f.contact slave).map fun c =>
        .anchor c.anchored c.anchorFace c.anchorWeights c.anchorOffset
  | .contactTraction slave => (listGet? f.contact slave).map (fun c => .vector c.traction)
  | .contactSlip slave => (listGet? f.contact slave).map (fun c => .flag c.slipping)
  | .contactMultiplier slave => (listGet? f.contact slave).map (fun c => .int c.normalLambda)
  | .stagedMultiplier slave =>
      (listGet? f.contact slave).bind fun c =>
        if c.lambdaTrialValid then some (.int c.lambdaTrial) else none
  | .mortarMultiplier slave => (listGet? f.mortar slave).map (fun m => .int m.lambda)
  | .nextDt => some (.int f.nonlinear.nextDt)
  | .fastIncrements => some (.nat f.nonlinear.consecutiveFastIncrements)
  | .previousDt => some (.int f.nonlinear.previousDt)
  | .previousU => some (.vector f.nonlinear.previousU)
  | .hasPrevious => some (.flag f.nonlinear.hasPreviousIncrement)
  | .fluxSum => some (.int f.nonlinear.fluxSum)
  | .fluxCount => some (.nat f.nonlinear.fluxCount)

/-- 规范化不改变任何字段的观察值：无效暂存乘子的废弃数值本来就读不到。 -/
theorem observe_clearScratch (f : Fields) (r : FieldRef) :
    (clearScratch f).observe r = f.observe r := by
  cases r with
  | time | increment | displacement | velocity | acceleration => rfl
  | elementHistory uid => rfl
  | contactAnchor slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c =>
      simp only [Option.map_some, clearContact]
      by_cases h : c.lambdaTrialValid = true <;> simp [h]
  | contactTraction slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c =>
      simp only [Option.map_some, clearContact]
      by_cases h : c.lambdaTrialValid = true <;> simp [h]
  | contactSlip slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c =>
      simp only [Option.map_some, clearContact]
      by_cases h : c.lambdaTrialValid = true <;> simp [h]
  | contactMultiplier slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c => simp [clearContact_normalLambda]
  | stagedMultiplier slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c =>
      simp only [Option.map_some, Option.bind_some, clearContact]
      by_cases h : c.lambdaTrialValid = true
      · simp [h]
      · simp [h]
  | mortarMultiplier slave =>
    simp only [Fields.observe, clearScratch]
    rw [listGet?_map_clearMortar]
    cases listGet? f.mortar slave with
    | none => rfl
    | some m => simp [clearMortar_lambda]
  | nextDt | fastIncrements | previousDt | previousU | hasPrevious | fluxSum | fluxCount => rfl

/-! ## 消费者与读取声明 -/

/-- 读取已接受状态的消费者。 -/
inductive Consumer where
  /-- 单元内核（路径相关材料）。 -/
  | element
  /-- 接触求值。 -/
  | contact
  /-- ALM 外层增广。 -/
  | almAugment
  /-- 载荷与约束（只读试位移，不读历史）。 -/
  | load
  /-- 分析流程的控制决策。 -/
  | control
  /-- 显式积分。 -/
  | explicit
  /-- 帧输出与汇总。 -/
  | output
  deriving DecidableEq, Repr

/-- 一条读取声明：哪个消费者读哪个字段。 -/
structure DeclaredRead where
  consumer : Consumer
  field : FieldRef
  deriving DecidableEq, Repr

/-- 单元内核读已接受单元历史（试位移是算子输入，不是已接受状态）。 -/
def elementDecls (uids : List Nat) : List DeclaredRead :=
  uids.map fun uid => ⟨.element, .elementHistory uid⟩

/-- 接触求值读锚点、牵引及乘子，滑移标志供输出观察。 -/
def contactDecls (slaves : List Nat) : List DeclaredRead :=
  slaves.flatMap fun s =>
    [⟨.contact, .contactAnchor s⟩, ⟨.contact, .contactTraction s⟩,
     ⟨.output, .contactSlip s⟩, ⟨.contact, .contactMultiplier s⟩,
     ⟨.contact, .stagedMultiplier s⟩]

/-- ALM 增广读生效乘子与暂存乘子。 -/
def almDecls (slaves : List Nat) : List DeclaredRead :=
  slaves.flatMap fun s => [⟨.almAugment, .contactMultiplier s⟩, ⟨.almAugment, .stagedMultiplier s⟩]

/-- mortar 接触读生效乘子。 -/
def mortarDecls (slaves : List Nat) : List DeclaredRead :=
  slaves.map fun s => ⟨.contact, .mortarMultiplier s⟩

/-- 控制流读进度、位移与增量控制器历史。 -/
def controlDecls : List DeclaredRead :=
  [⟨.control, .time⟩, ⟨.control, .increment⟩, ⟨.control, .displacement⟩,
   ⟨.control, .nextDt⟩, ⟨.control, .fastIncrements⟩, ⟨.control, .previousDt⟩,
   ⟨.control, .previousU⟩, ⟨.control, .hasPrevious⟩, ⟨.control, .fluxSum⟩,
   ⟨.control, .fluxCount⟩]

/-- 显式积分读时间、增量号与 u / v，镜像重建需要 a。 -/
def explicitDecls : List DeclaredRead :=
  [⟨.explicit, .time⟩, ⟨.explicit, .increment⟩, ⟨.explicit, .displacement⟩,
   ⟨.explicit, .velocity⟩, ⟨.output, .acceleration⟩]

/-- 帧输出读时间与位移。 -/
def outputDecls : List DeclaredRead :=
  [⟨.output, .time⟩, ⟨.output, .displacement⟩]

/-- 载荷与约束不读已接受历史。 -/
def loadDecls : List DeclaredRead := []

/-- 暂存乘子只在试算中可读，在已接受边界统一重建为无效。 -/
def FieldRef.persist : FieldRef → Bool
  | .stagedMultiplier _ => false
  | _ => true

/-- 只保留跨增量读取的字段，每项只列一次。 -/
def mustSave (decls : List DeclaredRead) : List FieldRef :=
  ((decls.map DeclaredRead.field).filter FieldRef.persist).eraseDups

/-- 一次完整续算（隐式静力）的读取声明。 -/
def implicitRestartDecls (uids slaves mortarSlaves : List Nat) : List DeclaredRead :=
  elementDecls uids ++ contactDecls slaves ++ almDecls slaves ++ mortarDecls mortarSlaves ++
    loadDecls ++ controlDecls ++ outputDecls

/-- 一次完整续算（显式动力学）的读取声明。 -/
def explicitRestartDecls (uids slaves mortarSlaves : List Nat) : List DeclaredRead :=
  elementDecls uids ++ contactDecls slaves ++ almDecls slaves ++ mortarDecls mortarSlaves ++
    loadDecls ++ explicitDecls ++ outputDecls

theorem mem_mustSave {decls : List DeclaredRead} {d : DeclaredRead} (h : d ∈ decls)
    (hp : d.field.persist = true) : d.field ∈ mustSave decls := by
  simp [mustSave, hp]
  exact ⟨d, h, rfl⟩

/-! ## 不保存的内容 -/

/-- 不进入检查点、但续算时必须存在的东西，以及它的来源。
    这些项都能由模型与离散问题重建，或不属于已接受状态。 -/
inductive NotSaved where
  /-- 自由度映射：重建离散问题时重新分配，检查点只记录稳定标识。 -/
  | dofMap
  /-- 接触面集合与从属节点表：重建离散问题时重新物化。 -/
  | contactSurfaces
  /-- 节点上的位移 / 速度 / 加速度镜像：提交后由已接受状态重新写入。 -/
  | nodeMirrors
  /-- 结果帧索引：属于输出与诊断，不属于续算状态。 -/
  | frameLedger
  /-- 模型世代 `epoch_`：只在同一个管理器内有意义。 -/
  | epoch
  /-- 试算候选：不属于已接受状态。 -/
  | trial
  /-- 无效暂存乘子的废弃数值：没有任何消费者读它。 -/
  | deadScratch
  deriving DecidableEq, Repr

/-- 这些内容在恢复时如何获得。 -/
def NotSaved.source : NotSaved → String
  | .dofMap => "重新准备离散问题时由 DofMap 重建（RestoreKeys.uidOfEquation）"
  | .contactSurfaces => "重新准备时物化接触集合（RestoreKeys.contactSlots / faceIndexOf）"
  | .nodeMirrors => "恢复后的第一次提交由状态层写入"
  | .frameLedger => "由调用方重新开始帧序列（Ledger.initial）"
  | .epoch => "恢复入口 reset() 后递增；不参与跨进程判断"
  | .trial => "恢复入口丢弃候选，下一次尝试从已接受状态复制"
  | .deadScratch => "恢复时清零；无消费者读取"

end NovaFEA.Core
