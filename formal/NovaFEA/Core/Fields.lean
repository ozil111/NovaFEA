/-
  `state::AcceptedState` 的具体字段（第一版）。

  对应 C++：`system/state/StateManager.h`（`NonlinearIncrementState`、`AcceptedState`）、
  `system/contact/ContactState.h`（`ContactNodeState`、`MortarNodeState`）。

  简化（第一版有意为之）：
  - 数值一律用 `Int` 占位。模型只依赖相等性与比较，不依赖浮点语义。
  - 接触历史按从属节点平铺，不按接触定义分组。
  - 单元历史只保留“哪一种历史”的身份，不保留载荷内容。
-/
import NovaFEA.Core.State

namespace NovaFEA.Core

/-- 非线性静力增量控制器历史。
    对应 `state::NonlinearIncrementState`：控制策略属于分析流程，这里只保存策略产生的历史。 -/
structure NonlinearIncrementState where
  nextDt : Int
  consecutiveFastIncrements : Nat
  previousDt : Int
  previousU : List Int
  hasPreviousIncrement : Bool
  fluxSum : Int
  fluxCount : Nat
  deriving DecidableEq, Repr

instance : Inhabited NonlinearIncrementState where
  default :=
    { nextDt := 0
      consecutiveFastIncrements := 0
      previousDt := 0
      previousU := []
      hasPreviousIncrement := false
      fluxSum := 0
      fluxCount := 0 }

/-- 一般接触的从属节点历史。
    对应 `ContactNodeState`：`anchored`/`anchorFace`/`anchorWeights`/`anchorOffset`/
    `traction`/`slipping`/`normalLambda` 是已接受字段；
    `lambdaTrial`/`lambdaTrialValid` 是 ALM 外层循环的暂存乘子。 -/
structure ContactNodeState where
  anchored : Bool
  anchorFace : Int
  anchorWeights : List Int
  anchorOffset : List Int
  traction : List Int
  slipping : Bool
  normalLambda : Int
  lambdaTrial : Int
  lambdaTrialValid : Bool
  deriving DecidableEq, Repr

/-- mortar 接触的 ALM 乘子状态。对应 `MortarNodeState`。 -/
structure MortarNodeState where
  lambda : Int
  lambdaTrial : Int
  trialValid : Bool
  deriving DecidableEq, Repr

/-- 单元历史载荷：同一单元恰好持有其中一种，由公式决定。
    对应 `state::ElementHistory` 的五个 variant。 -/
inductive ElementHistory where
  | reduced (payload : Int)
  | full (payload : Int)
  | incompatible (payload : Int)
  | tet10 (payload : Int)
  | hex20 (payload : Int)
  deriving DecidableEq, Repr

/-- 已接受状态的全部字段（试算候选是它的整体拷贝）。
    对应 `state::AcceptedState`。 -/
structure Fields where
  time : Int
  increment : Nat
  u : List Int
  v : List Int
  a : List Int
  elements : List (Nat × ElementHistory)
  contact : List ContactNodeState
  mortar : List MortarNodeState
  nonlinear : NonlinearIncrementState
  deriving DecidableEq, Repr

instance : Inhabited Fields where
  default :=
    { time := 0
      increment := 0
      u := []
      v := []
      a := []
      elements := []
      contact := []
      mortar := []
      nonlinear := default }

/-- `accept_trial()` 的尺寸检查：候选位移的自由度数必须与已接受状态一致。
    对应 `StateManager.cpp` 中的 `accepted_.u.size() != trial_.u.size()`。 -/
def sameSize (x y : Fields) : Bool :=
  x.u.length == y.u.length

/-- ALM 外层增广：把新乘子写入候选的暂存字段。
    对应 `alm_augment_if_needed` / `alm_augment_mortar`——它们在返回修正量之前
    就已经更新了 `lambda_trial`，因此“是否重解”的决定发生在暂存写入之后。 -/
def stageMultiplier (lambda : Int) (f : Fields) : Fields :=
  { f with
    contact := f.contact.map fun c => { c with lambdaTrial := lambda, lambdaTrialValid := true }
    mortar := f.mortar.map fun m => { m with lambdaTrial := lambda, trialValid := true } }

/-- 接触历史提交：把暂存乘子提升为已接受乘子并清除有效标记。
    对应 `commit_contact_state` / `commit_mortar_state` 对候选历史的作用
    （真正的反写仍由 `accept_trial()` 完成）。 -/
def promoteStaged (f : Fields) : Fields :=
  { f with
    contact := f.contact.map fun c =>
      if c.lambdaTrialValid then
        { c with normalLambda := c.lambdaTrial, lambdaTrialValid := false }
      else c
    mortar := f.mortar.map fun m =>
      if m.trialValid then { m with lambda := m.lambdaTrial, trialValid := false } else m }

/-- 已接受状态中不存在任何暂存乘子。 -/
def noStaged (f : Fields) : Bool :=
  f.contact.all (fun c => !c.lambdaTrialValid) && f.mortar.all (fun m => !m.trialValid)

end NovaFEA.Core
