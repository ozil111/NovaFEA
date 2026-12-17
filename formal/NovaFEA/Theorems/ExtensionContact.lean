/- 07 接触历史回放。8d743cb 引入 ALM，33dedf4 引入状态层，238b66f 区分求值失败。
   以已准备的一般接触槽 0 为起点。整数报告仅描述控制流。 -/
import NovaFEA.Theorems.PrepareGaps
import NovaFEA.Theorems.RestartGaps
import NovaFEA.Theorems.CompositionGaps
import NovaFEA.Theorems.Reprepare

namespace NovaFEA.Theorems.ExtensionContact

open NovaFEA.Core NovaFEA.Semantics NovaFEA.Theorems
open NovaFEA.Theorems.RestartGaps

/-- 01 的声明只区分接触家族。从这里到 ALM 报告还依赖 C++ 对 normal_behavior 的解释。
    运行与恢复另用 05 的缩小状态，不假设它是 prepare 自动生成的。 -/
def generalModel (family : Option ContactFamily) : Model :=
  { twoBlockModel with contacts := [⟨1, family, false⟩] }

theorem general_contact_prepared :
    accepted (prepare baseRegistry (generalModel (some .general)) .nonlinearStatic (readyEnv 48)) = true ∧
    (planOf (generalModel (some .general)) .nonlinearStatic (readyEnv 48)).contacts.length = 1 ∧
    accepted (prepare baseRegistry (generalModel none) .nonlinearStatic (readyEnv 48)) = false := by decide

/-- 同一模型重新准备后，即使 revision 未变也不能复用旧槽映射。 -/
def oldSlave : Derived Nat := ⟨0, ⟨1, 4, 2⟩⟩

theorem reject_old_slave :
    readDerived ⟨1, 4, 2⟩ oldSlave = some 0 ∧
    unguardedRead oldSlave = some 0 ∧
    readDerived ⟨1, 5, 2⟩ oldSlave = none := by decide

/-- 首轮由生效乘子 9 得 10，第二轮必须读到暂存值。 -/
def almEnv (fail : Bool) : StepEnv :=
  { twoBlockEnv with
    report := fun f cs _ _ =>
      { newton := .converged f.u 2
        alm := if cs.any (fun c => c.lambdaTrialValid && c.lambdaTrial == 10) then
                 if fail then .evaluationFailed else .withinTolerance 11
               else .exceedsTolerance ((f.readSlot (.contact 0)).getD 0 + 1)
        contactCommitOk := true } }

def advance (fail : Bool) := runStep twoBlockControl (almEnv fail) 2 3 original

theorem promoted_once :
    (advance false).2 = .accepted 2 2 ∧
    (advance false).1.epoch = original.epoch ∧
    (advance false).1.accepted.increment = original.accepted.increment + 1 ∧
    (advance false).1.accepted.observe (.contactMultiplier 0) = some (.int 11) ∧
    noStaged (advance false).1.accepted = true := by decide

/-- 反例：把第一次增广直接写进已接受状态，失败后 discard 无法撤销。 -/
def bypass (s : RunState) : RunState :=
  discardTrial { s with accepted := { s.accepted with contact := s.accepted.contact.map (fun c => { c with normalLambda := c.normalLambda + 1 }) } }

theorem failed_retry_is_atomic :
    (advance true).2 = .failed .almEvaluation ∧
    (advance true).1 = discardTrial original ∧
    (bypass original).accepted.readSlot (.contact 0) = some 10 ∧
    original.accepted.readSlot (.contact 0) = some 9 := by decide

def nextContact (f : Fields) : Int :=
  chainAcc [contactOp 0 [1] multiplierKernel] f.u (beginTrial ⟨f, none, 0⟩) zeroContrib 1

theorem restart_reads_promoted :
    let f := (advance false).1.accepted
    nextContact original.accepted = 9 ∧ nextContact f = 11 ∧
    ((saveAccepted twoBlockSaveKeys (advance false).1).bind fun cp =>
      (checkedRestore twoBlockRestoreKeys 2 cp).toOption).map nextContact = some 11 := by decide

/-- 只擦去生效乘子，保留锚点、牵引、控制器与其他历史。 -/
def eraseLambda (f : Fields) : Option Checkpoint := do
  let cp ← saveAccepted twoBlockSaveKeys ⟨f, none, 0⟩
  return { cp with contact := cp.contact.map fun c => { c with normalLambda := 0 } }

theorem multiplier_omission_impossible :
    ¬ ∃ decode : Option Checkpoint → Fields,
      FutureEq (decode (eraseLambda original.accepted)) original.accepted ∧
      FutureEq (decode (eraseLambda (bypass original).accepted)) (bypass original).accepted :=
  omission_impossible eraseLambda original.accepted (bypass original).accepted
    (by decide) [.read (.contactMultiplier 0)] (by decide)

end NovaFEA.Theorems.ExtensionContact
