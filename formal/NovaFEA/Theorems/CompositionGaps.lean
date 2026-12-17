/-
  03 阶段的合法实例与反例。

  合法实例覆盖双块拉伸算例的完整求值链：两个单元（路径相关材料）、接触、ALM 增广、
  载荷与罚 tie 约束。
  反例区分三种“看起来合理但错误”的设计：
  - 隐式写入历史（算子把候选写入同时落到已接受状态，或写入未声明的槽位）；
  - 重复装配（归约缓冲不清零就再次装配）；
  - 冲突写入（两个算子覆盖写同一槽位）。
  另有一条反例说明 cutback 为什么要整体丢弃候选：不丢弃就会读到被拒绝候选里的暂存乘子。
-/
import NovaFEA.Theorems.Composition

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 双块拉伸算例的状态与内核 -/

/-- 一条接触历史：已生效乘子、暂存乘子与有效标记。 -/
def contactEntry (lam : Int) (trial : Int) (valid : Bool) : ContactNodeState :=
  { anchored := false, anchorFace := -1, anchorWeights := [], anchorOffset := [],
    traction := [], slipping := false, normalLambda := lam,
    lambdaTrial := trial, lambdaTrialValid := valid }

/-- 双块算例的已接受状态：两个单元各带一份历史，一个接触从属节点带法向乘子。
    数值是模型单位占位，只用于区分“读到了哪一层的哪个值”。 -/
def twoBlockAccepted : Fields :=
  { time := 0
    increment := 0
    u := [1, 2, 3, 4]
    v := []
    a := []
    elements := [(1, .reduced 10), (2, .reduced 20)]
    contact := [contactEntry 2 0 false]
    mortar := []
    nonlinear := default }

/-- 没有活动试算的起点。 -/
def twoBlockState : SolverState Fields :=
  { accepted := twoBlockAccepted, trial := none, epoch := 0 }

/-- 已有活动试算的起点（候选是已接受状态的拷贝）。 -/
def twoBlockTrial : SolverState Fields :=
  { accepted := twoBlockAccepted, trial := some twoBlockAccepted, epoch := 0 }

/-- 取试位移在某个方程上的分量。 -/
def atOr (l : List Int) (n : Nat) (d : Int) : Int :=
  (listGet? l n).getD d

/-- 路径相关单元内核：内力与候选历史都依赖已接受单元历史。 -/
def blockKernel : ElementKernel :=
  { geomOk := fun _ _ => true
    force := fun u hist d => 2 * atOr u d 0 + hist
    history := fun u hist => hist + atOr u 0 0 }

/-- 只读历史的单元内核，用来区分读的是已接受层还是候选层。 -/
def historyOnlyKernel : ElementKernel :=
  { geomOk := fun _ _ => true
    force := fun _ hist _ => hist
    history := fun _ hist => hist }

/-- 接触内核：接触力取生效乘子（候选层：暂存有效时取暂存值）。 -/
def multiplierKernel : ContactKernel :=
  { evalOk := fun _ _ _ => true
    force := fun _ _ eff _ => eff }

/-- 接触内核：求值失败。 -/
def failingContactKernel : ContactKernel :=
  { evalOk := fun _ _ _ => false
    force := fun _ _ _ _ => 0 }

/-- 链成功时的状态（失败时返回原状态，仅用于反例的取值比较）。 -/
def chainState (ops : List Operator) (u : List Int) (s : SolverState Fields)
    (acc : Assembled) : SolverState Fields :=
  match runOps ops u s acc with
  | .ok s' _ => s'
  | .failed _ => s

/-- 链成功时的装配缓冲。 -/
def chainAcc (ops : List Operator) (u : List Int) (s : SolverState Fields)
    (acc : Assembled) : Assembled :=
  match runOps ops u s acc with
  | .ok _ acc' => acc'
  | .failed _ => acc

/-- 双块算例的完整求值链：两个单元、一个接触、节点载荷与罚 tie 约束。 -/
def twoBlockChain : List Operator :=
  [ elementOp 1 [0, 1] blockKernel
  , elementOp 2 [1, 2] blockKernel
  , contactOp 0 [1] multiplierKernel
  , loadOp 7 [2] (fun _ _ => 7)
  , tiePenaltyOp 8 [0, 2] (fun _ _ => 3) true ]

/-! ## 合法实例 -/

/-- 完整求值链成功，且不改动已接受状态。 -/
theorem twoBlock_chain_runs :
    (runOps twoBlockChain [1, 2, 3, 4] twoBlockTrial zeroContrib).ok?.isSome = true := by
  decide

theorem twoBlock_chain_preserves_accepted :
    (chainState twoBlockChain [1, 2, 3, 4] twoBlockTrial zeroContrib).accepted =
      twoBlockAccepted := by
  decide

/-- 合法共享归约：两个单元与接触都对方程 1 有贡献，装配值是它们的和。 -/
theorem twoBlock_shared_reduction :
    chainAcc twoBlockChain [1, 2, 3, 4] twoBlockTrial zeroContrib 1 = 14 + 24 + 2 := by
  decide

/-- 单元算子写候选历史：候选里单元 1 的历史从 10 变成 11，已接受历史仍是 10。 -/
theorem twoBlock_element_writes_candidate :
    (chainState twoBlockChain [1, 2, 3, 4] twoBlockTrial zeroContrib).read
        ⟨.candidate, .element 1⟩ = some 11 ∧
      (chainState twoBlockChain [1, 2, 3, 4] twoBlockTrial zeroContrib).accepted.readSlot
        (.element 1) = some 10 := by
  decide

/-- 单元算子读的是已接受层：候选里单元 1 的历史被改写后，单元算子仍读到已接受值。 -/
theorem element_reads_accepted_not_candidate :
    let s : SolverState Fields :=
      { accepted := twoBlockAccepted
        trial := some { twoBlockAccepted with elements := [(1, .reduced 99), (2, .reduced 20)] }
        epoch := 0 }
    chainAcc [elementOp 1 [0, 1] historyOnlyKernel] [1, 2, 3, 4] s zeroContrib 0 = 10 := by
  decide

/-- 接触算子读的是候选层：ALM 增广写入暂存乘子后，重新求值读到的是暂存值。 -/
theorem contact_reads_candidate_staged :
    let s := chainState [almAugmentOp 0 (fun _ eff => eff + 3)] [1, 2, 3, 4] twoBlockTrial zeroContrib
    chainAcc [contactOp 0 [1] multiplierKernel] [1, 2, 3, 4] s zeroContrib 1 = 5 := by
  decide

/-- 两个单元算子独立：写范围不相交，各自只读已接受层的自己的历史。 -/
theorem twoBlock_elements_independent :
    Independent (elementOp 1 [0, 1] blockKernel) (elementOp 2 [1, 2] blockKernel) := by
  refine ⟨?_, ?_, ?_⟩
  · intro sl hsl hmem
    simp only [elementOp, List.mem_singleton] at hsl hmem
    rw [hsl] at hmem
    exact absurd hmem (by decide)
  · intro sl hsl r hr heq
    simp only [elementOp, List.mem_singleton] at hsl hr
    rw [hsl] at heq
    rw [hr] at heq
    dsimp only at heq
    exact absurd heq (by decide)
  · intro sl hsl r hr heq
    simp only [elementOp, List.mem_singleton] at hsl hr
    rw [hsl] at heq
    rw [hr] at heq
    dsimp only at heq
    exact absurd heq (by decide)

/-- 独立算子交换次序后，装配值与候选读数都不变。 -/
theorem twoBlock_elements_commute :
    chainAcc [elementOp 1 [0, 1] blockKernel, elementOp 2 [1, 2] blockKernel]
        [1, 2, 3, 4] twoBlockTrial zeroContrib 1 =
      chainAcc [elementOp 2 [1, 2] blockKernel, elementOp 1 [0, 1] blockKernel]
        [1, 2, 3, 4] twoBlockTrial zeroContrib 1 := by
  decide

/-- 载荷与约束算子不读历史、不写历史：它们之间的次序也不影响结果。 -/
theorem pure_contributions_commute :
    chainAcc [loadOp 7 [2] (fun _ _ => 7), tiePenaltyOp 8 [0, 2] (fun _ _ => 3) true]
        [1, 2, 3, 4] twoBlockTrial zeroContrib 2 =
      chainAcc [tiePenaltyOp 8 [0, 2] (fun _ _ => 3) true, loadOp 7 [2] (fun _ _ => 7)]
        [1, 2, 3, 4] twoBlockTrial zeroContrib 2 := by
  decide

/-! ## 反例：隐式写入历史 -/

/-- 旧式应用：把算子的写入同时落到已接受状态上（求值期间直接改历史）。 -/
def applyOpLegacy (op : Operator) (u : List Int) (s : SolverState Fields)
    (acc : Assembled) : StepResult :=
  match op.body u (fun r => s.read r) with
  | .ok c ws =>
      .ok { writeTrial (applyWrites ws) s with accepted := applyWrites ws s.accepted }
        (addContrib acc c)
  | .failed reason => .failed reason

/-- 旧式应用成功时的状态。 -/
def legacyState (op : Operator) (u : List Int) (s : SolverState Fields)
    (acc : Assembled) : SolverState Fields :=
  match applyOpLegacy op u s acc with
  | .ok s' _ => s'
  | .failed _ => s

/-- 契约应用下，单元算子的写入只落在候选上：已接受历史不变。 -/
theorem contract_write_stays_in_candidate :
    (chainState [elementOp 1 [0, 1] blockKernel] [5] twoBlockTrial zeroContrib).accepted.readSlot
        (.element 1) = some 10 := by
  decide

/-- 反例：隐式写入已接受历史后，cutback（丢弃候选再重新开始）也擦不掉它。
    单元算子把候选历史写成 15，旧式应用把它同时写进了已接受状态。 -/
theorem implicit_history_survives_cutback :
    let s := legacyState (elementOp 1 [0, 1] blockKernel) [5] twoBlockTrial zeroContrib
    (beginTrial (discardTrial s)).accepted.readSlot (.element 1) = some 15 := by
  decide

/-- 未声明写入的算子：声明的写范围为空，却写了单元 1 的历史。 -/
def sneakyOp : Operator :=
  { id := (.custom, 9003)
    reads := []
    writes := []
    body := fun _ _ => .ok zeroContrib [(.element 1, 7)] }

/-- 契约能识别它：实际写入不在声明的写范围内。 -/
theorem sneakyOp_violates_contract : ¬ sneakyOp.Contract := by
  intro h
  have hmem := h.1 [] (fun _ => none) (.element 1, 7) (by simp [sneakyOp, OpResult.writes])
  simp [sneakyOp] at hmem

/-! ## 反例：重复装配 -/

/-- 一个只贡献、不读不写的载荷算子。 -/
def dupOp : Operator := loadOp 1 [3] (fun _ _ => 5)

/-- 重复装配：同一算子在一个缓冲上应用两次，贡献翻倍。
    规格要求每次求值从空缓冲开始（`F_int.setZero`、`reset_external_forces`）。 -/
theorem duplicate_assembly_doubles :
    chainAcc [dupOp, dupOp] [] twoBlockTrial zeroContrib 3 = 10 ∧
      chainAcc [dupOp] [] twoBlockTrial zeroContrib 3 = 5 := by
  decide

/-- 缓冲不清零就再次求值同样会重复计入：旧贡献留在缓冲里。 -/
theorem unreset_buffer_double_counts :
    chainAcc [dupOp] [] twoBlockTrial (contribOf [(3, 5)]) 3 = 10 := by
  decide

/-- 一次试算求值总是从空缓冲开始。 -/
theorem fresh_evaluation_starts_empty :
    evaluateAttempt ⟨[dupOp], by simp [dupOp, loadOp_contract], by simp [dupOp, loadOp, OpResult.writes], by decide, by decide⟩ [] twoBlockState = runOps [dupOp] []
      (beginTrial (discardTrial twoBlockState)) zeroContrib := rfl

/-! ## 反例：冲突写入 -/

/-- 两个覆盖写同一槽位、写入不同值的算子。 -/
def writerA : Operator :=
  { id := (.custom, 9001), reads := [], writes := [.element 1],
    body := fun _ _ => .ok zeroContrib [(.element 1, 1)] }

def writerB : Operator :=
  { id := (.custom, 9002), reads := [], writes := [.element 1],
    body := fun _ _ => .ok zeroContrib [(.element 1, 2)] }

/-- 独立性前提排除了它们：写范围相交。 -/
theorem conflicting_writes_not_independent : ¬ Independent writerA writerB := by
  intro h
  exact h.1 (.element 1) (by simp [writerA]) (by simp [writerB])

/-- 冲突写入的结果依赖次序：后写的算子覆盖前一个。 -/
theorem conflicting_writes_order_matters :
    (chainState [writerA, writerB] [] twoBlockTrial zeroContrib).read ⟨.candidate, .element 1⟩ =
        some 2 ∧
      (chainState [writerB, writerA] [] twoBlockTrial zeroContrib).read ⟨.candidate, .element 1⟩ =
        some 1 := by
  decide

/-! ## 反例：cutback 不丢弃候选 -/

/-- 被拒绝的候选里暂存了乘子 9（已接受乘子仍是 2）。 -/
def stagedTrialState : SolverState Fields :=
  { accepted := twoBlockAccepted
    trial := some { twoBlockAccepted with contact := [contactEntry 2 9 true] }
    epoch := 0 }

/-- 不丢弃候选就重新求值：接触算子读到被拒绝候选里的暂存乘子。 -/
theorem retry_without_discard_reads_staged :
    chainAcc [contactOp 0 [1] multiplierKernel] [1, 2, 3, 4] stagedTrialState zeroContrib 1 = 9 := by
  decide

/-- 丢弃后重新开始试算：接触算子读到的是已接受乘子。 -/
theorem cutback_forgets_staged :
    chainAcc [contactOp 0 [1] multiplierKernel] [1, 2, 3, 4]
        (beginTrial (discardTrial stagedTrialState)) zeroContrib 1 = 2 := by
  decide

/-! ## 反例：失败被当成成功 -/

/-- 接触求值失败时整条链失败，且不产生任何状态。 -/
theorem contact_failure_stops_chain :
    (runOps [elementOp 1 [0, 1] blockKernel, contactOp 0 [1] failingContactKernel]
      [1, 2, 3, 4] twoBlockTrial zeroContrib).ok? = none := by
  decide

/-- 失败链里先前算子写下的候选内容不会进入已接受状态。 -/
theorem failed_chain_keeps_accepted :
    (chainState [elementOp 1 [0, 1] blockKernel, contactOp 0 [1] failingContactKernel]
      [1, 2, 3, 4] twoBlockTrial zeroContrib).accepted = twoBlockAccepted := by
  decide

def legacyPromotion (slave : Nat) : Operator :=
  { id := (.custom, slave)
    reads := [⟨.candidate, .staged slave⟩]
    writes := [.contact slave]
    body := fun _ h =>
      match h ⟨.candidate, .staged slave⟩ with
      | none => .ok zeroContrib []
      | some lam => .ok zeroContrib [(.contact slave, lam)] }

theorem legacy_leaks_staged :
    (chainState [legacyPromotion 0] [] stagedTrialState zeroContrib).read
      ⟨.candidate, .staged 0⟩ = some 9 := by decide

theorem promotion_consumes_staged :
    (prepareContactHistory stagedTrialState).read ⟨.candidate, .contact 0⟩ = some 9 ∧
    (prepareContactHistory stagedTrialState).read ⟨.candidate, .staged 0⟩ = none := by decide

def twoBlockPlan : AssemblyPlan where
  ops := twoBlockChain
  contracts := by
    simp [twoBlockChain, elementOp_contract, contactOp_contract, loadOp_contract, tiePenaltyOp_contract]
  singleWrite := by
    simp only [twoBlockChain, List.mem_cons, List.not_mem_nil, or_false]
    intro op ho u h
    rcases ho with rfl | rfl | rfl | rfl | rfl <;>
      simp [elementOp, contactOp, loadOp, tiePenaltyOp] <;>
      try split
    all_goals simp [OpResult.writes]
  sources := by decide
  writers := by decide

theorem duplicate_rejected (p : AssemblyPlan) : p.ops ≠ [dupOp, dupOp] := by
  intro h
  have hn := p.sources
  simp [h] at hn

theorem conflict_rejected (p : AssemblyPlan) : p.ops ≠ [writerA, writerB] := by
  intro h
  have hn := p.writers
  simp [h, writerA, writerB] at hn

/-- 即使没有任何写入，失败分支也不能依赖未声明的历史。 -/
def hiddenRead : Operator :=
  { id := (.custom, 4), reads := [], writes := []
    body := fun _ h => if (h ⟨.candidate, .staged 0⟩).isSome then
      .failed .evaluation else .ok zeroContrib [] }

theorem hiddenRead_rejected : ¬ hiddenRead.Contract := by
  intro hc
  have he := hc.2 [] (fun _ => none) (fun _ => some 9) (by simp [hiddenRead])
  simp [hiddenRead] at he

theorem checked_chain_runs :
    (evaluateAttempt twoBlockPlan [1, 2, 3, 4] twoBlockState).ok?.isSome = true := by decide

end NovaFEA.Theorems
