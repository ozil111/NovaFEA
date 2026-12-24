/-
  算子契约：物理输入、作用域、读写范围、历史依赖、局部贡献与失败传播。

  对应 C++：
  - `system/nonlinearstatic/NonlinearAssembly.cpp`：单元算子（阶段1 纯计算、阶段2 写回 `trial->set_element`）、
    罚 tie 与接触贡献、单元求值失败按构形与类别处置（参考/已接受构形终止，
    试算构形可缩步）、`elem_ok = false` 触发终止；
  - `system/contact/ImplicitContact.cpp`：接触装配是 (u, 状态) 的纯函数、`alm_augment_if_needed` 只写暂存乘子、
    `commit_contact_state` 才写历史；
  - `system/nonlinearstatic/NonlinearStaticConstraints.cpp` 的 `build_force_vector_at`：载荷算子先清零再累加；
  - `system/state/StateManager.*`：已接受状态与候选的边界。

  设计原则：P4（算子说明物理输入、输出、适用条件、读写范围和失败含义）、
  P5（历史在哪个阶段读取和更新；局部失败不得部分提交）。

  简化（有意为之）：
  - 数值用 `Int` 占位。装配贡献按方程号归约，只依赖整数加法的交换律与结合律。
  - 候选与已接受历史按槽位读写：单元历史按稳定标识，接触、暂存乘子与 mortar 乘子按从属节点序。
    写入只覆盖已有条目，不新增槽位（槽位存在是模型前提）。
  - 算子的数值内容由调用方给出；本文件只约束读写范围、失败传播与归约方式。
-/
import NovaFEA.Core.Fields
import NovaFEA.Core.Identity

namespace NovaFEA.Core

/-! ## 层与槽位 -/

/-- 状态层里的两层历史：已接受状态与试算候选。
    对应 `StateManager::accepted()` 与 `trial()`。 -/
inductive Layer
  | accepted
  | candidate
  deriving DecidableEq, Repr

/-- 覆盖写入的目标槽位。归约目标（全局方程）不是槽位，见 `Assembled`。 -/
inductive Slot
  /-- 单元历史（`AcceptedState::elements`，键为 `ElementUid`）。 -/
  | element (uid : Nat)
  /-- 一般接触的已生效法向乘子（`ContactNodeState::normal_lambda`）。 -/
  | contact (slave : Nat)
  /-- ALM 外层循环的暂存乘子（`lambda_trial` / `lambda_trial_valid`）。 -/
  | staged (slave : Nat)
  /-- mortar 接触的乘子（`MortarNodeState::lambda`）。 -/
  | mortar (slave : Nat)
  deriving DecidableEq, Repr

/-- 一次历史读取：哪一层的哪个槽位。 -/
structure Read where
  layer : Layer
  slot : Slot
  deriving DecidableEq, Repr

/-! ## 列表辅助 -/

/-- 按下标读取。 -/
def listGet? : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => listGet? xs n

/-- 按下标改写；下标越界时原样返回。 -/
def listSet : List α → Nat → (α → α) → List α
  | [], _, _ => []
  | x :: xs, 0, f => f x :: xs
  | x :: xs, n + 1, f => x :: listSet xs n f

theorem listGet?_listSet (l : List α) (n j : Nat) (f : α → α) :
    listGet? (listSet l n f) j = if n = j then (listGet? l j).map f else listGet? l j := by
  induction l generalizing n j with
  | nil => simp [listSet, listGet?]
  | cons x xs ih =>
    cases n with
    | zero =>
      cases j with
      | zero => simp [listSet, listGet?]
      | succ j => simp [listSet, listGet?]
    | succ n =>
      cases j with
      | zero => simp [listSet, listGet?]
      | succ j => simp [listSet, listGet?, ih]

theorem listGet?_isSome (l : List α) (n : Nat) :
    (listGet? l n).isSome = decide (n < l.length) := by
  induction l generalizing n with
  | nil => simp [listGet?]
  | cons x xs ih =>
    cases n with
    | zero => simp [listGet?]
    | succ n => simp [listGet?, ih]

theorem listSet_length (l : List α) (n : Nat) (f : α → α) :
    (listSet l n f).length = l.length := by
  induction l generalizing n with
  | nil => rfl
  | cons x xs ih =>
    cases n with
    | zero => rfl
    | succ n => simp [listSet, ih]

/-- 改写不影响某个投影时，读到的投影也不变。 -/
theorem listGet?_listSet_map (l : List α) (n j : Nat) (f : α → α) (p : α → β)
    (hp : ∀ x, p (f x) = p x) :
    (listGet? (listSet l n f) j).map p = (listGet? l j).map p := by
  rw [listGet?_listSet]
  by_cases h : n = j
  · subst h
    simp only [↓reduceIte]
    cases hx : listGet? l n with
    | none => rfl
    | some x => simp [hp x]
  · simp [h]

/-- 改写不影响某个依赖读取时，读到的值也不变。 -/
theorem listGet?_listSet_bind (l : List α) (n j : Nat) (f : α → α) (p : α → Option β)
    (hp : ∀ x, p (f x) = p x) :
    (listGet? (listSet l n f) j).bind p = (listGet? l j).bind p := by
  rw [listGet?_listSet]
  by_cases h : n = j
  · subst h
    simp only [↓reduceIte]
    cases hx : listGet? l n with
    | none => rfl
    | some x => simp [hp x]
  · simp [h]

/-! ## 单元历史的读写 -/

/-- 单元历史载荷：五个 variant 的载荷分量。 -/
def ElementHistory.payload : ElementHistory → Int
  | .reduced p => p
  | .full p => p
  | .incompatible p => p
  | .tet10 p => p
  | .hex20 p => p

/-- 保持 variant 身份、只替换载荷。 -/
def ElementHistory.withPayload (v : Int) : ElementHistory → ElementHistory
  | .reduced _ => .reduced v
  | .full _ => .full v
  | .incompatible _ => .incompatible v
  | .tet10 _ => .tet10 v
  | .hex20 _ => .hex20 v

theorem ElementHistory.payload_withPayload (v : Int) (h : ElementHistory) :
    (h.withPayload v).payload = v := by
  cases h <;> rfl

/-- 按稳定标识读单元历史载荷。 -/
def findElementPayload (uid : Nat) : List (Nat × ElementHistory) → Option Int
  | [] => none
  | (k, h) :: rest => if k == uid then some h.payload else findElementPayload uid rest

/-- 单元历史里是否有这个稳定标识。 -/
def hasElement (uid : Nat) : List (Nat × ElementHistory) → Bool
  | [] => false
  | (k, _) :: rest => if k == uid then true else hasElement uid rest

/-- 按稳定标识覆盖单元历史载荷；标识不存在时不新增条目。 -/
def setElementPayload (uid : Nat) (v : Int) :
    List (Nat × ElementHistory) → List (Nat × ElementHistory)
  | [] => []
  | (k, h) :: rest =>
      if k == uid then (k, h.withPayload v) :: rest else (k, h) :: setElementPayload uid v rest

theorem findElementPayload_set (uid : Nat) (v : Int) (l : List (Nat × ElementHistory)) :
    findElementPayload uid (setElementPayload uid v l) =
      (findElementPayload uid l).map (fun _ => v) := by
  induction l with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨k, h⟩
    by_cases hk : k = uid
    · simp [setElementPayload, findElementPayload, hk, ElementHistory.payload_withPayload]
    · simp [setElementPayload, findElementPayload, hk, ih]

theorem findElementPayload_set_ne {uid uid' : Nat} (v : Int)
    (l : List (Nat × ElementHistory)) (h : uid ≠ uid') :
    findElementPayload uid' (setElementPayload uid v l) = findElementPayload uid' l := by
  induction l with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨k, h'⟩
    by_cases hk : k = uid
    · simp [setElementPayload, findElementPayload, hk, h]
    · simp [setElementPayload, findElementPayload, hk, ih]

theorem findElementPayload_isSome (uid : Nat) (l : List (Nat × ElementHistory)) :
    (findElementPayload uid l).isSome = hasElement uid l := by
  induction l with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨k, h⟩
    by_cases hk : k = uid
    · simp [findElementPayload, hasElement, hk]
    · simp [findElementPayload, hasElement, hk, ih]

theorem hasElement_set (uid uid' : Nat) (v : Int) (l : List (Nat × ElementHistory)) :
    hasElement uid' (setElementPayload uid v l) = hasElement uid' l := by
  induction l with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨k, h⟩
    by_cases hk : k = uid
    · simp [setElementPayload, hasElement, hk]
    · simp [setElementPayload, hasElement, hk, ih]

/-! ## 状态字段上的槽位读写 -/

/-- 按槽位读一个值。 -/
def Fields.readSlot (f : Fields) : Slot → Option Int
  | .element uid => findElementPayload uid f.elements
  | .contact slave => (listGet? f.contact slave).map (fun c => c.normalLambda)
  | .staged slave =>
      (listGet? f.contact slave).bind (fun c =>
        if c.lambdaTrialValid then some c.lambdaTrial else none)
  | .mortar slave => (listGet? f.mortar slave).map (fun m => m.lambda)

/-- 槽位是否存在。 -/
def Fields.hasSlot (f : Fields) : Slot → Bool
  | .element uid => hasElement uid f.elements
  | .contact slave => decide (slave < f.contact.length)
  | .staged slave => decide (slave < f.contact.length)
  | .mortar slave => decide (slave < f.mortar.length)

/-- 按槽位覆盖写入。写入只替换已有条目，不新增槽位。 -/
def Fields.writeSlot (f : Fields) (s : Slot) (v : Int) : Fields :=
  match s with
  | .element uid => { f with elements := setElementPayload uid v f.elements }
  | .contact slave =>
      let cs := listSet f.contact slave (fun c => { c with normalLambda := v })
      { f with contact := cs }
  | .staged slave =>
      let cs := listSet f.contact slave
        (fun c => { c with lambdaTrial := v, lambdaTrialValid := true })
      { f with contact := cs }
  | .mortar slave =>
      let ms := listSet f.mortar slave (fun m => { m with lambda := v })
      { f with mortar := ms }

/-- 写一个槽位不改变其它槽位的读数。 -/
theorem Fields.readSlot_writeSlot_ne (f : Fields) {s s' : Slot} (v : Int) (h : s ≠ s') :
    (f.writeSlot s v).readSlot s' = f.readSlot s' := by
  cases s with
  | element a =>
    cases s' with
    | element b =>
      have hab : a ≠ b := fun heq => h (by rw [heq])
      simp only [Fields.writeSlot, Fields.readSlot]
      exact findElementPayload_set_ne v f.elements hab
    | contact b => rfl
    | staged b => rfl
    | mortar b => rfl
  | contact a =>
    cases s' with
    | element b => rfl
    | contact b =>
      have hab : a ≠ b := fun heq => h (by rw [heq])
      simp only [Fields.writeSlot, Fields.readSlot]
      rw [listGet?_listSet]
      simp [hab]
    | staged b =>
      simp only [Fields.writeSlot, Fields.readSlot]
      exact listGet?_listSet_bind f.contact a b _ _ (fun _ => rfl)
    | mortar b => rfl
  | staged a =>
    cases s' with
    | element b => rfl
    | contact b =>
      simp only [Fields.writeSlot, Fields.readSlot]
      exact listGet?_listSet_map f.contact a b _ _ (fun _ => rfl)
    | staged b =>
      have hab : a ≠ b := fun heq => h (by rw [heq])
      simp only [Fields.writeSlot, Fields.readSlot]
      rw [listGet?_listSet]
      simp [hab]
    | mortar b => rfl
  | mortar a =>
    cases s' with
    | element b => rfl
    | contact b => rfl
    | staged b => rfl
    | mortar b =>
      have hab : a ≠ b := fun heq => h (by rw [heq])
      simp only [Fields.writeSlot, Fields.readSlot]
      rw [listGet?_listSet]
      simp [hab]

/-- 写入不新增也不删除槽位。 -/
theorem Fields.hasSlot_writeSlot (f : Fields) (s s' : Slot) (v : Int) :
    (f.writeSlot s v).hasSlot s' = f.hasSlot s' := by
  cases s with
  | element a =>
    cases s' with
    | element b => simp [Fields.writeSlot, Fields.hasSlot, hasElement_set]
    | contact b => rfl
    | staged b => rfl
    | mortar b => rfl
  | contact a =>
    cases s' with
    | element b => rfl
    | contact b => simp [Fields.writeSlot, Fields.hasSlot, listSet_length]
    | staged b => simp [Fields.writeSlot, Fields.hasSlot, listSet_length]
    | mortar b => rfl
  | staged a =>
    cases s' with
    | element b => rfl
    | contact b => simp [Fields.writeSlot, Fields.hasSlot, listSet_length]
    | staged b => simp [Fields.writeSlot, Fields.hasSlot, listSet_length]
    | mortar b => rfl
  | mortar a =>
    cases s' with
    | element b => rfl
    | contact b => rfl
    | staged b => rfl
    | mortar b => simp [Fields.writeSlot, Fields.hasSlot, listSet_length]

/-- 写入自己的槽位后读到的是写入值（槽位须已存在）。 -/
theorem Fields.readSlot_writeSlot_same (f : Fields) (s : Slot) (v : Int) :
    (f.writeSlot s v).readSlot s = if f.hasSlot s then some v else none := by
  cases s with
  | element uid =>
    simp only [Fields.writeSlot, Fields.readSlot, Fields.hasSlot]
    rw [findElementPayload_set]
    cases h : findElementPayload uid f.elements with
    | none =>
      have hn : hasElement uid f.elements = false := by
        rw [← findElementPayload_isSome, h]; rfl
      simp [hn]
    | some p =>
      have hs : hasElement uid f.elements = true := by
        rw [← findElementPayload_isSome, h]; rfl
      simp [hs]
  | contact slave =>
    simp only [Fields.writeSlot, Fields.readSlot, Fields.hasSlot]
    rw [listGet?_listSet]
    simp only [↓reduceIte]
    cases h : listGet? f.contact slave with
    | none =>
      have hn : decide (slave < f.contact.length) = false := by
        rw [← listGet?_isSome, h]; rfl
      simp [hn]
    | some c =>
      have hs : decide (slave < f.contact.length) = true := by
        rw [← listGet?_isSome, h]; rfl
      simp [hs]
  | staged slave =>
    simp only [Fields.writeSlot, Fields.readSlot, Fields.hasSlot]
    rw [listGet?_listSet]
    simp only [↓reduceIte]
    cases h : listGet? f.contact slave with
    | none =>
      have hn : decide (slave < f.contact.length) = false := by
        rw [← listGet?_isSome, h]; rfl
      simp [hn]
    | some c =>
      have hs : decide (slave < f.contact.length) = true := by
        rw [← listGet?_isSome, h]; rfl
      simp [hs]
  | mortar slave =>
    simp only [Fields.writeSlot, Fields.readSlot, Fields.hasSlot]
    rw [listGet?_listSet]
    simp only [↓reduceIte]
    cases h : listGet? f.mortar slave with
    | none =>
      have hn : decide (slave < f.mortar.length) = false := by
        rw [← listGet?_isSome, h]; rfl
      simp [hn]
    | some m =>
      have hs : decide (slave < f.mortar.length) = true := by
        rw [← listGet?_isSome, h]; rfl
      simp [hs]

/-! ## 写入序列 -/

/-- 一串覆盖写入。 -/
def applyWrites : List (Slot × Int) → Fields → Fields
  | [], f => f
  | p :: rest, f => applyWrites rest (f.writeSlot p.1 p.2)

/-- 写入序列里针对某个槽位的最后一次取值。 -/
def lastWrite (sl : Slot) : List (Slot × Int) → Option Int
  | [] => none
  | p :: rest =>
      match lastWrite sl rest with
      | some v => some v
      | none => if p.1 == sl then some p.2 else none

theorem lastWrite_some_mem {sl : Slot} {ws : List (Slot × Int)} {v : Int}
    (h : lastWrite sl ws = some v) : ∃ p ∈ ws, p.1 = sl ∧ p.2 = v := by
  induction ws generalizing v with
  | nil => nomatch h
  | cons p rest ih =>
    simp only [lastWrite] at h
    cases hr : lastWrite sl rest with
    | some w =>
      rw [hr] at h
      injection h with hw
      obtain ⟨q, hq, hq1, hq2⟩ := ih hr
      exact ⟨q, List.mem_cons_of_mem p hq, hq1, hq2.trans hw⟩
    | none =>
      rw [hr] at h
      by_cases hp : p.1 = sl
      · have hb : (p.1 == sl) = true := by simp [hp]
        simp only [hb, ↓reduceIte, Option.some.injEq] at h
        exact ⟨p, List.mem_cons_self, hp, h⟩
      · have hb : (p.1 == sl) = false := by simp [hp]
        simp [hb] at h

theorem lastWrite_none_of_forall_ne {sl : Slot} {ws : List (Slot × Int)}
    (h : ∀ p ∈ ws, p.1 ≠ sl) : lastWrite sl ws = none := by
  induction ws with
  | nil => rfl
  | cons p rest ih =>
    have hp : p.1 ≠ sl := h p List.mem_cons_self
    have hr : lastWrite sl rest = none :=
      ih (fun q hq => h q (List.mem_cons_of_mem p hq))
    simp [lastWrite, hr, hp]

theorem Fields.hasSlot_applyWrites (ws : List (Slot × Int)) (f : Fields) (sl : Slot) :
    (applyWrites ws f).hasSlot sl = f.hasSlot sl := by
  induction ws generalizing f with
  | nil => rfl
  | cons p rest ih =>
    simp only [applyWrites]
    rw [ih, Fields.hasSlot_writeSlot]

/-- 写入序列之后的读数：若序列写过该槽位，读到的是最后一次写入（槽位须已存在）；
    否则读数不变。 -/
theorem Fields.readSlot_applyWrites (ws : List (Slot × Int)) (f : Fields) (sl : Slot) :
    (applyWrites ws f).readSlot sl =
      match lastWrite sl ws with
      | some v => if f.hasSlot sl then some v else none
      | none => f.readSlot sl := by
  induction ws generalizing f with
  | nil => rfl
  | cons p rest ih =>
    simp only [applyWrites, lastWrite]
    rw [ih (f.writeSlot p.1 p.2)]
    rw [Fields.hasSlot_writeSlot]
    cases hr : lastWrite sl rest with
    | some v => simp
    | none =>
      by_cases hp : p.1 = sl
      · have hb : (p.1 == sl) = true := by simp [hp]
        simp only [hb, ↓reduceIte]
        rw [hp]
        exact Fields.readSlot_writeSlot_same f sl p.2
      · have hb : (p.1 == sl) = false := by simp [hp]
        simp only [hb, Bool.false_eq_true, ↓reduceIte]
        exact Fields.readSlot_writeSlot_ne f p.2 hp

/-- 两组写入的槽位两两不同。 -/
def DisjointWrites (ws₁ ws₂ : List (Slot × Int)) : Prop :=
  ∀ p ∈ ws₁, ∀ q ∈ ws₂, p.1 ≠ q.1

/-- 槽位两两不同的两组写入可以交换：任何槽位上的读数都不变。 -/
theorem readSlot_applyWrites_comm {ws₁ ws₂ : List (Slot × Int)} (f : Fields) (sl : Slot)
    (h : DisjointWrites ws₁ ws₂) :
    (applyWrites ws₂ (applyWrites ws₁ f)).readSlot sl =
      (applyWrites ws₁ (applyWrites ws₂ f)).readSlot sl := by
  simp only [Fields.readSlot_applyWrites, Fields.hasSlot_applyWrites]
  cases h₁ : lastWrite sl ws₁ with
  | none =>
    cases h₂ : lastWrite sl ws₂ with
    | none => simp
    | some v₂ => simp
  | some v₁ =>
    obtain ⟨p, hp, hp1, _⟩ := lastWrite_some_mem h₁
    have h₂ : lastWrite sl ws₂ = none := by
      apply lastWrite_none_of_forall_ne
      intro q hq hq1
      exact h p hp q hq (hp1.trans hq1.symm)
    rw [h₂]

/-! ## 装配归约 -/

/-- 装配缓冲：按方程号归约的局部贡献。多个算子对同一方程贡献是合法共享归约。 -/
abbrev Assembled := Equation → Int

/-- 归约的单位元：空缓冲。 -/
def zeroContrib : Assembled := fun _ => 0

/-- 归约：逐方程相加。 -/
def addContrib (a b : Assembled) : Assembled := fun d => a d + b d

/-- 由（方程号，取值）条目构造局部贡献。 -/
def contribOf (es : List (Equation × Int)) : Assembled :=
  fun d => ((es.filter (fun p => p.1 == d)).map Prod.snd).sum

theorem addContrib_comm (a b : Assembled) : addContrib a b = addContrib b a := by
  funext d
  simp [addContrib, Int.add_comm]

theorem addContrib_assoc (a b c : Assembled) :
    addContrib (addContrib a b) c = addContrib a (addContrib b c) := by
  funext d
  simp [addContrib, Int.add_assoc]

theorem addContrib_zero_left (a : Assembled) : addContrib zeroContrib a = a := by
  funext d
  simp [addContrib, zeroContrib]

theorem addContrib_zero_right (a : Assembled) : addContrib a zeroContrib = a := by
  funext d
  simp [addContrib, zeroContrib]

theorem contribOf_nil : contribOf [] = zeroContrib := by
  funext d
  simp [contribOf, zeroContrib]

theorem contribOf_append (es₁ es₂ : List (Equation × Int)) :
    contribOf (es₁ ++ es₂) = addContrib (contribOf es₁) (contribOf es₂) := by
  funext d
  simp [contribOf, addContrib, List.filter_append, List.map_append, List.sum_append]

/-! ## 算子 -/

/-- 单元求值失败类别（对应 C++ `element::ElementFailureKind`）。 -/
inductive ElementFailureKind
  | geometry
  | kinematics
  | condensation
  | material
  deriving DecidableEq, Repr

/-- 失败处置方式（对应 C++ `element::FailureDisposition`）。 -/
inductive FailureDisposition
  | retryable
  | fatal
  deriving DecidableEq, Repr

/-- 求值失败发生的构形（对应 C++ `element::Configuration`）。 -/
inductive Configuration
  | reference
  | acceptedStart
  | trialMidpoint
  | trialEndpoint
  deriving DecidableEq, Repr

/-- 构形身份决定处置：参考/已接受构形失效不能靠缩步修复，试算构形可重试。 -/
def dispositionForConfiguration : Configuration → FailureDisposition
  | .reference | .acceptedStart => .fatal
  | .trialMidpoint | .trialEndpoint => .retryable

/-- 算子失败的原因。对应 `AssembleResult` 与各接触接口的失败出口。 -/
inductive OpFailure
  /-- 单元求值失败（几何/运动学/凝聚/材料），携带处置方式。 -/
  | elementFailure (kind : ElementFailureKind) (disposition : FailureDisposition)
  /-- 缺已准备的绑定或内核（`elem_ok = false`）：终止。 -/
  | missingBinding
  /-- 接触对求值失败（`evaluate_contact_pairs` 返回 false）：终止。 -/
  | evaluation
  deriving DecidableEq, Repr

/-- 终止失败：不进入缩步重试。缺绑定/接触求值失败按终止处置。 -/
def OpFailure.isFatal : OpFailure → Bool
  | .elementFailure _ .fatal => true
  | .elementFailure _ .retryable => false
  | .missingBinding => true
  | .evaluation => true

/-- 多单元/多失败合并：存在 fatal 时优先 fatal，否则保留先出现的可缩步失败。 -/
def selectFailure (first second : OpFailure) : OpFailure :=
  if first.isFatal then first
  else if second.isFatal then second
  else first

/-- 折叠一组失败：fatal 优先，否则首个可缩步失败。 -/
def selectFailureList : List OpFailure → Option OpFailure
  | [] => none
  | f :: rest =>
      match selectFailureList rest with
      | none => some f
      | some r => some (selectFailure f r)

/-- 算子的输出。失败时不携带任何贡献与写入。 -/
inductive OpResult where
  | ok (contrib : Assembled) (writes : List (Slot × Int))
  | failed (reason : OpFailure)

/-- 算子实际产生的写入。 -/
def OpResult.writes : OpResult → List (Slot × Int)
  | .ok _ ws => ws
  | .failed _ => []

/-- 算子实际产生的贡献。 -/
def OpResult.contrib : OpResult → Assembled
  | .ok c _ => c
  | .failed _ => zeroContrib

inductive OpKind
  | element | contact | augment | load | tie | custom
  deriving DecidableEq

/-- 算子：声明的读范围、写范围，以及由输入与历史读视图给出的输出。
    `body` 接收完整读视图，契约限制输出依赖，数值内容由调用方提供。 -/
structure Operator where
  id : OpKind × Nat
  /-- 声明读取的历史位置。 -/
  reads : List Read
  /-- 声明覆盖写入的候选历史槽位。 -/
  writes : List Slot
  body : List Int → (Read → Option Int) → OpResult

/-- 算子契约：
    1. 实际写入的槽位都在声明的写范围内（没有隐藏写入）；
    2. 输出只依赖声明的读范围（框架条件）。 -/
def Operator.Contract (op : Operator) : Prop :=
  (∀ u h p, p ∈ (op.body u h).writes → p.1 ∈ op.writes) ∧
  (∀ u h₁ h₂, (∀ r ∈ op.reads, h₁ r = h₂ r) → op.body u h₁ = op.body u h₂)

/-! ## 状态层上的读取与应用 -/

/-- 状态层在算子层的视图。 -/
abbrev FieldsState := SolverState Fields

/-- 按层读取：已接受层读已接受状态；候选层在有活动试算时读候选，否则退回已接受状态
    （对应 `assemble_nonlinear` 的 `trial != nullptr ? trial->contact : accepted.contact`）。 -/
def SolverState.read (s : SolverState Fields) (r : Read) : Option Int :=
  match r.layer with
  | .accepted => s.accepted.readSlot r.slot
  | .candidate => match s.trial with
      | none => s.accepted.readSlot r.slot
      | some t => t.readSlot r.slot

theorem SolverState.read_writeTrial (s : SolverState Fields) (f : Fields → Fields) (r : Read) :
    (writeTrial f s).read r =
      match r.layer with
      | .accepted => s.accepted.readSlot r.slot
      | .candidate => match s.trial with
          | none => s.accepted.readSlot r.slot
          | some t => (f t).readSlot r.slot := by
  cases r with
  | mk layer slot =>
    cases layer <;> cases ht : s.trial <;> simp [SolverState.read, writeTrial, ht]

theorem writeTrial_comp (f g : Fields → Fields) (s : FieldsState) :
    writeTrial g (writeTrial f s) = writeTrial (fun t => g (f t)) s := by
  cases ht : s.trial <;> simp [writeTrial, ht]

/-- 一次算子应用的结果：成功时返回新状态与新缓冲，失败时只返回原因，不返回任何状态。 -/
inductive StepResult where
  | ok (s : FieldsState) (acc : Assembled)
  | failed (reason : OpFailure)

/-- 成功结果里的状态与缓冲。 -/
def StepResult.ok? : StepResult → Option (FieldsState × Assembled)
  | .ok s acc => some (s, acc)
  | .failed _ => none

/-- 应用一个算子：读声明范围内的历史，贡献归约进缓冲，写入只落在候选上。 -/
def applyOp (op : Operator) (u : List Int) (s : FieldsState) (acc : Assembled) : StepResult :=
  match op.body u (fun r => s.read r) with
  | .ok c ws => .ok (writeTrial (applyWrites ws) s) (addContrib acc c)
  | .failed reason => .failed reason

/-- 依次应用一串算子。任一算子失败时整条链失败，后续算子不再执行，也不产生状态。 -/
def runOps : List Operator → List Int → FieldsState → Assembled → StepResult
  | [], _, s, acc => .ok s acc
  | op :: ops, u, s, acc =>
      match applyOp op u s acc with
      | .ok s' acc' => runOps ops u s' acc'
      | .failed reason => .failed reason

/-! ## 独立性与可观察等价 -/

/-- 两个算子可交换所需的独立性前提：
    写范围不相交，且各自的读范围都不包含对方写下的槽位。 -/
def Independent (a b : Operator) : Prop :=
  (∀ sl, sl ∈ a.writes → sl ∉ b.writes) ∧
  (∀ sl, sl ∈ a.writes → ∀ r ∈ b.reads, r.slot ≠ sl) ∧
  (∀ sl, sl ∈ b.writes → ∀ r ∈ a.reads, r.slot ≠ sl)

/-- 可观察等价：已接受状态相同、候选在所有槽位上读数相同、装配值逐方程相同。
    归约顺序不同不改变装配值，但缓冲里的条目顺序不同，因此不要求缓冲本身相等。 -/
def ObsEq (s₁ s₂ : FieldsState) (acc₁ acc₂ : Assembled) : Prop :=
  s₁.accepted = s₂.accepted ∧
  (∀ sl, s₁.read ⟨.candidate, sl⟩ = s₂.read ⟨.candidate, sl⟩) ∧
  (∀ d, acc₁ d = acc₂ d)

end NovaFEA.Core
