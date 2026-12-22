/-
  检查点：已接受状态按稳定标识的序列化，以及从检查点恢复（05 阶段）。

  对应 C++：
  - `system/state/StateManager.h` 的 `AcceptedState`、`NonlinearIncrementState`、
    `StateManager::seed`（重启动入口，整体替换已接受状态）；
  - `system/contact/ContactState.h` 的 `ContactNodeState` / `MortarNodeState`：
    内存里按接触定义序号与 `entt::entity` 索引，`anchor_face` 是
    `ContactSurfaceData::faces` 的容器下标；
  - `Component::NodeUid` / `Component::ElementUid` / `Component::ContactID`：
    跨进程稳定的模型标识。

  设计原则：P2（一个值能否丢弃，由它能否从权威输入以所需精度重建决定；
  续算边界要求“兼容的离散问题 + 完整的已接受状态”）、
  P3（跨进程或跨模型的引用只允许使用稳定标识）、
  P5（正式结果与续算检查点引用已接受状态）。

  简化（有意为之）：
  - 稳定标识用 `Nat` 表示（`NodeUid.value` / `ElementUid.value` / `ContactID.value`），
    容器下标与实体句柄也用 `Nat` 表示；模型要证明的是“键换了以后读到的是同一个对象”，
    而不是类型层面的区分。
  - 数值用 `Int` 占位；几何只记录锚点面的稳定标识，不建模投影算法。
  - 检查点不保存试算候选、世代 `epoch_`、派生缓存与结果索引：前者不属于已接受状态，
    后者可以由模型与离散问题重建（`RestoreKeys` 就是重建所需的映射）。
  - 无效暂存乘子的废弃数值不保存：没有任何消费者读它（见 `Core/Dependency.lean`）。
-/
import NovaFEA.Core.Operator

namespace NovaFEA.Core

/-! ## 稳定键 -/

/-- 接触历史的稳定键：接触定义的稳定标识（`Component::ContactID`）与从属节点的
    稳定标识（`Component::NodeUid`）。C++ 在内存里用“接触定义序号 + `entt::entity`”，
    两者都只在当前进程与当前离散问题内有效。 -/
structure ContactKey where
  ctid : Nat
  slave : Nat
  deriving DecidableEq, Repr

structure DofKey where
  node : Nat
  component : Nat
  deriving DecidableEq, Repr

inductive RestartKind
  | nonlinear | explicit
  deriving DecidableEq, Repr

/-- 准备阶段提供的稳定身份，不含进程内编号。 -/
structure ProblemStamp where
  modelRevision : Nat
  formulationRevision : Nat
  historyLayout : Nat
  kind : RestartKind
  deriving DecidableEq, Repr

/-- 保存下来的一般接触历史。锚点面用稳定面标识表示；没有锚点时为 `none`。
    不保存 `lambda_trial` / `lambda_trial_valid`：已接受状态里没有暂存乘子。 -/
structure SavedContact where
  key : ContactKey
  anchored : Bool
  anchorFace : Option Nat
  anchorWeights : List Int
  anchorOffset : List Int
  traction : List Int
  slipping : Bool
  normalLambda : Int
  deriving DecidableEq, Repr

/-- 保存下来的 mortar 乘子。 -/
structure SavedMortar where
  slave : ContactKey
  lambda : Int
  deriving DecidableEq, Repr

/-- 保存下来的非线性静力增量控制器历史。`previousU` 按节点与分量保存，
    因为方程号在另一个进程里可能重新分配。 -/
structure SavedControl where
  nextDt : Int
  consecutiveFastIncrements : Nat
  previousDt : Int
  previousU : List (DofKey × Int)
  hasPreviousIncrement : Bool
  fluxSum : Int
  fluxCount : Nat
  deriving DecidableEq, Repr

/-- 检查点：已接受状态按稳定标识的序列化。它不是 `Fields` 的拷贝：
    键换成稳定标识，废弃的暂存数值不保存。 -/
structure Checkpoint where
  stamp : ProblemStamp
  time : Int
  increment : Nat
  u : List (DofKey × Int)
  v : List (DofKey × Int)
  a : List (DofKey × Int)
  elements : List (Nat × ElementHistory)
  contact : List SavedContact
  mortar : List SavedMortar
  control : SavedControl
  deriving DecidableEq, Repr

/-! ## 按键查找 -/

/-- 在带键的列表里按稳定键找第一条。 -/
def findBy {α β : Type} [DecidableEq β] (key : α → β) : List α → β → Option α
  | [], _ => none
  | x :: xs, k => if key x = k then some x else findBy key xs k

theorem findBy_of_mem {α β : Type} [DecidableEq β] {key : α → β} {l : List α} {x : α}
    (hnodup : (l.map key).Nodup) (hm : x ∈ l) : findBy key l (key x) = some x := by
  induction l with
  | nil => nomatch hm
  | cons y ys ih =>
    simp only [List.map_cons, List.nodup_cons] at hnodup
    obtain ⟨hnotmem, hnodup'⟩ := hnodup
    by_cases hk : key y = key x
    · simp only [findBy, hk, ↓reduceIte]
      rcases List.mem_cons.mp hm with rfl | hxs
      · rfl
      · exfalso
        exact hnotmem (List.mem_map.mpr ⟨x, hxs, hk.symm⟩)
    · simp only [findBy, hk, ↓reduceIte]
      rcases List.mem_cons.mp hm with rfl | hxs
      · exact absurd rfl hk
      · exact ih hnodup' hxs

/-! ## 保存与恢复用的键映射 -/

/-- 保存时用的键映射：把当前离散问题里的位置翻译成稳定标识。
    它由当前离散问题（自由度映射、接触集合、面集合）给出，是环境输入。 -/
structure SaveKeys where
  stamp : ProblemStamp
  /-- 方程号 → 节点与分量（`DofMap` 的反向映射）。 -/
  uidOfEquation : Equation → Option DofKey
  /-- 接触槽位 → 稳定键。 -/
  contactOf : Nat → Option ContactKey
  /-- 接触槽位 → 面容器下标 → 稳定面标识。 -/
  faceOf : Nat → Int → Option Nat
  /-- mortar 槽位 → 接触定义和从属节点。 -/
  mortarOf : Nat → Option ContactKey

/-- 单元历史类型来自重新准备的公式绑定。 -/
inductive HistoryKind
  | reduced | full | incompatible | tet10 | hex20
  deriving DecidableEq, Repr

def historyKind : ElementHistory → HistoryKind
  | .reduced _ => .reduced
  | .full _ => .full
  | .incompatible _ => .incompatible
  | .tet10 _ => .tet10
  | .hex20 _ => .hex20

/-- 恢复时用的键映射和当前公式要求的历史类型。 -/
structure RestoreKeys where
  expectedHistory : Nat → Option HistoryKind
  stamp : ProblemStamp
  /-- 新问题的方程号 → 节点与分量。 -/
  uidOfEquation : Equation → Option DofKey
  /-- 新问题的单元稳定标识（决定历史条目的顺序）。 -/
  elementSlots : List Nat
  /-- 新问题的接触槽位顺序（稳定键）。 -/
  contactSlots : List ContactKey
  /-- 稳定面标识 → 新问题里的面下标。 -/
  faceIndexOf : ContactKey → Nat → Option Int
  /-- 新问题的 mortar 槽位顺序（稳定标识）。 -/
  mortarSlots : List ContactKey

/-! ## 废弃暂存数值的规范化 -/

/-- 无效暂存乘子的数值不参与任何读取。规范化只清零无效的废弃数值，
    有效暂存值保持不变（有效暂存值本身是候选状态的一部分，不是已接受状态）。 -/
def clearContact (c : ContactNodeState) : ContactNodeState :=
  if c.lambdaTrialValid then c else { c with lambdaTrial := 0 }

def clearMortar (m : MortarNodeState) : MortarNodeState :=
  if m.trialValid then m else { m with lambdaTrial := 0 }

/-- 已接受状态的规范化形式。 -/
def clearScratch (f : Fields) : Fields :=
  { f with
    contact := f.contact.map clearContact
    mortar := f.mortar.map clearMortar }

/-- 接触表的规范化（续算环境通过候选接触表观察状态）。 -/
def clearScratchContacts (cs : List ContactNodeState) : List ContactNodeState :=
  cs.map clearContact

theorem clearScratch_contact_length (f : Fields) :
    (clearScratch f).contact.length = f.contact.length := by
  simp [clearScratch]

theorem clearScratch_u (f : Fields) : (clearScratch f).u = f.u := rfl
theorem clearScratch_time (f : Fields) : (clearScratch f).time = f.time := rfl
theorem clearScratch_increment (f : Fields) : (clearScratch f).increment = f.increment := rfl
theorem clearScratch_elements (f : Fields) : (clearScratch f).elements = f.elements := rfl
theorem clearScratch_nonlinear (f : Fields) : (clearScratch f).nonlinear = f.nonlinear := rfl

theorem clearContact_idem (c : ContactNodeState) : clearContact (clearContact c) = clearContact c := by
  unfold clearContact
  by_cases h : c.lambdaTrialValid = true
  · simp [h]
  · simp [h]

theorem clearMortar_idem (m : MortarNodeState) : clearMortar (clearMortar m) = clearMortar m := by
  unfold clearMortar
  by_cases h : m.trialValid = true
  · simp [h]
  · simp [h]

theorem map_clearContact_idem (cs : List ContactNodeState) :
    (cs.map clearContact).map clearContact = cs.map clearContact := by
  rw [List.map_map]
  exact List.map_congr_left fun c _ => clearContact_idem c

theorem map_clearMortar_idem (ms : List MortarNodeState) :
    (ms.map clearMortar).map clearMortar = ms.map clearMortar := by
  rw [List.map_map]
  exact List.map_congr_left fun m _ => clearMortar_idem m

theorem clearScratch_idem (f : Fields) : clearScratch (clearScratch f) = clearScratch f := by
  have hc : f.contact.map (clearContact ∘ clearContact) = f.contact.map clearContact :=
    List.map_congr_left fun c _ => clearContact_idem c
  have hm : f.mortar.map (clearMortar ∘ clearMortar) = f.mortar.map clearMortar :=
    List.map_congr_left fun m _ => clearMortar_idem m
  unfold clearScratch
  simp only [List.map_map, hc, hm]

theorem noStaged_clearScratch {f : Fields} (h : noStaged f = true) :
    noStaged (clearScratch f) = true := by
  unfold noStaged at h ⊢
  obtain ⟨hc, hm⟩ := (Bool.and_eq_true _ _).mp h
  simp only [clearScratch, List.all_map, Bool.and_eq_true]
  refine ⟨?_, ?_⟩
  · rw [List.all_eq_true] at hc ⊢
    intro c hmem
    have hflag := hc c hmem
    have hfalse : c.lambdaTrialValid = false := by
      cases hv : c.lambdaTrialValid
      · rfl
      · rw [hv] at hflag; simp at hflag
    unfold clearContact
    simp [hfalse]
  · rw [List.all_eq_true] at hm ⊢
    intro m hmem
    have hflag := hm m hmem
    have hfalse : m.trialValid = false := by
      cases hv : m.trialValid
      · rfl
      · rw [hv] at hflag; simp at hflag
    unfold clearMortar
    simp [hfalse]

/-- 规范化保留可读内容：接触槽位的读取按 `clearContact` 逐项对应。 -/
theorem listGet?_map_clearContact (cs : List ContactNodeState) (i : Nat) :
    listGet? (cs.map clearContact) i = (listGet? cs i).map clearContact := by
  induction cs generalizing i with
  | nil => simp [listGet?]
  | cons c rest ih =>
    cases i with
    | zero => simp [listGet?]
    | succ i => simp [listGet?, ih]

theorem listGet?_map_clearMortar (ms : List MortarNodeState) (i : Nat) :
    listGet? (ms.map clearMortar) i = (listGet? ms i).map clearMortar := by
  induction ms generalizing i with
  | nil => simp [listGet?]
  | cons m rest ih =>
    cases i with
    | zero => simp [listGet?]
    | succ i => simp [listGet?, ih]

theorem clearContact_normalLambda (c : ContactNodeState) :
    (clearContact c).normalLambda = c.normalLambda := by
  unfold clearContact
  by_cases h : c.lambdaTrialValid = true <;> simp [h]

theorem clearContact_lambdaTrialValid (c : ContactNodeState) :
    (clearContact c).lambdaTrialValid = c.lambdaTrialValid := by
  unfold clearContact
  by_cases h : c.lambdaTrialValid = true <;> simp [h]

theorem clearContact_lambdaTrial_of_valid (c : ContactNodeState)
    (h : c.lambdaTrialValid = true) : (clearContact c).lambdaTrial = c.lambdaTrial := by
  unfold clearContact
  simp [h]

theorem clearMortar_lambda (m : MortarNodeState) : (clearMortar m).lambda = m.lambda := by
  unfold clearMortar
  by_cases h : m.trialValid = true <;> simp [h]

theorem clearMortar_trialValid (m : MortarNodeState) : (clearMortar m).trialValid = m.trialValid := by
  unfold clearMortar
  by_cases h : m.trialValid = true <;> simp [h]

theorem clearMortar_lambdaTrial_of_valid (m : MortarNodeState)
    (h : m.trialValid = true) : (clearMortar m).lambdaTrial = m.lambdaTrial := by
  unfold clearMortar
  simp [h]

/-- 规范化不改变任何槽位读数：单元历史、生效乘子、mortar 乘子与有效暂存值都不变，
    无效暂存值本来就读不到。 -/
theorem readSlot_clearScratch (f : Fields) (sl : Slot) :
    (clearScratch f).readSlot sl = f.readSlot sl := by
  cases sl with
  | element uid => rfl
  | contact slave =>
    simp only [Fields.readSlot, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c => simp [clearContact_normalLambda]
  | staged slave =>
    simp only [Fields.readSlot, clearScratch]
    rw [listGet?_map_clearContact]
    cases listGet? f.contact slave with
    | none => rfl
    | some c =>
      simp only [Option.map_some, Option.bind_some]
      by_cases h : c.lambdaTrialValid = true
      · simp [clearContact, h]
      · simp [clearContact, h]
  | mortar slave =>
    simp only [Fields.readSlot, clearScratch]
    rw [listGet?_map_clearMortar]
    cases listGet? f.mortar slave with
    | none => rfl
    | some m => simp [clearMortar_lambda]



/-! ## 保存 -/

/-- 按方程号逐项换成稳定标识。任一方程没有稳定标识时保存失败：
    检查点不允许留下“无法在别的进程解析”的位置。 -/
def saveVectorAux (uidOf : Equation → Option DofKey) (i : Nat) :
    List Int → Option (List (DofKey × Int))
  | [] => some []
  | x :: xs =>
      match uidOf i, saveVectorAux uidOf (i + 1) xs with
      | some uid, some rest => some ((uid, x) :: rest)
      | _, _ => none

def saveVector (uidOf : Equation → Option DofKey) (v : List Int) : Option (List (DofKey × Int)) :=
  saveVectorAux uidOf 0 v

/-- 保存一个接触槽位。锚点面换成稳定面标识；没有锚点时不要求面下标可解析。 -/
def saveContact (k : SaveKeys) (i : Nat) (c : ContactNodeState) : Option SavedContact :=
  match k.contactOf i with
  | none => none
  | some key =>
      match (if c.anchored then k.faceOf i c.anchorFace else some 0) with
      | none => none
      | some face =>
          some { key := key
                 anchored := c.anchored
                 anchorFace := if c.anchored then some face else none
                 anchorWeights := c.anchorWeights
                 anchorOffset := c.anchorOffset
                 traction := c.traction
                 slipping := c.slipping
                 normalLambda := c.normalLambda }

def saveContactsAux (k : SaveKeys) (i : Nat) :
    List ContactNodeState → Option (List SavedContact)
  | [] => some []
  | c :: cs =>
      match saveContact k i c, saveContactsAux k (i + 1) cs with
      | some sc, some rest => some (sc :: rest)
      | _, _ => none

def saveContacts (k : SaveKeys) (cs : List ContactNodeState) : Option (List SavedContact) :=
  saveContactsAux k 0 cs

def saveMortarAux (k : SaveKeys) (i : Nat) : List MortarNodeState → Option (List SavedMortar)
  | [] => some []
  | m :: ms =>
      match k.mortarOf i, saveMortarAux k (i + 1) ms with
      | some uid, some rest => some ({ slave := uid, lambda := m.lambda } :: rest)
      | _, _ => none

def saveMortar (k : SaveKeys) (ms : List MortarNodeState) : Option (List SavedMortar) :=
  saveMortarAux k 0 ms

/-- 保存已接受状态。任一位置无法翻译成稳定标识时整个保存失败，不产生部分检查点。 -/
def save (k : SaveKeys) (f : Fields) : Option Checkpoint :=
  match saveVector k.uidOfEquation f.u, saveVector k.uidOfEquation f.v,
        saveVector k.uidOfEquation f.a,
        saveVector k.uidOfEquation f.nonlinear.previousU,
        saveContacts k f.contact, saveMortar k f.mortar with
  | some u, some v, some a, some prevU, some cs, some ms =>
      some { stamp := k.stamp, time := f.time
             increment := f.increment
             u := u
             v := v
             a := a
             elements := f.elements
             contact := cs
             mortar := ms
             control :=
               { nextDt := f.nonlinear.nextDt
                 consecutiveFastIncrements := f.nonlinear.consecutiveFastIncrements
                 previousDt := f.nonlinear.previousDt
                 previousU := prevU
                 hasPreviousIncrement := f.nonlinear.hasPreviousIncrement
                 fluxSum := f.nonlinear.fluxSum
                 fluxCount := f.nonlinear.fluxCount } }
  | _, _, _, _, _, _ => none

/-! ## 恢复 -/

/-- 按新问题的方程号逐项取回。任一方程解析不到稳定标识或检查点里没有该标识时失败。 -/
def rebuildVectorAux (saved : List (DofKey × Int)) (uidOf : Equation → Option DofKey) (i : Nat) :
    Nat → Option (List Int)
  | 0 => some []
  | n + 1 =>
      match uidOf i with
      | none => none
      | some uid =>
          match findBy Prod.fst saved uid, rebuildVectorAux saved uidOf (i + 1) n with
          | some (_, x), some rest => some (x :: rest)
          | _, _ => none

def rebuildVector (saved : List (DofKey × Int)) (uidOf : Equation → Option DofKey) (ndof : Nat) :
    Option (List Int) :=
  rebuildVectorAux saved uidOf 0 ndof

/-- 恢复一个接触槽位。稳定面标识换回新问题里的面下标。 -/
def restoreContact (r : RestoreKeys) (saved : List SavedContact) (key : ContactKey) :
    Option ContactNodeState :=
  match findBy SavedContact.key saved key with
  | none => none
  | some sc =>
      match (match sc.anchorFace with
             | none => some (-1)
             | some face => r.faceIndexOf key face) with
      | none => none
      | some faceIdx =>
          some { anchored := sc.anchored
                 anchorFace := faceIdx
                 anchorWeights := sc.anchorWeights
                 anchorOffset := sc.anchorOffset
                 traction := sc.traction
                 slipping := sc.slipping
                 normalLambda := sc.normalLambda
                 lambdaTrial := 0
                 lambdaTrialValid := false }

def rebuildContactsAux (r : RestoreKeys) (saved : List SavedContact) :
    List ContactKey → Option (List ContactNodeState)
  | [] => some []
  | key :: keys =>
      match restoreContact r saved key, rebuildContactsAux r saved keys with
      | some c, some rest => some (c :: rest)
      | _, _ => none

def rebuildContacts (r : RestoreKeys) (saved : List SavedContact) :
    Option (List ContactNodeState) :=
  rebuildContactsAux r saved r.contactSlots

def rebuildMortarAux (saved : List SavedMortar) : List ContactKey → Option (List MortarNodeState)
  | [] => some []
  | uid :: uids =>
      match findBy SavedMortar.slave saved uid, rebuildMortarAux saved uids with
      | some m, some rest => some ({ lambda := m.lambda, lambdaTrial := 0, trialValid := false } :: rest)
      | _, _ => none

def rebuildMortar (r : RestoreKeys) (saved : List SavedMortar) : Option (List MortarNodeState) :=
  rebuildMortarAux saved r.mortarSlots

def rebuildElementsAux (saved : List (Nat × ElementHistory)) :
    List Nat → Option (List (Nat × ElementHistory))
  | [] => some []
  | uid :: uids =>
      match findBy Prod.fst saved uid, rebuildElementsAux saved uids with
      | some (_, h), some rest => some ((uid, h) :: rest)
      | _, _ => none

def rebuildElements (r : RestoreKeys) (saved : List (Nat × ElementHistory)) :
    Option (List (Nat × ElementHistory)) :=
  rebuildElementsAux saved r.elementSlots

/-- 从检查点恢复已接受状态。`ndof` 是新离散问题的方程总数。
    任何一项无法解析时恢复失败：恢复要么完整，要么不发生。 -/
def restoreCheckpoint (r : RestoreKeys) (ndof : Nat) (cp : Checkpoint) : Option Fields :=
  match rebuildVector cp.u r.uidOfEquation ndof,
        rebuildVector cp.v r.uidOfEquation ndof,
        rebuildVector cp.a r.uidOfEquation ndof,
        rebuildVector cp.control.previousU r.uidOfEquation cp.control.previousU.length,
        rebuildElements r cp.elements,
        rebuildContacts r cp.contact,
        rebuildMortar r cp.mortar with
  | some u, some v, some a, some prevU, some els, some cs, some ms =>
      some { time := cp.time
             increment := cp.increment
             u := u
             v := v
             a := a
             elements := els
             contact := cs
             mortar := ms
             nonlinear :=
               { nextDt := cp.control.nextDt
                 consecutiveFastIncrements := cp.control.consecutiveFastIncrements
                 previousDt := cp.control.previousDt
                 previousU := prevU
                 hasPreviousIncrement := cp.control.hasPreviousIncrement
                 fluxSum := cp.control.fluxSum
                 fluxCount := cp.control.fluxCount } }
  | _, _, _, _, _, _, _ => none

/-! ## 形状前提 -/

/-- 已接受状态由 `bind()` 与提交边界维护的形状前提。
    这些是环境事实，模型把它们显式写出来而不是默认成立。 -/
structure Shape (f : Fields) : Prop where
  /-- `bind()` 把 u / v / a 分配成同样长度。 -/
  sizes : f.u.length = f.v.length ∧ f.u.length = f.a.length
  /-- 已接受状态里没有暂存乘子（03 的 `prepared_commit_no_staged`）。 -/
  noStagedOk : noStaged f = true
  /-- 单元历史的稳定标识两两不同（C++ 用 `unordered_map`，天然成立）。 -/
  elementKeys : (f.elements.map Prod.fst).Nodup

/-- 接触槽位的形状前提：没有锚点时面下标是 `-1`。C++ 不强制这条，
    模型把它列为恢复等价的前提（见 README 的“发现的设计问题”）。 -/
def ContactShape (cs : List ContactNodeState) : Prop :=
  ∀ c ∈ cs, c.anchored = false → c.anchorFace = -1

theorem Shape.clearScratch {f : Fields} (h : Shape f) : Shape (clearScratch f) :=
  ⟨h.sizes, noStaged_clearScratch h.noStagedOk, h.elementKeys⟩

end NovaFEA.Core
