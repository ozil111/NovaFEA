/-
  检查点与续算的保证（05 阶段）：
  保存-恢复往返、恢复状态无暂存乘子、恢复前后可观察等价、续算与连续求解一致、
  跨进程重编号下按稳定标识读数不变、不兼容问题被拒绝。

  约定：
  - “相容的离散问题”以显式前提给出：方程编号、单元集合、接触槽位顺序、面下标与
    mortar 槽位一一对应，且稳定键两两不同。
  - 环境（Newton / ALM / 写帧）由 `StepEnv` 给出，本文件不对它做任何假设，
    因此“Newton 必然收敛”不是任何定理的前提。
-/
import NovaFEA.Semantics.Restart
import NovaFEA.Semantics.Evaluate
import NovaFEA.Theorems.Progression

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 保存与恢复的分解 -/

theorem saveVectorAux_cons {uidOf : Equation → Option DofKey} {i : Nat} {x : Int}
    {xs : List Int} {l : List (DofKey × Int)}
    (hs : saveVectorAux uidOf i (x :: xs) = some l) :
    ∃ uid rest, uidOf i = some uid ∧ saveVectorAux uidOf (i + 1) xs = some rest ∧
      l = (uid, x) :: rest := by
  simp only [saveVectorAux] at hs
  cases h1 : uidOf i with
  | none => simp [h1] at hs
  | some uid =>
    cases h2 : saveVectorAux uidOf (i + 1) xs with
    | none => simp [h1, h2] at hs
    | some rest =>
      simp only [h1, h2, Option.some.injEq] at hs
      exact ⟨uid, rest, rfl, rfl, hs.symm⟩

theorem saveVectorAux_length {uidOf : Equation → Option DofKey} {i : Nat} {v : List Int}
    {l : List (DofKey × Int)} (hs : saveVectorAux uidOf i v = some l) : l.length = v.length := by
  induction v generalizing i l with
  | nil =>
    simp only [saveVectorAux, Option.some.injEq] at hs
    subst hs
    rfl
  | cons x xs ih =>
    obtain ⟨uid, rest, _, hrest, rfl⟩ := saveVectorAux_cons hs
    simp [ih hrest]

theorem saveContactsAux_cons {k : SaveKeys} {i : Nat} {c : ContactNodeState}
    {cs : List ContactNodeState} {l : List SavedContact}
    (hs : saveContactsAux k i (c :: cs) = some l) :
    ∃ sc rest, saveContact k i c = some sc ∧ saveContactsAux k (i + 1) cs = some rest ∧
      l = sc :: rest := by
  simp only [saveContactsAux] at hs
  cases h1 : saveContact k i c with
  | none => simp [h1] at hs
  | some sc =>
    cases h2 : saveContactsAux k (i + 1) cs with
    | none => simp [h1, h2] at hs
    | some rest =>
      simp only [h1, h2, Option.some.injEq] at hs
      exact ⟨sc, rest, rfl, rfl, hs.symm⟩

theorem saveMortarAux_cons {k : SaveKeys} {i : Nat} {m : MortarNodeState}
    {ms : List MortarNodeState} {l : List SavedMortar}
    (hs : saveMortarAux k i (m :: ms) = some l) :
    ∃ uid rest, k.mortarOf i = some uid ∧ saveMortarAux k (i + 1) ms = some rest ∧
      l = { slave := uid, lambda := m.lambda } :: rest := by
  simp only [saveMortarAux] at hs
  cases h1 : k.mortarOf i with
  | none => simp [h1] at hs
  | some uid =>
    cases h2 : saveMortarAux k (i + 1) ms with
    | none => simp [h1, h2] at hs
    | some rest =>
      simp only [h1, h2, Option.some.injEq] at hs
      exact ⟨uid, rest, rfl, rfl, hs.symm⟩

theorem save_spec {k : SaveKeys} {f : Fields} {cp : Checkpoint} (hs : save k f = some cp) :
    ∃ u v a prevU cs ms,
      saveVector k.uidOfEquation f.u = some u ∧
      saveVector k.uidOfEquation f.v = some v ∧
      saveVector k.uidOfEquation f.a = some a ∧
      saveVector k.uidOfEquation f.nonlinear.previousU = some prevU ∧
      saveContacts k f.contact = some cs ∧
      saveMortar k f.mortar = some ms ∧
      cp.time = f.time ∧ cp.increment = f.increment ∧
      cp.u = u ∧ cp.v = v ∧ cp.a = a ∧ cp.elements = f.elements ∧
      cp.contact = cs ∧ cp.mortar = ms ∧
      cp.control.nextDt = f.nonlinear.nextDt ∧
      cp.control.consecutiveFastIncrements = f.nonlinear.consecutiveFastIncrements ∧
      cp.control.previousDt = f.nonlinear.previousDt ∧
      cp.control.previousU = prevU ∧
      cp.control.hasPreviousIncrement = f.nonlinear.hasPreviousIncrement ∧
      cp.control.fluxSum = f.nonlinear.fluxSum ∧
      cp.control.fluxCount = f.nonlinear.fluxCount := by
  unfold save at hs
  split at hs
  · simp only [Option.some.injEq] at hs
    cases hs
    exact ⟨_, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption,
      by assumption, by assumption, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
      rfl, rfl, rfl, rfl, rfl⟩
  · simp at hs

theorem restore_spec {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint} {f : Fields}
    (hr : restoreCheckpoint r ndof cp = some f) :
    ∃ u v a prevU els cs ms,
      rebuildVector cp.u r.uidOfEquation ndof = some u ∧
      rebuildVector cp.v r.uidOfEquation ndof = some v ∧
      rebuildVector cp.a r.uidOfEquation ndof = some a ∧
      rebuildVector cp.control.previousU r.uidOfEquation cp.control.previousU.length = some prevU ∧
      rebuildElements r cp.elements = some els ∧
      rebuildContacts r cp.contact = some cs ∧
      rebuildMortar r cp.mortar = some ms ∧
      f.time = cp.time ∧ f.increment = cp.increment ∧
      f.u = u ∧ f.v = v ∧ f.a = a ∧ f.elements = els ∧ f.contact = cs ∧ f.mortar = ms ∧
      f.nonlinear.nextDt = cp.control.nextDt ∧
      f.nonlinear.consecutiveFastIncrements = cp.control.consecutiveFastIncrements ∧
      f.nonlinear.previousDt = cp.control.previousDt ∧
      f.nonlinear.previousU = prevU ∧
      f.nonlinear.hasPreviousIncrement = cp.control.hasPreviousIncrement ∧
      f.nonlinear.fluxSum = cp.control.fluxSum ∧
      f.nonlinear.fluxCount = cp.control.fluxCount := by
  unfold restoreCheckpoint at hr
  split at hr
  · simp only [Option.some.injEq] at hr
    cases hr
    exact ⟨_, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption,
      by assumption, by assumption, by assumption, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
      rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · simp at hr

/-! ## 分量往返：向量 -/

/-- 保存下来的向量按新编号逐项取回。`uidOf'` 与 `uidOf` 在本次范围内给出同一稳定标识。 -/
theorem rebuildVectorAux_of_save {uidOf uidOf' : Equation → Option DofKey} {i : Nat}
    {v : List Int} {l saved : List (DofKey × Int)}
    (hs : saveVectorAux uidOf i v = some l)
    (hsub : ∀ p ∈ l, p ∈ saved)
    (hnodup : (saved.map Prod.fst).Nodup)
    (heq : ∀ j, j < v.length → uidOf' (i + j) = uidOf (i + j))
    (hinj : ∀ a b, a < v.length → b < v.length → uidOf (i + a) = uidOf (i + b) → a = b) :
    rebuildVectorAux saved uidOf' i v.length = some v := by
  induction v generalizing i l with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨uid, rest, huid, hrest, rfl⟩ := saveVectorAux_cons hs
    have hmem : (uid, x) ∈ saved := hsub (uid, x) (by simp)
    have hfind : findBy Prod.fst saved uid = some (uid, x) :=
      findBy_of_mem hnodup hmem
    have ih' : rebuildVectorAux saved uidOf' (i + 1) xs.length = some xs := by
      apply ih hrest
      · intro p hp
        exact hsub p (List.mem_cons_of_mem (uid, x) hp)
      · intro j hj
        have := heq (j + 1) (by simp; omega)
        have e : i + 1 + j = i + (j + 1) := by omega
        rw [e]
        exact this
      · intro a b ha hb h
        have h' : uidOf (i + (a + 1)) = uidOf (i + (b + 1)) := by
          have e1 : i + (a + 1) = i + 1 + a := by omega
          have e2 : i + (b + 1) = i + 1 + b := by omega
          rw [e1, e2]
          exact h
        have hab := hinj (a + 1) (b + 1) (by simp; omega) (by simp; omega) h'
        omega
    have heq0 : uidOf' i = some uid := by
      have := heq 0 (by simp)
      simpa [huid] using this
    simp only [List.length_cons, rebuildVectorAux]
    rw [heq0]
    simp only [hfind, ih']

theorem rebuildVector_of_save {uidOf uidOf' : Equation → Option DofKey} {v : List Int}
    {l saved : List (DofKey × Int)}
    (hs : saveVector uidOf v = some l)
    (hsub : ∀ p ∈ l, p ∈ saved)
    (hnodup : (saved.map Prod.fst).Nodup)
    (heq : ∀ j, j < v.length → uidOf' j = uidOf j)
    (hinj : ∀ a b, a < v.length → b < v.length → uidOf a = uidOf b → a = b) :
    rebuildVector saved uidOf' v.length = some v := by
  unfold saveVector rebuildVector at *
  apply rebuildVectorAux_of_save hs hsub hnodup
  · intro j hj
    have := heq j hj
    simpa using this
  · intro a b ha hb h
    rw [Nat.zero_add, Nat.zero_add] at h
    exact hinj a b ha hb h

/-! ## 分量往返：单元历史 -/

theorem findBy_cons_of_ne {α β : Type} [DecidableEq β] {key : α → β} (x : α) (xs : List α)
    (k : β) (h : k ≠ key x) : findBy key (x :: xs) k = findBy key xs k := by
  simp [findBy, Ne.symm h]

theorem rebuildElementsAux_cons_of_not_mem (e : Nat × ElementHistory)
    (saved : List (Nat × ElementHistory)) (slots : List Nat)
    (h : ∀ uid ∈ slots, uid ≠ e.1) :
    rebuildElementsAux (e :: saved) slots = rebuildElementsAux saved slots := by
  induction slots with
  | nil => rfl
  | cons uid rest ih =>
    have hne : uid ≠ e.1 := h uid List.mem_cons_self
    have hfind : findBy Prod.fst (e :: saved) uid = findBy Prod.fst saved uid :=
      findBy_cons_of_ne e saved uid hne
    have ih' := ih (fun u hu => h u (List.mem_cons_of_mem uid hu))
    simp only [rebuildElementsAux, hfind, ih']

theorem rebuildElementsAux_self (saved : List (Nat × ElementHistory))
    (hnodup : (saved.map Prod.fst).Nodup) :
    rebuildElementsAux saved (saved.map Prod.fst) = some saved := by
  induction saved with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨uid, h⟩
    simp only [List.map_cons, List.nodup_cons] at hnodup
    have hfind : findBy Prod.fst ((uid, h) :: rest) uid = some (uid, h) := by
      simp [findBy]
    have htail : rebuildElementsAux ((uid, h) :: rest) (rest.map Prod.fst) =
        rebuildElementsAux rest (rest.map Prod.fst) :=
      rebuildElementsAux_cons_of_not_mem (uid, h) rest (rest.map Prod.fst)
        (fun u hu heq => by
          have hu' : u = uid := heq
          rw [hu'] at hu
          exact hnodup.1 hu)
    have ih' : rebuildElementsAux rest (rest.map Prod.fst) = some rest := ih hnodup.2
    simp only [rebuildElementsAux, List.map_cons, hfind, htail, ih']

/-! ## 分量往返：mortar 乘子 -/

theorem restoredMortar_eq_clearMortar (m : MortarNodeState) (hns : m.trialValid = false) :
    ({ lambda := m.lambda, lambdaTrial := 0, trialValid := false } : MortarNodeState) =
      clearMortar m := by
  unfold clearMortar
  rw [hns]
  simp only [Bool.false_eq_true, ↓reduceIte]

theorem rebuildMortarAux_of_save {k : SaveKeys} {i : Nat} {ms : List MortarNodeState}
    {l saved : List SavedMortar} {slots : List ContactKey}
    (hs : saveMortarAux k i ms = some l)
    (hsub : ∀ sm ∈ l, sm ∈ saved)
    (hnodup : (saved.map SavedMortar.slave).Nodup)
    (hslots : slots = l.map SavedMortar.slave)
    (hns : ∀ m ∈ ms, m.trialValid = false) :
    rebuildMortarAux saved slots = some (ms.map clearMortar) := by
  induction ms generalizing i l slots with
  | nil =>
    simp only [saveMortarAux, Option.some.injEq] at hs
    subst hs
    subst hslots
    rfl
  | cons m rest ih =>
    obtain ⟨uid, l', huid, hrest, rfl⟩ := saveMortarAux_cons hs
    have hmem : ({ slave := uid, lambda := m.lambda } : SavedMortar) ∈ saved :=
      hsub _ List.mem_cons_self
    have hfind : findBy SavedMortar.slave saved uid =
        some { slave := uid, lambda := m.lambda } := by
      have := findBy_of_mem (l := saved) (x := ({ slave := uid, lambda := m.lambda } : SavedMortar))
        hnodup hmem
      simpa using this
    subst hslots
    have ih' : rebuildMortarAux saved (l'.map SavedMortar.slave) =
        some (rest.map clearMortar) := by
      apply ih hrest
      · intro sm hsm
        exact hsub sm (List.mem_cons_of_mem _ hsm)
      · rfl
      · intro m' hm'
        exact hns m' (List.mem_cons_of_mem m hm')
    simp only [rebuildMortarAux, List.map_cons, hfind, ih',
      restoredMortar_eq_clearMortar m (hns m List.mem_cons_self)]

/-! ## 分量往返：接触历史 -/

/-- 单个接触槽位：保存后按稳定键取回，得到规范化的原条目。 -/
theorem restoreContact_saveContact {k : SaveKeys} {r : RestoreKeys} {i : Nat}
    {c : ContactNodeState} {sc : SavedContact} {saved : List SavedContact}
    (hs : saveContact k i c = some sc)
    (hfind : findBy SavedContact.key saved sc.key = some sc)
    (hface : c.anchored = true → ∀ face, sc.anchorFace = some face →
      r.faceIndexOf sc.key face = some c.anchorFace)
    (hshape : c.anchored = false → c.anchorFace = -1)
    (hns : c.lambdaTrialValid = false) :
    restoreContact r saved sc.key = some (clearContact c) := by
  unfold saveContact at hs
  cases hk : k.contactOf i with
  | none => simp [hk] at hs
  | some key =>
    by_cases ha : c.anchored = true
    · simp only [hk, ha, ↓reduceIte] at hs
      cases hf : k.faceOf i c.anchorFace with
      | none => simp [hf] at hs
      | some face =>
        simp only [hf, Option.some.injEq] at hs
        subst hs
        have hface' : r.faceIndexOf key face = some c.anchorFace := hface ha face rfl
        unfold restoreContact
        rw [hfind]
        simp only [hface']
        unfold clearContact
        rw [hns]
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases c
        dsimp only [] at *
        simp [ha]
    · have ha' : c.anchored = false := by
        cases hv : c.anchored
        · rfl
        · exact False.elim (ha (by simp [hv]))
      have hfi : c.anchorFace = -1 := hshape ha'
      have hfaceopt : (if c.anchored then k.faceOf i c.anchorFace else some 0) = some 0 := by
        simp [ha']
      rw [hk, hfaceopt] at hs
      dsimp only [] at hs
      simp only [Option.some.injEq] at hs
      subst hs
      unfold restoreContact
      rw [hfind]
      simp only [ha']
      unfold clearContact
      rw [hns]
      simp only [Bool.false_eq_true, ↓reduceIte]
      cases c
      dsimp only [] at *
      simp [ha', hfi]

theorem rebuildContactsAux_of_save {k : SaveKeys} {r : RestoreKeys} {i : Nat}
    {cs : List ContactNodeState} {l saved : List SavedContact} {keys : List ContactKey}
    (hs : saveContactsAux k i cs = some l)
    (hsub : ∀ sc ∈ l, sc ∈ saved)
    (hnodup : (saved.map SavedContact.key).Nodup)
    (hkeys : keys = l.map SavedContact.key)
    (hfaces : ∀ j (_hj : j < cs.length) (c : ContactNodeState) (_hc : cs[j]? = some c)
      (sc : SavedContact) (_hsc : saveContact k (i + j) c = some sc),
      c.anchored = true → ∀ face, sc.anchorFace = some face →
        r.faceIndexOf sc.key face = some c.anchorFace)
    (hshape : ContactShape cs)
    (hns : ∀ c ∈ cs, c.lambdaTrialValid = false) :
    rebuildContactsAux r saved keys = some (cs.map clearContact) := by
  induction cs generalizing i l keys with
  | nil =>
    simp only [saveContactsAux, Option.some.injEq] at hs
    subst hs
    subst hkeys
    rfl
  | cons c rest ih =>
    obtain ⟨sc, l', hsc, hrest, rfl⟩ := saveContactsAux_cons hs
    have hmem : sc ∈ saved := hsub sc List.mem_cons_self
    have hfind : findBy SavedContact.key saved sc.key = some sc := by
      have := findBy_of_mem (l := saved) (x := sc) hnodup hmem
      simpa using this
    have hcshape : c.anchored = false → c.anchorFace = -1 := hshape c List.mem_cons_self
    have hcns : c.lambdaTrialValid = false := hns c List.mem_cons_self
    have hfaces0 : c.anchored = true → ∀ face, sc.anchorFace = some face →
        r.faceIndexOf sc.key face = some c.anchorFace := by
      intro ha face hf
      exact hfaces 0 (by simp) c (by simp) sc hsc ha face hf
    have hrestore : restoreContact r saved sc.key = some (clearContact c) :=
      restoreContact_saveContact hsc hfind hfaces0 hcshape hcns
    subst hkeys
    have ih' : rebuildContactsAux r saved (l'.map SavedContact.key) =
        some (rest.map clearContact) := by
      apply ih hrest
      · intro sc' hsc'
        exact hsub sc' (List.mem_cons_of_mem sc hsc')
      · rfl
      · intro j hj c' hc' sc' hsc' ha face hf
        exact hfaces (j + 1) (by simp; omega) c' (by simp [hc']) sc'
          (by rw [show i + (j + 1) = i + 1 + j by omega]; exact hsc') ha face hf
      · intro c' hc'
        exact hshape c' (List.mem_cons_of_mem c hc')
      · intro c' hc'
        exact hns c' (List.mem_cons_of_mem c hc')
    simp only [rebuildContactsAux, List.map_cons, hrestore, ih']

/-! ## 恢复出的状态里没有暂存乘子 -/

theorem rebuildContactsAux_noStaged (r : RestoreKeys) (saved : List SavedContact) :
    ∀ (keys : List ContactKey) (cs : List ContactNodeState),
      rebuildContactsAux r saved keys = some cs → ∀ c ∈ cs, c.lambdaTrialValid = false := by
  intro keys
  induction keys with
  | nil =>
    intro cs h
    simp only [rebuildContactsAux, Option.some.injEq] at h
    subst h
    intro c hc
    nomatch hc
  | cons key rest ih =>
    intro cs h
    simp only [rebuildContactsAux] at h
    cases h1 : restoreContact r saved key with
    | none => simp [h1] at h
    | some c₀ =>
      cases h2 : rebuildContactsAux r saved rest with
      | none => simp [h1, h2] at h
      | some tail =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        intro c hc
        rcases List.mem_cons.mp hc with rfl | htail
        · unfold restoreContact at h1
          split at h1
          · simp at h1
          · next sc _ =>
            split at h1
            · simp at h1
            · next faceIdx _ =>
              simp only [Option.some.injEq] at h1
              rw [← h1]
        · exact ih tail h2 c htail

theorem rebuildMortarAux_noStaged (saved : List SavedMortar) :
    ∀ (slots : List ContactKey) (ms : List MortarNodeState),
      rebuildMortarAux saved slots = some ms → ∀ m ∈ ms, m.trialValid = false := by
  intro slots
  induction slots with
  | nil =>
    intro ms h
    simp only [rebuildMortarAux, Option.some.injEq] at h
    subst h
    intro m hm
    nomatch hm
  | cons uid rest ih =>
    intro ms h
    simp only [rebuildMortarAux] at h
    cases h1 : findBy SavedMortar.slave saved uid with
    | none => simp [h1] at h
    | some sm =>
      cases h2 : rebuildMortarAux saved rest with
      | none => simp [h1, h2] at h
      | some tail =>
        simp only [h1, h2, Option.some.injEq] at h
        subst h
        intro m hm
        rcases List.mem_cons.mp hm with rfl | htail
        · rfl
        · exact ih tail h2 m htail

/-- 恢复出的已接受状态里没有任何暂存乘子：检查点不保存它们。 -/
theorem restore_noStaged {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint} {f : Fields}
    (h : restoreCheckpoint r ndof cp = some f) : noStaged f = true := by
  obtain ⟨u, v, a, prevU, els, cs, ms, _, _, _, _, _, hcs, hms, _, _, _, _, _, _, hfcs, hfms,
    _, _, _, _, _, _, _⟩ := restore_spec h
  unfold noStaged
  rw [hfcs, hfms]
  simp only [Bool.and_eq_true]
  refine ⟨?_, ?_⟩
  · rw [List.all_eq_true]
    intro c hc
    have hflag := rebuildContactsAux_noStaged r cp.contact r.contactSlots cs hcs c hc
    rw [hflag]
    rfl
  · rw [List.all_eq_true]
    intro m hm
    have hflag := rebuildMortarAux_noStaged cp.mortar r.mortarSlots ms hms m hm
    rw [hflag]
    rfl

/-! ## 保存-恢复往返 -/

theorem noStaged_contact {f : Fields} (h : noStaged f = true) :
    ∀ c ∈ f.contact, c.lambdaTrialValid = false := by
  unfold noStaged at h
  have hall := (Bool.and_eq_true _ _).mp h |>.1
  rw [List.all_eq_true] at hall
  intro c hc
  have hflag := hall c hc
  cases hv : c.lambdaTrialValid
  · rfl
  · rw [hv] at hflag
    simp at hflag

theorem noStaged_mortar {f : Fields} (h : noStaged f = true) :
    ∀ m ∈ f.mortar, m.trialValid = false := by
  unfold noStaged at h
  have hall := (Bool.and_eq_true _ _).mp h |>.2
  rw [List.all_eq_true] at hall
  intro m hm
  have hflag := hall m hm
  cases hv : m.trialValid
  · rfl
  · rw [hv] at hflag
    simp at hflag

/-- 保存-恢复往返：相容的离散问题下，恢复出的状态恰是原已接受状态的规范化形式
    （即只把无效暂存乘子的废弃数值清零）。 -/
theorem restore_save {k : SaveKeys} {r : RestoreKeys} {ndof : Nat} {f : Fields}
    {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (hndof : ndof = f.u.length)
    (heqs : ∀ i, r.uidOfEquation i = k.uidOfEquation i)
    (huinj : ∀ i j, i < ndof → j < ndof → k.uidOfEquation i = k.uidOfEquation j → i = j)
    (hprev_le : f.nonlinear.previousU.length ≤ ndof)
    (hukeys : (cp.u.map Prod.fst).Nodup)
    (hvkeys : (cp.v.map Prod.fst).Nodup)
    (hakeys : (cp.a.map Prod.fst).Nodup)
    (hpkeys : (cp.control.previousU.map Prod.fst).Nodup)
    (helems : r.elementSlots = f.elements.map Prod.fst)
    (hslots : r.contactSlots = cp.contact.map SavedContact.key)
    (hmortars : r.mortarSlots = cp.mortar.map SavedMortar.slave)
    (hckeys : (cp.contact.map SavedContact.key).Nodup)
    (hmkeys : (cp.mortar.map SavedMortar.slave).Nodup)
    (hfaces : ∀ j (_hj : j < f.contact.length) (c : ContactNodeState) (_hc : f.contact[j]? = some c)
      (sc : SavedContact) (_hsc : saveContact k j c = some sc),
      c.anchored = true → ∀ face, sc.anchorFace = some face →
        r.faceIndexOf sc.key face = some c.anchorFace) :
    f' = clearScratch f := by
  obtain ⟨u, v, a, prevU, cs, ms, hu, hv, ha, hprev, hcs, hms, htime, hincr, hcu, hcv, hca,
    hel, hcc, hcm, hndt, hfast, hpdt, hprevU, hhasp, hfs, hfc⟩ := save_spec hsave
  obtain ⟨u', v', a', prevU', els', cs', ms', hu', hv', ha', hprevU', hels', hcs', hms',
    hftime, hfincr, hfu, hfv, hfa, hfels, hfcs, hfms, hfndt, hffast, hfpdt, hfprevU,
    hfhasp, hffs, hffc⟩ := restore_spec hrestore
  have hns_c : ∀ c ∈ f.contact, c.lambdaTrialValid = false := noStaged_contact hshape.noStagedOk
  have hns_m : ∀ m ∈ f.mortar, m.trialValid = false := noStaged_mortar hshape.noStagedOk
  have hukeys' : (u.map Prod.fst).Nodup := by rw [← hcu]; exact hukeys
  have hvkeys' : (v.map Prod.fst).Nodup := by rw [← hcv]; exact hvkeys
  have hakeys' : (a.map Prod.fst).Nodup := by rw [← hca]; exact hakeys
  have hpkeys' : (prevU.map Prod.fst).Nodup := by rw [← hprevU]; exact hpkeys
  have hsz1 : f.v.length = ndof := by rw [hndof]; exact hshape.sizes.1.symm
  have hsz2 : f.a.length = ndof := by rw [hndof]; exact hshape.sizes.2.symm
  -- u
  have hu_r : rebuildVector cp.u r.uidOfEquation ndof = some f.u := by
    rw [hcu, hndof]
    exact rebuildVector_of_save hu (fun _ hp => hp) hukeys'
      (fun j _ => heqs j) (fun i j hi hj h => huinj i j (by omega) (by omega) h)
  have hu_eq : u' = f.u := Option.some.inj (hu'.symm.trans hu_r)
  -- v / a（`bind()` 保证三者等长）
  have hv_r : rebuildVector cp.v r.uidOfEquation ndof = some f.v := by
    rw [hcv, hndof, hshape.sizes.1]
    exact rebuildVector_of_save hv (fun _ hp => hp) hvkeys'
      (fun j _ => heqs j)
      (fun i j hi hj h => huinj i j (by omega) (by omega) h)
  have hv_eq : v' = f.v := Option.some.inj (hv'.symm.trans hv_r)
  have ha_r : rebuildVector cp.a r.uidOfEquation ndof = some f.a := by
    rw [hca, hndof, hshape.sizes.2]
    exact rebuildVector_of_save ha (fun _ hp => hp) hakeys'
      (fun j _ => heqs j)
      (fun i j hi hj h => huinj i j (by omega) (by omega) h)
  have ha_eq : a' = f.a := Option.some.inj (ha'.symm.trans ha_r)
  -- previousU
  have hprev_len : prevU.length = f.nonlinear.previousU.length := saveVectorAux_length hprev
  have hprev_r : rebuildVector cp.control.previousU r.uidOfEquation
      cp.control.previousU.length = some f.nonlinear.previousU := by
    rw [hprevU, hprev_len]
    exact rebuildVector_of_save hprev (fun _ hp => hp) hpkeys'
      (fun j _ => heqs j)
      (fun i j hi hj h => huinj i j (by omega) (by omega) h)
  have hprev_eq : prevU' = f.nonlinear.previousU := Option.some.inj (hprevU'.symm.trans hprev_r)
  -- 单元历史
  have hels_r : rebuildElements r cp.elements = some f.elements := by
    unfold rebuildElements
    rw [hel, helems]
    exact rebuildElementsAux_self f.elements hshape.elementKeys
  have hels_eq : els' = f.elements := Option.some.inj (hels'.symm.trans hels_r)
  -- 接触历史
  have hcs_r : rebuildContacts r cp.contact = some (f.contact.map clearContact) := by
    unfold rebuildContacts
    rw [hcc] at hckeys ⊢
    have hcs' : saveContactsAux k 0 f.contact = some cs := hcs
    apply rebuildContactsAux_of_save hcs' (fun _ hmem => hmem) hckeys
      (by rw [hslots, hcc])
      (fun j hj c hc sc hsc ha face hf =>
        hfaces j hj c hc sc (by simpa using hsc) ha face hf)
      hcshape hns_c
  have hcs_eq : cs' = f.contact.map clearContact := Option.some.inj (hcs'.symm.trans hcs_r)
  -- mortar 乘子
  have hms_r : rebuildMortar r cp.mortar = some (f.mortar.map clearMortar) := by
    unfold rebuildMortar
    rw [hcm] at hmkeys ⊢
    have hms' : saveMortarAux k 0 f.mortar = some ms := hms
    apply rebuildMortarAux_of_save hms' (fun _ hmem => hmem) hmkeys
      (by rw [hmortars, hcm]) hns_m
  have hms_eq : ms' = f.mortar.map clearMortar := Option.some.inj (hms'.symm.trans hms_r)
  -- 组装
  have hnl : f'.nonlinear = f.nonlinear := by
    cases h1 : f'.nonlinear with
    | mk a1 a2 a3 a4 a5 a6 a7 =>
      cases h2 : f.nonlinear with
      | mk b1 b2 b3 b4 b5 b6 b7 =>
        rw [h1] at hfndt hffast hfpdt hfprevU hfhasp hffs hffc
        rw [h2] at hndt hfast hpdt hhasp hfs hfc hprev_eq
        simp only [NonlinearIncrementState.mk.injEq]
        exact ⟨hfndt.trans hndt, hffast.trans hfast, hfpdt.trans hpdt,
          hfprevU.trans hprev_eq, hfhasp.trans hhasp, hffs.trans hfs, hffc.trans hfc⟩
  unfold clearScratch
  cases f'
  simp only [Fields.mk.injEq]
  refine ⟨hftime.trans htime, hfincr.trans hincr, hfu.trans hu_eq, hfv.trans hv_eq,
    hfa.trans ha_eq, hfels.trans hels_eq, hfcs.trans hcs_eq, hfms.trans hms_eq, hnl⟩

/-! ## 相容的离散问题 -/

/-- 稳定键唯一性检查展开成各分量的 `Nodup`。 -/
theorem checkpointKeysUnique_nodup {cp : Checkpoint} (h : checkpointKeysUnique cp = true) :
    (cp.u.map Prod.fst).Nodup ∧ (cp.v.map Prod.fst).Nodup ∧ (cp.a.map Prod.fst).Nodup ∧
      (cp.control.previousU.map Prod.fst).Nodup ∧ (cp.elements.map Prod.fst).Nodup ∧
      (cp.contact.map SavedContact.key).Nodup ∧ (cp.mortar.map SavedMortar.slave).Nodup := by
  unfold checkpointKeysUnique at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.1, h.1.1.1.1.1.2, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-- 保存键映射与恢复键映射描述同一个离散问题：方程编号一一对应、槽位顺序一致、
    面下标互为逆、稳定键两两不同。 -/
structure Compatible (k : SaveKeys) (r : RestoreKeys) (ndof : Nat) (f : Fields)
    (cp : Checkpoint) : Prop where
  ndofEq : ndof = f.u.length
  equations : ∀ i, r.uidOfEquation i = k.uidOfEquation i
  injective : ∀ i j, i < ndof → j < ndof → k.uidOfEquation i = k.uidOfEquation j → i = j
  previousU : f.nonlinear.previousU.length ≤ ndof
  elements : r.elementSlots = f.elements.map Prod.fst
  contactSlots : r.contactSlots = cp.contact.map SavedContact.key
  mortarSlots : r.mortarSlots = cp.mortar.map SavedMortar.slave
  faces : ∀ j (_hj : j < f.contact.length) (c : ContactNodeState) (_hc : f.contact[j]? = some c)
    (sc : SavedContact) (_hsc : saveContact k j c = some sc),
    c.anchored = true → ∀ face, sc.anchorFace = some face →
      r.faceIndexOf sc.key face = some c.anchorFace

/-- 保存-恢复往返（打包形式）。 -/
theorem restart_restores {k : SaveKeys} {r : RestoreKeys} {ndof : Nat} {f : Fields}
    {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (huniq : checkpointKeysUnique cp = true)
    (hcompat : Compatible k r ndof f cp) : f' = clearScratch f := by
  obtain ⟨hu, hv, ha, hp, _, hck, hmk⟩ := checkpointKeysUnique_nodup huniq
  exact restore_save hshape hcshape hsave hrestore hcompat.ndofEq hcompat.equations
    hcompat.injective hcompat.previousU hu hv ha hp hcompat.elements hcompat.contactSlots
    hcompat.mortarSlots hck hmk hcompat.faces

/-! ## 恢复前后可观察等价 -/

/-- 恢复出的状态与原已接受状态对任何字段的观察值都相同。 -/
theorem restart_observe_eq {k : SaveKeys} {r : RestoreKeys} {ndof : Nat} {f : Fields}
    {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (huniq : checkpointKeysUnique cp = true)
    (hcompat : Compatible k r ndof f cp) (field : FieldRef) :
    f'.observe field = f.observe field := by
  rw [restart_restores hshape hcshape hsave hrestore huniq hcompat]
  exact observe_clearScratch f field

/-- 恢复出的状态与原已接受状态在所有槽位上的读数相同（算子读取的历史不变）。 -/
theorem restart_readSlot_eq {k : SaveKeys} {r : RestoreKeys} {ndof : Nat} {f : Fields}
    {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (huniq : checkpointKeysUnique cp = true)
    (hcompat : Compatible k r ndof f cp) (sl : Slot) :
    f'.readSlot sl = f.readSlot sl := by
  rw [restart_restores hshape hcshape hsave hrestore huniq hcompat]
  exact readSlot_clearScratch f sl

/-! ## 续算与连续求解一致 -/

/-- 从检查点恢复后的完整分析流程，与从原状态的规范化形式继续求解逐步相同。
    环境（Newton / ALM / 写帧）与预算都是任意参数：等价对任何后续输入成立。 -/
theorem resume_continues_normalized {k : SaveKeys} {r : RestoreKeys} {ndof : Nat} {f : Fields}
    {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (huniq : checkpointKeysUnique cp = true)
    (hcompat : Compatible k r ndof f cp)
    (c : Control) (env : StepEnv) (maxOuter stepFuel incFuel : Nat) (s : RunState) (ledger : Ledger) :
    runAnalysisAux c env maxOuter stepFuel incFuel
        { state := seed (reset s) f', ledger := ledger } =
      runAnalysisAux c env maxOuter stepFuel incFuel
        { state := seed (reset s) (clearScratch f), ledger := ledger } := by
  rw [restart_restores hshape hcshape hsave hrestore huniq hcompat]

/-- 已接受状态本身是规范化形式时（无效暂存数值已经为零），从检查点恢复后的续算
    与原状态继续求解完全相同。 -/
theorem resume_equivalent_of_normalized {k : SaveKeys} {r : RestoreKeys} {ndof : Nat}
    {f : Fields} {cp : Checkpoint} {f' : Fields}
    (hshape : Shape f) (hcshape : ContactShape f.contact)
    (hsave : save k f = some cp) (hrestore : restoreCheckpoint r ndof cp = some f')
    (huniq : checkpointKeysUnique cp = true)
    (hcompat : Compatible k r ndof f cp) (hnorm : clearScratch f = f)
    (c : Control) (env : StepEnv) (maxOuter stepFuel incFuel : Nat) (s : RunState) (ledger : Ledger) :
    runAnalysisAux c env maxOuter stepFuel incFuel
        { state := seed (reset s) f', ledger := ledger } =
      runAnalysisAux c env maxOuter stepFuel incFuel
        { state := seed (reset s) f, ledger := ledger } := by
  rw [resume_continues_normalized hshape hcshape hsave hrestore huniq hcompat, hnorm]

/-! ## 规范化不改变任何声明的读取 -/

theorem candidateDt_clearScratch (c : Control) (f : Fields) :
    c.candidateDt (clearScratch f) = c.candidateDt f := rfl

theorem finished_clearScratch (c : Control) (f : Fields) :
    c.finished (clearScratch f) = c.finished f := rfl

theorem initialGuess_clearScratch (c : Control) (f : Fields) (dt : Int) :
    initialGuess c (clearScratch f) dt = initialGuess c f dt := rfl

theorem sameSize_clearScratch (f t : Fields) :
    sameSize (clearScratch f) (clearScratch t) = sameSize f t := rfl

theorem clipStep_clearScratch (c : Control) (f : Fields) (dt : Int) :
    c.clipStep (clearScratch f).time dt = c.clipStep f.time dt := rfl

/-! ## 不兼容的问题被拒绝 -/

theorem rebuildVectorAux_none_of_missing (saved : List (DofKey × Int))
    (uidOf : Equation → Option DofKey) (i n : Nat) (uid : DofKey)
    (huid : uidOf i = some uid) (hmiss : findBy Prod.fst saved uid = none) :
    rebuildVectorAux saved uidOf i (n + 1) = none := by
  simp [rebuildVectorAux, huid, hmiss]

theorem rebuildContactsAux_none_of_missing (r : RestoreKeys) (saved : List SavedContact) :
    ∀ (keys : List ContactKey) (key : ContactKey), key ∈ keys →
      findBy SavedContact.key saved key = none → rebuildContactsAux r saved keys = none := by
  intro keys
  induction keys with
  | nil =>
    intro key hmem
    nomatch hmem
  | cons k rest ih =>
    intro key hmem hmiss
    rcases List.mem_cons.mp hmem with rfl | htail
    · simp [rebuildContactsAux, restoreContact, hmiss]
    · simp only [rebuildContactsAux]
      rw [ih key htail hmiss]
      cases restoreContact r saved k <;> rfl

theorem rebuildMortarAux_none_of_missing (saved : List SavedMortar) :
    ∀ (slots : List ContactKey) (uid : ContactKey), uid ∈ slots →
      findBy SavedMortar.slave saved uid = none → rebuildMortarAux saved slots = none := by
  intro slots
  induction slots with
  | nil =>
    intro uid hmem
    nomatch hmem
  | cons u rest ih =>
    intro uid hmem hmiss
    rcases List.mem_cons.mp hmem with rfl | htail
    · simp [rebuildMortarAux, hmiss]
    · simp only [rebuildMortarAux]
      rw [ih uid htail hmiss]
      cases findBy SavedMortar.slave saved u <;> rfl

theorem rebuildElementsAux_none_of_missing (saved : List (Nat × ElementHistory)) :
    ∀ (slots : List Nat) (uid : Nat), uid ∈ slots →
      findBy Prod.fst saved uid = none → rebuildElementsAux saved slots = none := by
  intro slots
  induction slots with
  | nil =>
    intro uid hmem
    nomatch hmem
  | cons u rest ih =>
    intro uid hmem hmiss
    rcases List.mem_cons.mp hmem with rfl | htail
    · simp [rebuildElementsAux, hmiss]
    · simp only [rebuildElementsAux]
      rw [ih uid htail hmiss]
      cases findBy Prod.fst saved u <;> rfl

theorem restore_none_of_contacts {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (h : rebuildContacts r cp.contact = none) : restoreCheckpoint r ndof cp = none := by
  unfold restoreCheckpoint
  rw [h]
  simp

theorem restore_none_of_mortar {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (h : rebuildMortar r cp.mortar = none) : restoreCheckpoint r ndof cp = none := by
  unfold restoreCheckpoint
  rw [h]
  simp

theorem restore_none_of_elements {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (h : rebuildElements r cp.elements = none) : restoreCheckpoint r ndof cp = none := by
  unfold restoreCheckpoint
  rw [h]
  simp

theorem restore_none_of_u {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (h : rebuildVector cp.u r.uidOfEquation ndof = none) : restoreCheckpoint r ndof cp = none := by
  unfold restoreCheckpoint
  rw [h]

theorem restore_none_of_previousU {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (h : rebuildVector cp.control.previousU r.uidOfEquation cp.control.previousU.length = none) :
    restoreCheckpoint r ndof cp = none := by
  unfold restoreCheckpoint
  rw [h]
  simp

/-- 新问题里有一个接触槽位在检查点里没有对应条目时，恢复被拒绝。 -/
theorem restore_rejects_unknown_contact_key {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (key : ContactKey) (hkey : key ∈ r.contactSlots)
    (hmiss : findBy SavedContact.key cp.contact key = none) :
    restoreCheckpoint r ndof cp = none :=
  restore_none_of_contacts
    (rebuildContactsAux_none_of_missing r cp.contact r.contactSlots key hkey hmiss)

/-- 新问题里有一个 mortar 槽位在检查点里没有对应条目时，恢复被拒绝。 -/
theorem restore_rejects_unknown_mortar {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (uid : ContactKey) (huid : uid ∈ r.mortarSlots)
    (hmiss : findBy SavedMortar.slave cp.mortar uid = none) :
    restoreCheckpoint r ndof cp = none :=
  restore_none_of_mortar
    (rebuildMortarAux_none_of_missing cp.mortar r.mortarSlots uid huid hmiss)

/-- 新问题里有一个单元在检查点里没有历史时，恢复被拒绝。 -/
theorem restore_rejects_unknown_element {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (uid : Nat) (huid : uid ∈ r.elementSlots)
    (hmiss : findBy Prod.fst cp.elements uid = none) :
    restoreCheckpoint r ndof cp = none :=
  restore_none_of_elements
    (rebuildElementsAux_none_of_missing cp.elements r.elementSlots uid huid hmiss)

/-- 新问题的第一个方程在检查点里没有位移分量时，恢复被拒绝。 -/
theorem restore_rejects_unknown_first_equation {r : RestoreKeys} {ndof : Nat} {cp : Checkpoint}
    (n : Nat) (hndof : ndof = n + 1) (uid : DofKey) (huid : r.uidOfEquation 0 = some uid)
    (hmiss : findBy Prod.fst cp.u uid = none) :
    restoreCheckpoint r ndof cp = none := by
  apply restore_none_of_u
  unfold rebuildVector
  rw [hndof]
  exact rebuildVectorAux_none_of_missing cp.u r.uidOfEquation 0 n uid huid hmiss

/-- 续算入口在控制参数非法时拒绝。 -/
theorem resumeRun_rejects_control {c : Control} {env : StepEnv} {r : RestoreKeys} {ndof : Nat}
    {cp : Checkpoint} {ledger : Ledger} {s : RunState}
    (maxOuter stepFuel incFuel : Nat)
    (hmin : ¬ (0 < c.dtMin ∧ 0 ≤ c.doneTol ∧ c.doneTol < c.endtime)) :
    resumeRun c env r ndof cp ledger maxOuter stepFuel incFuel s = .error .controlInvalid := by
  simp [resumeRun, hmin]

/-! ## 跨进程重编号：按稳定标识读数不变 -/

theorem saveVectorAux_mem {uidOf : Equation → Option DofKey} {i : Nat} {v : List Int}
    {l : List (DofKey × Int)} (hs : saveVectorAux uidOf i v = some l) :
    ∀ j (hj : j < v.length), ∃ uid, uidOf (i + j) = some uid ∧ (uid, v[j]'(by omega)) ∈ l := by
  induction v generalizing i l with
  | nil =>
    intro j hj
    simp at hj
  | cons x xs ih =>
    obtain ⟨uid, rest, huid, hrest, rfl⟩ := saveVectorAux_cons hs
    intro j hj
    cases j with
    | zero =>
      refine ⟨uid, by simpa using huid, ?_⟩
      simp
    | succ j =>
      obtain ⟨uid', hu', hm'⟩ := ih hrest j (by simp only [List.length_cons] at hj; omega)
      refine ⟨uid', ?_, List.mem_cons_of_mem _ hm'⟩
      have e : i + (j + 1) = i + 1 + j := by omega
      rw [e]
      exact hu'

theorem rebuildVectorAux_length {saved : List (DofKey × Int)} {uidOf : Equation → Option DofKey} :
    ∀ (i n : Nat) (vs : List Int), rebuildVectorAux saved uidOf i n = some vs → vs.length = n := by
  intro i n
  induction n generalizing i with
  | zero =>
    intro vs h
    simp only [rebuildVectorAux, Option.some.injEq] at h
    subst h
    rfl
  | succ n ih =>
    intro vs h
    simp only [rebuildVectorAux] at h
    cases h1 : uidOf i with
    | none => simp [h1] at h
    | some uid =>
      cases h2 : findBy Prod.fst saved uid with
      | none => simp [h1, h2] at h
      | some p =>
        cases h3 : rebuildVectorAux saved uidOf (i + 1) n with
        | none => simp [h1, h2, h3] at h
        | some rest =>
          simp only [h1, h2, h3, Option.some.injEq] at h
          subst h
          simp [ih (i + 1) rest h3]

theorem rebuildVectorAux_spec {saved : List (DofKey × Int)} {uidOf : Equation → Option DofKey}
    (i n : Nat) (vs : List Int) (hlen : vs.length = n)
    (h : rebuildVectorAux saved uidOf i n = some vs) (j : Nat) (hj : j < n) :
    ∃ uid p, uidOf (i + j) = some uid ∧ findBy Prod.fst saved uid = some p ∧
      p.2 = vs[j]'(by omega) := by
  induction n generalizing i vs j with
  | zero => omega
  | succ n ih =>
    simp only [rebuildVectorAux] at h
    cases h1 : uidOf i with
    | none => simp [h1] at h
    | some uid =>
      cases h2 : findBy Prod.fst saved uid with
      | none => simp [h1, h2] at h
      | some p =>
        cases h3 : rebuildVectorAux saved uidOf (i + 1) n with
        | none => simp [h1, h2, h3] at h
        | some rest =>
          simp only [h1, h2, h3, Option.some.injEq] at h
          subst h
          have hlen' : rest.length = n := by
            simp only [List.length_cons] at hlen
            omega
          cases j with
          | zero =>
            refine ⟨uid, p, by simpa using h1, h2, rfl⟩
          | succ j =>
            obtain ⟨uid', p', hu', hf', hp'⟩ := ih (i + 1) rest hlen' h3 j (by omega)
            refine ⟨uid', p', ?_, hf', hp'⟩
            have e : i + (j + 1) = i + 1 + j := by omega
            rw [e]
            exact hu'

/-- 跨进程重编号：恢复时方程号按合法置换重新分配，每个新方程读到的仍是
    同一个稳定标识所保存的值。 -/
theorem restart_renumber_reads_stable {uidOf uidOf' : Equation → Option DofKey} {v : List Int}
    {l : List (DofKey × Int)} (hs : saveVector uidOf v = some l)
    (hnodup : (l.map Prod.fst).Nodup)
    (ρ : Renumbering) (hmap : ∀ d, uidOf' d = uidOf (ρ.bwd d))
    (hrange : ∀ d, d < v.length → ρ.bwd d < v.length)
    (vs : List Int) (hvs : rebuildVector l uidOf' v.length = some vs)
    (d : Nat) (hd : d < v.length) :
    vs[d]? = some (v[ρ.bwd d]'(hrange d hd)) := by
  have hsaux : saveVectorAux uidOf 0 v = some l := hs
  have hlen : vs.length = v.length := rebuildVectorAux_length 0 v.length vs hvs
  obtain ⟨uid, p, huid, hfind, hp⟩ := rebuildVectorAux_spec 0 v.length vs hlen hvs d hd
  have hd' : d < vs.length := by omega
  have hget : vs[d]? = some (vs[d]'(by omega)) := List.getElem?_eq_getElem hd'
  rw [hget]
  have huid' : uidOf' d = some uid := by simpa using huid
  obtain ⟨uid2, huid2, hmem2⟩ := saveVectorAux_mem hsaux (ρ.bwd d) (hrange d hd)
  have huid2' : uidOf (ρ.bwd d) = some uid2 := by simpa using huid2
  have huid_eq : uid = uid2 := by
    rw [hmap d] at huid'
    rw [huid2'] at huid'
    exact Option.some.inj huid'.symm
  have hfind2 : findBy Prod.fst l uid2 = some (uid2, v[ρ.bwd d]'(hrange d hd)) := by
    have := findBy_of_mem (l := l) (x := (uid2, v[ρ.bwd d]'(hrange d hd))) hnodup hmem2
    simpa using this
  rw [huid_eq] at hfind
  have hpair : p = (uid2, v[ρ.bwd d]'(hrange d hd)) := Option.some.inj (hfind.symm.trans hfind2)
  have hsnd : vs[d]'(by omega) = v[ρ.bwd d]'(hrange d hd) := by
    rw [← hp]
    exact congrArg Prod.snd hpair
  rw [hsnd]

theorem checkedRestore_spec {r : RestoreKeys} {n : Nat} {cp : Checkpoint} {f : Fields}
    (h : checkedRestore r n cp = .ok f) :
    cp.stamp = r.stamp ∧ checkpointKeysUnique cp = true ∧ targetUnique r n = true ∧
    restoreCheckpoint r n cp = some f := by
  unfold checkedRestore at h
  split at h <;> try contradiction
  next hs =>
    split at h <;> try contradiction
    next hu =>
      simp at hs hu
      split at h <;> try contradiction
      split at h <;> try contradiction
      split at h <;> try contradiction
      split at h <;> try contradiction
      split at h <;> try contradiction
      next hd =>
        split at h <;> try contradiction
        split at h <;> try contradiction
        cases h
        exact ⟨hs.1, hu.1, hu.2, hd⟩

theorem saveAccepted_spec {k : SaveKeys} {s : RunState} {cp : Checkpoint}
    (h : saveAccepted k s = some cp) : save k s.accepted = some cp := by
  unfold saveAccepted at h
  cases hx : save k s.accepted with
  | none => simp [hx, guard] at h
  | some x =>
    simp [hx, guard, Option.bind_eq_some_iff] at h
    grind

/-- 后续观察从原始已接受状态开始。只有已失效的载荷被丢弃。 -/
theorem future_clearScratch (f : Fields) : FutureEq (clearScratch f) f := by
  intro inputs
  induction inputs with
  | nil => rfl
  | cons request rest ih =>
    cases request with
    | read field => simp only [futureTrace, observe_clearScratch, ih]
    | implicitRun => simp only [futureTrace, continueRun, seed, clearScratch_idem] <;> rfl
    | explicitRun => simp only [futureTrace, continueExplicit, seed, clearScratch_idem] <;> rfl

/-- 对任意有限后续输入，完整轨迹相等。成功解码本身不假定任何字段相等。 -/
theorem restart_future_eq {k : SaveKeys} {r : RestoreKeys} {n : Nat} {s : RunState}
    {cp : Checkpoint} {f : Fields} (hs : saveAccepted k s = some cp)
    (hr : checkedRestore r n cp = .ok f)
    (shape : Shape s.accepted) (anchors : ContactShape s.accepted.contact)
    (compat : Compatible k r n s.accepted cp) :
    FutureEq f s.accepted := by
  obtain ⟨_, hu, _, hd⟩ := checkedRestore_spec hr
  rw [restart_restores shape anchors (saveAccepted_spec hs) hd hu compat]
  exact future_clearScratch _

/-- 观察可区分时，任何把两状态保存为相同数据的编码都不可能同时正确。 -/
theorem omission_impossible {α : Type} (encode : Fields → α) (a b : Fields)
    (same : encode a = encode b) (input : List FutureInput)
    (diff : futureTrace input a ≠ futureTrace input b) :
    ¬ ∃ decode : α → Fields, FutureEq (decode (encode a)) a ∧ FutureEq (decode (encode b)) b := by
  rintro ⟨decode, ha, hb⟩
  apply diff
  rw [← ha input, same, hb input]

/-- 实际置换直接按旧方程号取值，不调用检查点编解码。 -/
def reindexVector (ρ : Renumbering) (v : List Int) : List Int :=
  (List.range v.length).map fun d => v[ρ.bwd d]?.getD 0

def reindexFields (ρ : Renumbering) (f : Fields) : Fields :=
  { f with
    u := reindexVector ρ f.u, v := reindexVector ρ f.v, a := reindexVector ρ f.a,
    nonlinear := { f.nonlinear with previousU := reindexVector ρ f.nonlinear.previousU } }

theorem reindex_pair {old new : Equation → Option DofKey} {v w : List Int}
    {saved : List (DofKey × Int)} {n : Nat}
    (hs : saveVector old v = some saved) (hu : (saved.map Prod.fst).Nodup)
    (ρ : Renumbering) (hm : ∀ d, new d = old (ρ.bwd d))
    (hlen : n = v.length) (rangeOk : ∀ d, d < n → ρ.bwd d < n)
    (inj : ∀ a b, a < n → b < n → old a = old b → a = b)
    (hr : rebuildVector saved new n = some w) :
    rebuildVector saved old n = some v ∧ w = reindexVector ρ v := by
  subst n
  refine ⟨rebuildVector_of_save hs (fun _ h => h) hu (fun _ _ => rfl) inj, ?_⟩
  have hw : w.length = v.length := rebuildVectorAux_length 0 v.length w hr
  apply List.ext_getElem
  · simp [reindexVector, hw]
  · intro i hi _
    have hi' : i < v.length := by omega
    have he := restart_renumber_reads_stable hs hu ρ hm rangeOk w hr i hi'
    rw [List.getElem?_eq_getElem hi] at he
    simp [reindexVector, Option.some.inj he, List.getElem?_eq_getElem (rangeOk i hi')]

/-- 续算和参考求解在同一新编号下接收后续输入。单元及接触保持逻辑顺序。 -/
theorem restart_reindexed_future {k : SaveKeys} {r : RestoreKeys} {n : Nat} {s : RunState}
    {cp : Checkpoint} {f : Fields} (hs : saveAccepted k s = some cp)
    (hr : checkedRestore r n cp = .ok f)
    (shape : Shape s.accepted) (anchors : ContactShape s.accepted.contact)
    (compat : Compatible k { r with uidOfEquation := k.uidOfEquation } n s.accepted cp)
    (ρ : Renumbering) (hm : ∀ d, r.uidOfEquation d = k.uidOfEquation (ρ.bwd d))
    (rangeOk : ∀ d, d < n → ρ.bwd d < n)
    (prev : cp.control.previousU.length = 0 ∨ cp.control.previousU.length = n) :
    FutureEq f (reindexFields ρ s.accepted) := by
  obtain ⟨_, hu, _, hd⟩ := checkedRestore_spec hr
  obtain ⟨ku, kv, ka, kp, _⟩ := checkpointKeysUnique_nodup hu
  have hs' := saveAccepted_spec hs
  obtain ⟨u,v,a,p,_,_,su,sv,sa,sp,_,_,_,_,cu,cv,ca,_,_,_,_,_,_,cpv,_⟩ := save_spec hs'
  subst u v a p
  obtain ⟨u,v,a,p,els,cs,ms,ru,rv,ra,rp,re,rc,rm,_⟩ := restore_spec hd
  have len := compat.ndofEq
  have inj := compat.injective
  obtain ⟨ou,eu⟩ := reindex_pair su ku ρ hm len rangeOk inj ru
  obtain ⟨ov,ev⟩ := reindex_pair sv kv ρ hm (len.trans shape.sizes.1) rangeOk inj rv
  obtain ⟨oa,ea⟩ := reindex_pair sa ka ρ hm (len.trans shape.sizes.2) rangeOk inj ra
  have plen := saveVectorAux_length sp
  have le : cp.control.previousU.length ≤ n := by omega
  obtain ⟨op,ep⟩ := reindex_pair sp kp ρ hm plen
    (fun d h => by have := rangeOk d (by omega); omega)
    (fun i j hi hj => inj i j (by omega) (by omega)) rp
  let old := { r with uidOfEquation := k.uidOfEquation }
  have re' : rebuildElements old cp.elements = some els := re
  have rc' : rebuildContacts old cp.contact = some cs := by
    -- 接触表重建只依赖接触顺序和面映射。
    unfold rebuildContacts at rc ⊢
    change rebuildContactsAux old cp.contact r.contactSlots = some cs
    suffices ∀ keys, rebuildContactsAux old cp.contact keys =
        rebuildContactsAux r cp.contact keys by rw [this]; exact rc
    intro keys
    induction keys with
    | nil => rfl
    | cons key keys ih =>
      rw [rebuildContactsAux, rebuildContactsAux, ih]
      rfl
  have rm' : rebuildMortar old cp.mortar = some ms := rm
  have orig : ∃ z, restoreCheckpoint old n cp = some z ∧ f = reindexFields ρ z := by
    unfold restoreCheckpoint at hd ⊢
    rw [ru, rv, ra, rp, re, rc, rm] at hd
    rw [re', rc', rm']
    change rebuildVector cp.u old.uidOfEquation n = some s.accepted.u at ou
    change rebuildVector cp.v old.uidOfEquation n = some s.accepted.v at ov
    change rebuildVector cp.a old.uidOfEquation n = some s.accepted.a at oa
    change rebuildVector cp.control.previousU old.uidOfEquation _ = some _ at op
    rw [ou, ov, oa, op]
    cases hd
    subst u v a p
    exact ⟨_, rfl, rfl⟩
  obtain ⟨z,hz,eq⟩ := orig
  rw [eq, restart_restores shape anchors hs' hz hu compat]
  exact future_clearScratch (reindexFields ρ s.accepted)

/-- 经恢复入口重建的状态只携带已接受量，世代由新进程提供。 -/
theorem restartState_spec {r : RestoreKeys} {n : Nat} {cp : Checkpoint}
    {old fresh : RunState} (h : restartState r n cp old = .ok fresh) :
    checkedRestore r n cp = .ok fresh.accepted ∧ fresh.trial = none ∧
    fresh.epoch = old.epoch + 1 := by
  cases hr : checkedRestore r n cp with
  | error e => simp [restartState, hr] at h; cases h
  | ok f =>
    simp [restartState, hr] at h; cases h
    exact ⟨rfl, rfl, rfl⟩

theorem restart_rejects_stamp (r : RestoreKeys) (n : Nat) (cp : Checkpoint)
    (h : cp.stamp ≠ r.stamp) : checkedRestore r n cp = .error .incompatibleProblem := by
  simp [checkedRestore, h]

theorem accepted_only (k : SaveKeys) (a b : RunState) (h : a.accepted = b.accepted) :
    saveAccepted k a = saveAccepted k b := by
  simp only [saveAccepted, h]

end NovaFEA.Theorems
