/-
  Tie 约束行到自由度变换 `T` 的构造：保留未知量、`u0` 偏置、满列秩与约束满足。

  对应 C++：`system/contact/tie/TieElimination.cpp`
  - `init`：SPC 优先（从节点被规定时丢弃该行）、从节点不得重复、链式 Tie 展开到终端主自由度、
    保留未知量 = 非规定且非从属的自由度（`dof_to_q_` / `q_to_dof_`）；
  - `t_columns`：非从属且非规定 → `{(q(a), 1)}`；规定 → 空；从属 → 每个保留主自由度 `{(q(m), w)}`；
  - `solve_with_tie_elimination` 的 `u0`：规定值加上保留行在规定主自由度上的贡献；
  - `recover_update` / `enforce_rows`：`u = u0 + T q`，从节点取主自由度加权和。

  设计原则：P4（固定线性 Tie 由同一约束定义构造自由度变换）、P1（约束是关于总位移的线性关系）。

  简化（有意为之）：
  - 只建模已展开到终端主自由度的行（`TieElim.Complete.terminal`），链式展开与环检测由准备层保证；
  - 规定/从属/保留的三分由前提给出，不从 `init` 的分支顺序推导；
  - 权重为整数；精确算术。
-/
import NovaFEA.Core.Transform

namespace NovaFEA.Core

/-! ## 列表中的位置 -/

/-- 在列表里找第一次出现的位置。 -/
def indexOfNat : List Nat → Nat → Option Nat
  | [], _ => none
  | x :: xs, a => if x = a then some 0 else (indexOfNat xs a).map (· + 1)

theorem indexOfNat_lt : ∀ (l : List Nat) (a p : Nat), indexOfNat l a = some p → p < l.length
  | [], _, _, h => by simp [indexOfNat] at h
  | x :: xs, a, p, h => by
    simp only [indexOfNat] at h
    by_cases hx : x = a
    · simp only [hx, ↓reduceIte, Option.some.injEq] at h
      subst h
      simp
    · simp only [hx, ↓reduceIte] at h
      cases h' : indexOfNat xs a with
      | none => simp [h'] at h
      | some k =>
        simp only [h', Option.map_some, Option.some.injEq] at h
        subst h
        have hk := indexOfNat_lt xs a k h'
        simp only [List.length_cons]
        omega

theorem indexOfNat_some_get? : ∀ (l : List Nat) (a p : Nat),
    indexOfNat l a = some p → l[p]? = some a
  | [], _, _, h => by simp [indexOfNat] at h
  | x :: xs, a, p, h => by
    simp only [indexOfNat] at h
    by_cases hx : x = a
    · simp only [hx, ↓reduceIte, Option.some.injEq] at h
      subst h
      subst hx
      simp
    · simp only [hx, ↓reduceIte] at h
      cases h' : indexOfNat xs a with
      | none => simp [h'] at h
      | some k =>
        simp only [h', Option.map_some, Option.some.injEq] at h
        subst h
        simp [indexOfNat_some_get? xs a k h']

theorem mem_of_getElem?_eq_some : ∀ {l : List Nat} {p a : Nat},
    l[p]? = some a → a ∈ l
  | [], _, _, h => by simp at h
  | x :: xs, 0, a, h => by
    simp at h
    subst h
    exact List.mem_cons_self
  | x :: xs, k + 1, a, h => by
    simp at h
    exact List.mem_cons_of_mem x (mem_of_getElem?_eq_some h)

/-- 列表无重复时，位置与取值一一对应。 -/
theorem indexOfNat_get?_nodup : ∀ (l : List Nat) (p a : Nat),
    l.Nodup → l[p]? = some a → indexOfNat l a = some p
  | [], _, _, _, h => by simp at h
  | x :: xs, 0, a, _, h => by
    simp at h
    subst h
    simp [indexOfNat]
  | x :: xs, k + 1, a, hn, h => by
    simp only [List.nodup_cons] at hn
    obtain ⟨hx, hxs⟩ := hn
    simp only [List.getElem?_cons_succ] at h
    have ih := indexOfNat_get?_nodup xs k a hxs h
    have hmem : a ∈ xs := mem_of_getElem?_eq_some h
    have hne : x ≠ a := fun heq => hx (heq ▸ hmem)
    simp [indexOfNat, hne, ih]

theorem indexOfNat_none_of_not_mem : ∀ (l : List Nat) (a : Nat),
    a ∉ l → indexOfNat l a = none
  | [], _, _ => rfl
  | x :: xs, a, h => by
    have hx : x ≠ a := fun heq => h (heq ▸ List.mem_cons_self)
    have hxs : a ∉ xs := fun hm => h (List.mem_cons_of_mem x hm)
    simp [indexOfNat, hx, indexOfNat_none_of_not_mem xs a hxs]

/-! ## 约束行与消元变换 -/

/-- 一条标量自由度约束行：`u[slave] = Σ w · u[master]`。对应 `tiemortar::TieRow`。
    （与 `Core/Geometry.lean` 的节点级 `TieRow` 不同：这里是自由度级的消元行。） -/
structure TieDofRow where
  slave : Nat
  masters : List (Nat × Int)
  deriving DecidableEq, Repr

/-- 一个消元变换的数据：全自由度数、规定标记、保留的从属行与保留未知量。 -/
structure TieElim where
  /-- 全自由度数。 -/
  ndof : Nat
  /-- 该自由度是否被规定（SPC）。 -/
  prescribed : Nat → Bool
  /-- 保留（SPC 优先之后）并已展开到终端主自由度的从属行。 -/
  slaveRow : Nat → Option (List (Nat × Int))
  /-- 保留未知量对应的全自由度（`q_to_dof_`）。 -/
  retained : List Nat

/-- 保留未知量个数。 -/
def TieElim.nq (e : TieElim) : Nat := e.retained.length

/-- 一行约束在第 `p` 个保留未知量上的权重（`t_columns` 的从属分支）。 -/
def rowT (e : TieElim) (ms : List (Nat × Int)) (p : Nat) : Int :=
  ((ms.filter (fun m => indexOfNat e.retained m.1 == some p)).map Prod.snd).sum

/-- 一行约束的偏置贡献：规定主自由度上的加权和。 -/
def rowU0 (e : TieElim) (val : Nat → Int) (ms : List (Nat × Int)) : Int :=
  ((ms.filter (fun m => e.prescribed m.1)).map (fun m => m.2 * val m.1)).sum

/-- 变换矩阵 T：行是全自由度，列是保留未知量（`t_columns`）。 -/
def tieT (e : TieElim) (a p : Nat) : Int :=
  match e.slaveRow a with
  | some ms => rowT e ms p
  | none => if e.prescribed a then 0
            else if indexOfNat e.retained a == some p then 1 else 0

/-- 偏置 `u0`：规定值加上保留行在规定主自由度上的贡献。 -/
def u0Of (e : TieElim) (val : Nat → Int) : Vec :=
  fun a => match e.slaveRow a with
    | some ms => rowU0 e val ms
    | none => if e.prescribed a then val a else 0

/-- 消元变换的良构条件：保留自由度两两不同、既不被规定也不是从属，且在全自由度范围内。 -/
structure TieElim.WellFormed (e : TieElim) : Prop where
  nodup : e.retained.Nodup
  retainedFree : ∀ a ∈ e.retained, e.prescribed a = false ∧ e.slaveRow a = none
  retainedInRange : ∀ a ∈ e.retained, a < e.ndof

/-! ## 满列秩 -/

/-- 保留自由度上的 T 作用：`applyT` 取出对应的保留未知量。 -/
theorem applyT_tieT_retained (e : TieElim) (q : Vec) (a p : Nat)
    (hidx : indexOfNat e.retained a = some p) (hp : p < e.nq)
    (hns : e.slaveRow a = none) (hnp : e.prescribed a = false) :
    applyT e.nq (tieT e) q a = q p := by
  unfold applyT tieT
  simp only [hns, hnp, Bool.false_eq_true, ↓reduceIte]
  have hc : sumRange e.nq (fun p' => (if indexOfNat e.retained a == some p' then 1 else 0) * q p') =
      sumRange e.nq (fun p' => if p' = p then q p' else 0) := by
    refine sumRange_congr (fun p' _ => ?_)
    rw [hidx]
    by_cases h : p = p'
    · subst h; simp
    · have hne : p' ≠ p := fun heq => h heq.symm
      have hbeq : (some p == some p') = false := by simp [h]
      simp [hbeq, hne]
  rw [hc, sumRange_delta]
  simp [hp]

/-- 规定且非从属的自由度上 T 为零：规定值完全由 `u0` 承担。 -/
theorem applyT_tieT_prescribed (e : TieElim) (q : Vec) (a : Nat)
    (hns : e.slaveRow a = none) (hp : e.prescribed a = true) :
    applyT e.nq (tieT e) q a = 0 := by
  unfold applyT tieT
  simp [hns, hp, Int.zero_mul, sumRange_zero]

/-- 由 Tie 约束行构造的 T 满列秩：每个保留自由度带一个单位列。 -/
theorem tieT_fullColumnRank (e : TieElim) (h : e.WellFormed) :
    FullColumnRank e.ndof e.nq (tieT e) := by
  intro q hq
  obtain ⟨p, hp, hne⟩ := hq
  have hlt : p < e.retained.length := by simpa [TieElim.nq] using hp
  have hget : e.retained[p]? = some (e.retained[p]'hlt) := by simp
  have hidx : indexOfNat e.retained (e.retained[p]'hlt) = some p :=
    indexOfNat_get?_nodup e.retained p _ h.nodup hget
  have hmem : e.retained[p]'hlt ∈ e.retained := List.getElem_mem hlt
  obtain ⟨hnp, hns⟩ := h.retainedFree _ hmem
  refine ⟨e.retained[p]'hlt, h.retainedInRange _ hmem, ?_⟩
  rw [applyT_tieT_retained e q _ p hidx hp hns hnp]
  exact hne

/-! ## 恢复位移满足约束行 -/

theorem rowT_cons (e : TieElim) (m : Nat × Int) (ms : List (Nat × Int)) (p : Nat) :
    rowT e (m :: ms) p =
      (if indexOfNat e.retained m.1 == some p then m.2 else 0) + rowT e ms p := by
  unfold rowT
  by_cases h : (indexOfNat e.retained m.1 == some p) = true
  · simp [h]
  · simp [h]

theorem rowU0_cons (e : TieElim) (val : Nat → Int) (m : Nat × Int) (ms : List (Nat × Int)) :
    rowU0 e val (m :: ms) =
      (if e.prescribed m.1 then m.2 * val m.1 else 0) + rowU0 e val ms := by
  unfold rowU0
  by_cases h : e.prescribed m.1 = true
  · simp [h]
  · simp [h]

/-- 单个主自由度在 `applyT` 里的贡献。 -/
theorem headContribution (e : TieElim) (q : Vec) (m : Nat × Int) :
    sumRange e.nq (fun p => (if indexOfNat e.retained m.1 == some p then m.2 else 0) * q p) =
      match indexOfNat e.retained m.1 with
      | some p₀ => m.2 * q p₀
      | none => 0 := by
  cases hidx : indexOfNat e.retained m.1 with
  | none =>
    have hc : sumRange e.nq (fun p => (if (none == some p) = true then m.2 else 0) * q p) =
        sumRange e.nq (fun _ => 0) :=
      sumRange_congr (fun p _ => by simp)
    rw [hc, sumRange_zero]
  | some p₀ =>
    have hp₀ : p₀ < e.nq := by
      have := indexOfNat_lt e.retained m.1 p₀ hidx
      simpa [TieElim.nq] using this
    have hc : sumRange e.nq (fun p => (if (some p₀ == some p) = true then m.2 else 0) * q p) =
        sumRange e.nq (fun p => if p = p₀ then m.2 * q p else 0) := by
      refine sumRange_congr (fun p _ => ?_)
      by_cases h : p₀ = p
      · subst h; simp
      · have hne : p ≠ p₀ := fun heq => h heq.symm
        have hbeq : (some p₀ == some p) = false := by simp [h]
        simp [hbeq, hne]
    rw [hc, sumRange_delta]
    simp [hp₀]

/-- 一行约束的恢复：把主自由度逐个拆开，每个主自由度要么由规定值承担（`u0`），
    要么由保留未知量承担（`T q`）。 -/
theorem row_recovery (e : TieElim) (val q : Vec) (ms : List (Nat × Int))
    (hterm : ∀ m ∈ ms, e.slaveRow m.1 = none)
    (hclass : ∀ m ∈ ms, e.prescribed m.1 = true ∨ (indexOfNat e.retained m.1).isSome = true)
    (hwd : e.WellFormed) :
    sumRange e.nq (fun p => rowT e ms p * q p) + rowU0 e val ms =
      (ms.map (fun m => m.2 * (applyT e.nq (tieT e) q m.1 + u0Of e val m.1))).sum := by
  induction ms with
  | nil =>
    simp [rowT, rowU0, sumRange_zero]
  | cons m rest ih =>
    have hm_term : e.slaveRow m.1 = none := hterm m List.mem_cons_self
    have hm_class := hclass m List.mem_cons_self
    have hrest_term : ∀ m' ∈ rest, e.slaveRow m'.1 = none :=
      fun m' hm' => hterm m' (List.mem_cons_of_mem m hm')
    have hrest_class : ∀ m' ∈ rest, e.prescribed m'.1 = true ∨
        (indexOfNat e.retained m'.1).isSome = true :=
      fun m' hm' => hclass m' (List.mem_cons_of_mem m hm')
    simp only [List.map_cons, List.sum_cons]
    have hsplit : sumRange e.nq (fun p => rowT e (m :: rest) p * q p) =
        sumRange e.nq (fun p => (if indexOfNat e.retained m.1 == some p then m.2 else 0) * q p) +
          sumRange e.nq (fun p => rowT e rest p * q p) := by
      rw [← sumRange_add]
      refine sumRange_congr (fun p _ => ?_)
      rw [rowT_cons, Int.add_mul]
    rw [hsplit, rowU0_cons, headContribution]
    have ihtail : sumRange e.nq (fun p => rowT e rest p * q p) + rowU0 e val rest =
        (rest.map (fun m' => m'.2 * (applyT e.nq (tieT e) q m'.1 + u0Of e val m'.1))).sum :=
      ih hrest_term hrest_class
    by_cases hpr : e.prescribed m.1 = true
    · have hnotmem : m.1 ∉ e.retained := by
        intro hmem
        have hfalse := (hwd.retainedFree m.1 hmem).1
        rw [hpr] at hfalse
        exact Bool.noConfusion hfalse
      have hidx : indexOfNat e.retained m.1 = none := indexOfNat_none_of_not_mem _ _ hnotmem
      have hcontrib : (match indexOfNat e.retained m.1 with
          | some p₀ => m.2 * q p₀
          | none => 0) = 0 := by rw [hidx]
      have happly : applyT e.nq (tieT e) q m.1 = 0 :=
        applyT_tieT_prescribed e q m.1 hm_term hpr
      have hu0 : u0Of e val m.1 = val m.1 := by
        unfold u0Of
        simp [hm_term, hpr]
      rw [hcontrib, happly, hu0]
      simp only [hpr, ↓reduceIte, Int.zero_add]
      omega
    · have hprf : e.prescribed m.1 = false := Bool.eq_false_iff.mpr hpr
      have hsome : (indexOfNat e.retained m.1).isSome = true := by
        rcases hm_class with h1 | h2
        · exact absurd h1 hpr
        · exact h2
      have hex : ∃ p₀, indexOfNat e.retained m.1 = some p₀ := by
        cases h : indexOfNat e.retained m.1 with
        | none =>
          rw [h] at hsome
          simp at hsome
        | some p₀ => exact ⟨p₀, rfl⟩
      obtain ⟨p₀, hidx⟩ := hex
      have hp₀ : p₀ < e.nq := by
        have := indexOfNat_lt e.retained m.1 p₀ hidx
        simpa [TieElim.nq] using this
      have hcontrib : (match indexOfNat e.retained m.1 with
          | some p₀ => m.2 * q p₀
          | none => 0) = m.2 * q p₀ := by rw [hidx]
      have happly : applyT e.nq (tieT e) q m.1 = q p₀ :=
        applyT_tieT_retained e q m.1 p₀ hidx hp₀ hm_term hprf
      have hu0 : u0Of e val m.1 = 0 := by
        unfold u0Of
        simp [hm_term, hprf]
      rw [hcontrib, happly, hu0]
      simp only [hprf, Bool.false_eq_true, ↓reduceIte, Int.zero_add, Int.add_zero]
      omega

/-- 精确消元恢复出的位移严格满足约束行：`u = u0 + T q` 在每个从属自由度上等于
    主自由度加权和。罚函数近似不具备这条性质（见 `Theorems/MechanicsGaps.lean`）。 -/
theorem recover_satisfies_rows (e : TieElim) (val q : Vec) (s : Nat) (ms : List (Nat × Int))
    (hrow : e.slaveRow s = some ms)
    (hterm : ∀ m ∈ ms, e.slaveRow m.1 = none)
    (hclass : ∀ m ∈ ms, e.prescribed m.1 = true ∨ (indexOfNat e.retained m.1).isSome = true)
    (hwd : e.WellFormed) :
    affine e.nq (tieT e) q (u0Of e val) s =
      (ms.map (fun m => m.2 * affine e.nq (tieT e) q (u0Of e val) m.1)).sum := by
  unfold affine
  have hT : applyT e.nq (tieT e) q s = sumRange e.nq (fun p => rowT e ms p * q p) := by
    unfold applyT tieT
    simp only [hrow]
  have hU : u0Of e val s = rowU0 e val ms := by
    unfold u0Of
    simp only [hrow]
  rw [hT, hU, row_recovery e val q ms hterm hclass hwd]

/-- 满列秩只保证没有冗余列。完整消元还须覆盖每个独立自由度。 -/
structure TieElim.Complete (e : TieElim) : Prop extends e.WellFormed where
  spc : ∀ a, a < e.ndof → e.prescribed a = true → e.slaveRow a = none
  covers : ∀ a, a < e.ndof → e.prescribed a = false → e.slaveRow a = none →
    ∃ p, indexOfNat e.retained a = some p
  terminal : ∀ a ms, a < e.ndof → e.slaveRow a = some ms →
    ∀ m ∈ ms, m.1 < e.ndof ∧ e.slaveRow m.1 = none

/-- 从规定值和保留的物理约束行定义容许位移，不引用变换或保留列。 -/
def TieElim.Admissible (e : TieElim) (val u : Vec) : Prop :=
  (∀ a, a < e.ndof → e.prescribed a = true → u a = val a) ∧
  (∀ a ms, a < e.ndof → e.slaveRow a = some ms →
    u a = (ms.map (fun m => m.2 * u m.1)).sum)

theorem affine_admissible (e : TieElim) (h : e.Complete) (val q : Vec) :
    e.Admissible val (affine e.nq (tieT e) q (u0Of e val)) := by
  constructor
  · intro a ha hp
    have hn := h.spc a ha hp
    simp [affine, applyT_tieT_prescribed e q a hn hp, u0Of, hn, hp]
  · intro a ms ha hr
    have ht := h.terminal a ms ha hr
    apply recover_satisfies_rows e val q a ms hr (fun m hm => (ht m hm).2) _ h.toWellFormed
    intro m hm
    cases hp : e.prescribed m.1 with
    | true => exact Or.inl rfl
    | false =>
      obtain ⟨p, hidx⟩ := h.covers _ (ht m hm).1 hp (ht m hm).2
      exact Or.inr (by simp [hidx])

/-- 任意容许位移都能由它在保留自由度上的取值恢复。 -/
theorem admissible_represented (e : TieElim) (h : e.Complete) (val u : Vec)
    (hu : e.Admissible val u) :
    ∃ q : Vec, ∀ a < e.ndof, affine e.nq (tieT e) q (u0Of e val) a = u a := by
  let q : Vec := fun p => u (e.retained[p]?.getD 0)
  let w := affine e.nq (tieT e) q (u0Of e val)
  have hw : e.Admissible val w := affine_admissible e h val q
  have base : ∀ a < e.ndof, e.slaveRow a = none → w a = u a := by
    intro a ha hn
    cases hp : e.prescribed a with
    | true => exact (hw.1 a ha hp).trans (hu.1 a ha hp).symm
    | false =>
      obtain ⟨p, hi⟩ := h.covers a ha hp hn
      have ht := applyT_tieT_retained e q a p hi (indexOfNat_lt _ _ _ hi) hn hp
      unfold w affine
      rw [ht]
      simp [u0Of, hn, hp, q, indexOfNat_some_get? _ _ _ hi]
  refine ⟨q, ?_⟩
  intro a ha
  change w a = u a
  cases hr : e.slaveRow a with
  | none => exact base a ha hr
  | some ms =>
    rw [hw.2 a ms ha hr, hu.2 a ms ha hr]
    congr 1
    apply List.map_congr_left
    intro m hm
    obtain ⟨hm₁, hm₂⟩ := h.terminal a ms ha hr m hm
    rw [base _ hm₁ hm₂]

theorem u0_zero (e : TieElim) : u0Of e (fun _ => 0) = fun _ => 0 := by
    funext a
    unfold u0Of
    cases e.slaveRow a with
    | none => simp
    | some ms =>
      suffices rowU0 e (fun _ => 0) ms = 0 by exact this
      induction ms with
      | nil => rfl
      | cons m ms ih => simp [rowU0_cons, ih]

/-- 固定规定值的扰动及振型都满足零规定值和同一组齐次 Tie 行。 -/
theorem homogeneous_tie (e : TieElim) (h : e.Complete) (dq : Vec) :
    e.Admissible (fun _ => 0) (applyT e.nq (tieT e) dq) := by
  have hw := affine_admissible e h (fun _ => 0) dq
  have he : affine e.nq (tieT e) dq (u0Of e (fun _ => 0)) = applyT e.nq (tieT e) dq := by
    funext a
    simp [affine, u0_zero]
  rw [he] at hw
  exact hw

end NovaFEA.Core
