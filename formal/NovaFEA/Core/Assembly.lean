/-
  局部贡献与整体装配：条目（三元组）累加、遍历顺序无关与虚功保持。

  对应 C++：
  - `system/assemble/AssemblySystem.cpp` 的 `assemble_stiffness`：单元局部矩阵按
    `dof_map.get_dof_index(conn.nodes[n], d)` 散射成全局 triplet，再由
    `setFromTriplets` 求和（重复项相加）；
  - `system/nonlinearstatic/NonlinearAssembly.cpp` 的 `F_int[gi] += r.f_int[i]`
    与切线 triplet 的并行分块；
  - `system/mass/MassSystem.cpp` 的集中质量。

  设计原则：P4（算子提供局部贡献，分析流程负责装配与归约）、
  P7（精确算术下装配与遍历顺序无关；浮点次序另属逐位可复现契约）。

  简化（有意为之）：
  - 矩阵条目按列表给出，重复条目相加，与 `setFromTriplets` 的语义一致。
  - 单元局部索引到全局方程号的映射 `dof` 不要求单射：重复散射到同一方程的贡献相加，
    这正是 C++ 的行为；单射性在需要时作为显式前提。
  - 只证明精确算术下的结论。浮点累加次序、容差与条件数不在本文件内。
-/
import NovaFEA.Core.Linear
import NovaFEA.Core.Operator

namespace NovaFEA.Core

/-! ## 矩阵条目与装配 -/

/-- 一个矩阵条目：行方程、列方程与取值。对应 `Eigen::Triplet<double>`。 -/
structure Entry where
  row : Nat
  col : Nat
  val : Int
  deriving DecidableEq, Repr

/-- 逐元素相加。 -/
def addMat (A B : Mat) : Mat := fun i j => A i j + B i j

theorem addMat_comm (A B : Mat) : addMat A B = addMat B A := by
  funext i j; exact Int.add_comm (A i j) (B i j)

theorem addMat_assoc (A B C : Mat) : addMat (addMat A B) C = addMat A (addMat B C) := by
  funext i j; exact Int.add_assoc (A i j) (B i j) (C i j)

theorem addMat_zero_left (A : Mat) : addMat (fun _ _ => 0) A = A := by
  funext i j; exact Int.zero_add (A i j)

theorem addMat_zero_right (A : Mat) : addMat A (fun _ _ => 0) = A := by
  funext i j; exact Int.add_zero (A i j)

/-- 单个条目构成的矩阵。 -/
def singleEntry (t : Entry) : Mat :=
  fun i j => if t.row = i then (if t.col = j then t.val else 0) else 0

/-- 条目列表装配成矩阵：重复条目相加（`setFromTriplets` 的语义）。 -/
def matOf : List Entry → Mat
  | [] => fun _ _ => 0
  | t :: ts => addMat (singleEntry t) (matOf ts)

theorem matOf_nil : matOf [] = fun _ _ => 0 := rfl

theorem matOf_cons (t : Entry) (ts : List Entry) :
    matOf (t :: ts) = addMat (singleEntry t) (matOf ts) := rfl

theorem matOf_append (ts₁ ts₂ : List Entry) :
    matOf (ts₁ ++ ts₂) = addMat (matOf ts₁) (matOf ts₂) := by
  induction ts₁ with
  | nil => simp [matOf, addMat_zero_left]
  | cons t rest ih =>
    simp only [List.cons_append, matOf, ih, addMat_assoc]

/-- 装配与条目顺序无关（精确算术）。 -/
theorem matOf_perm {ts₁ ts₂ : List Entry} (h : ts₁.Perm ts₂) :
    matOf ts₁ = matOf ts₂ := by
  induction h with
  | nil => rfl
  | cons t _ ih => simp only [matOf, ih]
  | swap a b l =>
    funext i j
    simp only [matOf, addMat]
    omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-! ## 单个条目的作用 -/

/-- 单个条目作用在向量上：只在它的行上产生 `val * u[col]`。 -/
theorem mulVec_singleEntry (n : Nat) (t : Entry) (u : Vec) (hc : t.col < n) (i : Nat) :
    mulVec n (singleEntry t) u i = if t.row = i then t.val * u t.col else 0 := by
  unfold mulVec singleEntry
  by_cases hr : t.row = i
  · simp only [hr, ↓reduceIte]
    have h : sumRange n (fun j => (if t.col = j then t.val else 0) * u j) =
        sumRange n (fun j => if t.col = j then t.val * u j else 0) :=
      sumRange_congr (fun j _ => by by_cases hj : t.col = j <;> simp [hj])
    rw [h, sumRange_delta']
    simp [hc]
  · simp [hr, Int.zero_mul, sumRange_zero]

/-- 单个条目的虚功：`δu[row] * val * u[col]`。 -/
theorem dot_singleEntry (n : Nat) (t : Entry) (du u : Vec)
    (hr : t.row < n) (hc : t.col < n) :
    dot n du (mulVec n (singleEntry t) u) = du t.row * t.val * u t.col := by
  have h : mulVec n (singleEntry t) u = fun i => if t.row = i then t.val * u t.col else 0 := by
    funext i
    exact mulVec_singleEntry n t u hc i
  rw [h, dot_delta]
  simp only [hr, ↓reduceIte]
  exact (Int.mul_assoc (du t.row) (t.val) (u t.col)).symm

/-! ## 装配保持虚功 -/

/-- 装配保持虚功：全局双线性型 `δuᵀ K u` 等于各条目贡献之和。
    条目的行、列必须落在求和范围内。 -/
theorem assembly_virtual_work (n : Nat) (du u : Vec) (ts : List Entry)
    (h : ∀ t ∈ ts, t.row < n ∧ t.col < n) :
    dot n du (mulVec n (matOf ts) u) =
      (ts.map (fun t => du t.row * t.val * u t.col)).sum := by
  induction ts with
  | nil =>
    simp only [matOf, List.map_nil, List.sum_nil]
    have hz : mulVec n (fun _ _ => 0) u = fun _ => 0 := by
      funext i; exact mulVec_zero_matrix n u i
    rw [hz]
    unfold dot
    simp [Int.mul_zero, sumRange_zero]
  | cons t rest ih =>
    obtain ⟨hr, hc⟩ := h t List.mem_cons_self
    have hrest : ∀ t' ∈ rest, t'.row < n ∧ t'.col < n :=
      fun t' ht' => h t' (List.mem_cons_of_mem t ht')
    simp only [matOf, List.map_cons, List.sum_cons]
    have hsplit : dot n du (mulVec n (addMat (singleEntry t) (matOf rest)) u) =
        dot n du (mulVec n (singleEntry t) u) + dot n du (mulVec n (matOf rest) u) := by
      rw [← dot_add_right]
      exact dot_congr (fun _ _ => rfl) (fun i _ => mulVec_add_matrix n _ _ u i)
    rw [hsplit, dot_singleEntry n t du u hr hc, ih hrest]

/-! ## 单元局部贡献与散射 -/

/-- 一个单元的局部贡献：局部自由度个数、局部索引到全局方程号的映射与局部矩阵。 -/
structure Element where
  /-- 局部自由度数。 -/
  size : Nat
  /-- 局部索引 → 全局方程号（`dof_map.get_dof_index`）。 -/
  dof : Nat → Nat
  /-- 局部刚度（按局部索引）。 -/
  k : Mat

/-- 单元局部矩阵散射成的全局条目列表。 -/
def entriesOf (e : Element) : List Entry :=
  (List.range e.size).flatMap fun a =>
    (List.range e.size).map fun b => { row := e.dof a, col := e.dof b, val := e.k a b }

/-- 单元局部虚功：`Σ_a Σ_b δu[dof a] * k[a][b] * u[dof b]`。 -/
def localWork (e : Element) (du u : Vec) : Int :=
  sumRange e.size (fun a => sumRange e.size (fun b => du (e.dof a) * e.k a b * u (e.dof b)))

/-- 单元散射后的虚功等于单元局部虚功：装配不改变单元层面的虚功。 -/
theorem element_virtual_work (n : Nat) (e : Element) (du u : Vec)
    (h : ∀ a < e.size, e.dof a < n) :
    dot n du (mulVec n (matOf (entriesOf e)) u) = localWork e du u := by
  have hb : ∀ t ∈ entriesOf e, t.row < n ∧ t.col < n := by
    intro t ht
    simp only [entriesOf, List.mem_flatMap, List.mem_range] at ht
    obtain ⟨a, ha, tmem⟩ := ht
    simp only [List.mem_map, List.mem_range] at tmem
    obtain ⟨b, hb, rfl⟩ := tmem
    exact ⟨h a ha, h b hb⟩
  rw [assembly_virtual_work n du u (entriesOf e) hb]
  unfold entriesOf localWork
  rw [sum_flatMap_range]
  refine sumRange_congr (fun a _ => ?_)
  rw [List.map_map, sum_map_range]
  refine sumRange_congr (fun b _ => ?_)
  rfl

/-- 多个单元的装配。 -/
def assemble (es : List Element) : Mat := matOf (es.flatMap entriesOf)

theorem sum_map_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → Int) :
    ((l.flatMap g).map f).sum = (l.map (fun a => ((g a).map f).sum)).sum := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    simp [List.flatMap_cons, List.map_append, List.sum_append, ih]

/-- 整体装配的虚功等于各单元局部虚功之和。 -/
theorem assemble_virtual_work (n : Nat) (es : List Element) (du u : Vec)
    (h : ∀ e ∈ es, ∀ a < e.size, e.dof a < n) :
    dot n du (mulVec n (assemble es) u) = (es.map (fun e => localWork e du u)).sum := by
  unfold assemble
  have hbOf : ∀ e ∈ es, ∀ t ∈ entriesOf e, t.row < n ∧ t.col < n := by
    intro e he t ht
    simp only [entriesOf, List.mem_flatMap, List.mem_range] at ht
    obtain ⟨a, ha, tm⟩ := ht
    simp only [List.mem_map, List.mem_range] at tm
    obtain ⟨b, hb, rfl⟩ := tm
    exact ⟨h e he a ha, h e he b hb⟩
  have hb : ∀ t ∈ es.flatMap entriesOf, t.row < n ∧ t.col < n := by
    intro t ht
    simp only [List.mem_flatMap] at ht
    obtain ⟨e, he, tmem⟩ := ht
    exact hbOf e he t tmem
  rw [assembly_virtual_work n du u _ hb, sum_map_flatMap]
  have hmap : es.map (fun e => ((entriesOf e).map (fun t => du t.row * t.val * u t.col)).sum) =
      es.map (fun e => localWork e du u) := by
    refine List.map_congr_left (fun e he => ?_)
    rw [← assembly_virtual_work n du u (entriesOf e) (hbOf e he),
        element_virtual_work n e du u (h e he)]
  rw [hmap]

theorem matOf_flatMap_append {α : Type} (l₁ l₂ : List α) (g : α → List Entry) :
    matOf ((l₁ ++ l₂).flatMap g) =
      addMat (matOf (l₁.flatMap g)) (matOf (l₂.flatMap g)) := by
  rw [List.flatMap_append, matOf_append]

/-- 装配与单元遍历顺序无关（精确算术）。 -/
theorem assemble_perm {es₁ es₂ : List Element} (h : es₁.Perm es₂) :
    assemble es₁ = assemble es₂ := by
  unfold assemble
  induction h with
  | nil => rfl
  | cons e _ ih =>
    simp only [List.flatMap_cons, matOf_append, ih]
  | swap a b l =>
    funext i j
    simp only [List.flatMap_cons, matOf_append, addMat]
    omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-! ## 向量贡献：与 03 阶段归约的连接 -/

/-- 向量贡献的虚功等于各条目贡献之和。这里直接复用 03 阶段的 `contribOf`。 -/
theorem contribOf_virtual_work (n : Nat) (du : Vec) (es : List (Equation × Int))
    (h : ∀ p ∈ es, p.1 < n) :
    dot n du (contribOf es) = (es.map (fun p => du p.1 * p.2)).sum := by
  induction es with
  | nil =>
    rw [contribOf_nil]
    unfold dot zeroContrib
    simp [Int.mul_zero, sumRange_zero]
  | cons p rest ih =>
    have hp : p.1 < n := h p List.mem_cons_self
    have hrest : ∀ q ∈ rest, q.1 < n := fun q hq => h q (List.mem_cons_of_mem p hq)
    have hcons : contribOf (p :: rest) = addContrib (contribOf [p]) (contribOf rest) := by
      simpa using (contribOf_append [p] rest)
    rw [hcons]
    have hadd : dot n du (addContrib (contribOf [p]) (contribOf rest)) =
        dot n du (contribOf [p]) + dot n du (contribOf rest) := by
      rw [← dot_add_right]
      rfl
    rw [hadd]
    have hsingle : contribOf [p] = fun d => if p.1 = d then p.2 else 0 := by
      funext d
      unfold contribOf
      by_cases hd : p.1 = d
      · subst hd
        simp
      · have hbeq : (p.1 == d) = false := beq_false_of_ne hd
        simp [hbeq, hd]
    rw [hsingle, dot_delta]
    simp only [hp, ↓reduceIte]
    rw [ih hrest]
    simp

end NovaFEA.Core
