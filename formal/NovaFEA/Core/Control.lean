/-
  分析流程的控制决策：候选步长、精确输出时刻截断、缩步与涨步、
  增量初值外推与分析完成判定（04 阶段）。

  对应 C++：
  - `system/nonlinearstatic_runner.cpp`：`dt_candidate` / `dt_try` / `dt_step`、
    `next_output_time`、`time_done_tol`、`kCutbackFactor`、`kIncreaseIterations`、
    `kIncreaseFactor`、`kMaxAlmOuter`；
  - `system/prepare/PrepareAnalysis.cpp`：`bind_nonlinear_static_control`
    （控制参数由准备阶段绑定，runner 不再自行解释声明）；
  - `system/nonlinearstatic/NonlinearNewton.cpp`：增量初值线性外推的条件与公式。

  与 00 阶段的差别：00 把步长、Newton 结果与 ALM 结果都交给脚本；
  本阶段把关键控制决策（候选步长、截断、缩步、涨步、完成判定）从脚本移回控制流，
  环境只提供“给定已接受状态、实际步长与初值时，本轮数值结果是什么”。

  简化（有意为之）：
  - 时间与步长用 `Int` 占位。0.25 缩步写作 `dt / 4`，1.5 涨步写作 `dt * 3 / 2`，
    都是向下取整的整数除法，只保留单调性与严格性，不追求与浮点逐位一致。
  - 精确输出时刻由准备阶段从间隔推导后以升序列表给出（`outputTimes`），
    模型不重复推导“间隔的整数倍”。
  - 时间平均力统计只建模“本次是否计入”，零通量筛选规则属于收敛判据。
-/
import NovaFEA.Core.Fields

namespace NovaFEA.Core

/-- ALM 外层增广上限（`kMaxAlmOuter`）。 -/
def kMaxAlmOuter : Nat := 30

/-- 平衡迭代不超过该次数的增量算“快速收敛”（`kIncreaseIterations`）。 -/
def kIncreaseIterations : Nat := 4

/-- 缩步：候选步长乘以 0.25（`kCutbackFactor`）。 -/
def cutbackDt (dt : Int) : Int := dt / 4

/-- 涨步：候选步长乘以 1.5（`kIncreaseFactor`）。 -/
def growDt (dt : Int) : Int := dt * 3 / 2

/-- 分析流程控制参数。对应 `prepare::NonlinearStaticControl` 及其输出设置。 -/
structure Control where
  /-- 分析终点时间（`EndTime`）。 -/
  endtime : Int
  /-- 步长下限（`MinTimeStep`）。 -/
  dtMin : Int
  /-- 步长上限（`MaxTimeStep`）。 -/
  dtMax : Int
  /-- 首个增量步长（`initial_dt`，准备阶段归一化）。 -/
  initialDt : Int
  /-- DIRECT 固定增量：不缩步、不涨步，失败即终止。 -/
  direct : Bool
  /-- 用户声明的精确输出时刻（由输出间隔推导，升序）。 -/
  outputTimes : List Int
  /-- 帧输出采样间隔（`output_interval_`）；非正表示不按采样网格输出。 -/
  gridInterval : Int
  /-- 终点与输出时刻的判定容差（`time_done_tol = 1e-9 * |endtime|`）。 -/
  doneTol : Int
  /-- 是否启用增量初值线性外推（`ExtrapolationControl`）。 -/
  extrapolate : Bool
  /-- 放弃外推的步长比阈值 D_E 的分母：要求 `dt * extrapDen > previousDt`。 -/
  extrapDen : Nat
  deriving DecidableEq, Repr

/-- 分析是否已完成：`while (accepted.time < endtime - tol)` 的否定。 -/
def Control.finished (c : Control) (f : Fields) : Bool :=
  decide (c.endtime - c.doneTol ≤ f.time)

/-- 本增量的候选步长：控制器候选与剩余时间的较小者。 -/
def Control.candidateDt (c : Control) (f : Fields) : Int :=
  min f.nonlinear.nextDt (c.endtime - f.time)

/-- 列表中第一个严格大于 `t` 的元素。 -/
def firstAbove (t : Int) : List Int → Option Int
  | [] => none
  | x :: xs => if t < x then some x else firstAbove t xs

/-- 下一个精确输出时刻：已到达（差值不超过容差）的时刻视为已写出，取其后的时刻。
    对应 `next_output_time`，避免浮点累加残差产生零长度增量。 -/
def Control.nextOutput (c : Control) (t : Int) : Option Int :=
  firstAbove (t + c.doneTol) c.outputTimes

/-- 精确输出时刻截断：只在下一个输出时刻早于本次目标时才缩短本次步长。
    截断只作用于本次尝试，不改写控制器候选步长。 -/
def Control.clipStep (c : Control) (t : Int) (dt : Int) : Int :=
  match c.nextOutput t with
  | none => dt
  | some tOut => if tOut < t + dt - c.doneTol then tOut - t else dt

/-- 是否涨步：非 DIRECT、连续至少两个快速增量，且涨步后的候选步长确实更大。
    对应 runner 提交边界的涨步判断（`dt_grown > next_dt`）。 -/
def Control.grows (c : Control) (fast : Nat) (dtTry : Int) : Bool :=
  !c.direct && decide (2 ≤ fast) && decide (dtTry < min (growDt dtTry) c.dtMax)

/-- 把涨步规则作用在候选控制器历史上。 -/
def Control.applyGrowth (c : Control) (s : NonlinearIncrementState) (dtTry : Int) :
    NonlinearIncrementState :=
  if c.grows s.consecutiveFastIncrements dtTry then
    { s with nextDt := min (growDt dtTry) c.dtMax }
  else s

/-- 提交前写入候选的增量控制器历史。
    对应 runner 提交边界对 `trial.nonlinear` 的赋值：候选步长沿用本次（可能已缩步的）
    `dt_try`，上一增量起点位移与实际步长用于外推，连续快速收敛计数决定是否涨步。
    DIRECT 固定增量不涨步。 -/
def Control.nextControl (c : Control) (h : NonlinearIncrementState) (dtTry dtStep : Int)
    (iters : Nat) (uStart : List Int) (flux : Option Int) : NonlinearIncrementState :=
  let fast := if iters ≤ kIncreaseIterations then h.consecutiveFastIncrements + 1 else 0
  let base : NonlinearIncrementState :=
    { h with
      nextDt := dtTry
      previousDt := dtStep
      previousU := uStart
      hasPreviousIncrement := true
      consecutiveFastIncrements := fast
      fluxSum := match flux with | some q => h.fluxSum + q | none => h.fluxSum
      fluxCount := match flux with | some _ => h.fluxCount + 1 | none => h.fluxCount }
  c.applyGrowth base dtTry

/-- 提交前写入候选的进度与历史：时间、增量号与控制器历史在同一候选上生效，
    暂存乘子同时提升。`before` 是本增量的已接受起点。 -/
def Control.commitFields (c : Control) (before : Fields) (t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) : Fields :=
  promoteStaged
    { t with
      time := before.time + dtStep
      increment := before.increment + 1
      nonlinear := c.nextControl before.nonlinear dtTry dtStep iters before.u flux }

/-- 是否执行增量初值线性外推（`NonlinearNewton.cpp` 的 `extrapolated`）：
    没有上一增量、尺寸不符、上一成功步长非正，或本次步长相对上一成功步长过小
    （不超过 D_E 倍）时放弃外推。 -/
def Control.extrapolates (c : Control) (h : NonlinearIncrementState) (u : List Int)
    (dt : Int) : Bool :=
  c.extrapolate && h.hasPreviousIncrement && decide (h.previousU.length = u.length) &&
    decide (0 < h.previousDt) && decide (h.previousDt < dt * (c.extrapDen : Int))

/-- 线性外推初值：`u + (dt / dt_prev) * (u - u_prev)`。 -/
def extrapolate (h : NonlinearIncrementState) (u : List Int) (dt : Int) : List Int :=
  List.zipWith (fun un up => un + dt * (un - up) / h.previousDt) u h.previousU

/-- 本次尝试的初值：外推或直接沿用已接受位移。只读已接受状态与本次实际步长。 -/
def initialGuess (c : Control) (f : Fields) (dt : Int) : List Int :=
  if c.extrapolates f.nonlinear f.u dt then extrapolate f.nonlinear f.u dt else f.u

/-! ## 基本性质 -/

theorem firstAbove_gt {t x : Int} {l : List Int} (h : firstAbove t l = some x) : t < x := by
  induction l with
  | nil => simp [firstAbove] at h
  | cons y ys ih =>
    simp only [firstAbove] at h
    split at h
    · injection h with h'
      subst h'
      assumption
    · exact ih h

theorem firstAbove_mem {t x : Int} {l : List Int} (h : firstAbove t l = some x) : x ∈ l := by
  induction l with
  | nil => simp [firstAbove] at h
  | cons y ys ih =>
    simp only [firstAbove] at h
    split at h
    · injection h with h'
      subst h'
      exact List.mem_cons_self
    · exact List.mem_cons_of_mem y (ih h)

/-- 下一个输出时刻严格晚于当前时间（加上容差）。 -/
theorem nextOutput_gt (c : Control) {t x : Int} (h : c.nextOutput t = some x) :
    t + c.doneTol < x :=
  firstAbove_gt h

theorem nextOutput_mem (c : Control) {t x : Int} (h : c.nextOutput t = some x) :
    x ∈ c.outputTimes :=
  firstAbove_mem h

/-- 输出时刻截断只会缩短本次步长（容差非负）。 -/
theorem clipStep_le (c : Control) (htol : 0 ≤ c.doneTol) (t dt : Int) :
    c.clipStep t dt ≤ dt := by
  unfold Control.clipStep
  cases h : c.nextOutput t with
  | none => simp
  | some tOut =>
    simp only []
    split
    · omega
    · omega

/-- 候选步长为正时，截断后的实际步长仍为正：输出时刻不会产生零长度或反向增量。 -/
theorem clipStep_pos (c : Control) (htol : 0 ≤ c.doneTol) {t dt : Int} (h : 0 < dt) :
    0 < c.clipStep t dt := by
  unfold Control.clipStep
  cases hout : c.nextOutput t with
  | none => exact h
  | some tOut =>
    have hgt : t + c.doneTol < tOut := nextOutput_gt c hout
    simp only []
    split
    · omega
    · exact h

theorem cutbackDt_lt {dt : Int} (h : 0 < dt) : cutbackDt dt < dt := by
  unfold cutbackDt
  omega

/-- 缩步严格减小正步长；非正步长的缩步结果不超过零。 -/
theorem cutbackDt_le_zero {dt : Int} (h : dt ≤ 0) : cutbackDt dt ≤ 0 := by
  unfold cutbackDt
  omega

/-- 涨步后的下一候选步长不超过“当前候选步长与步长上限的较大者”。 -/
theorem applyGrowth_nextDt_le (c : Control) (s : NonlinearIncrementState) (dtTry : Int) :
    (c.applyGrowth s dtTry).nextDt ≤ max s.nextDt c.dtMax := by
  unfold Control.applyGrowth
  cases h : c.grows s.consecutiveFastIncrements dtTry <;> simp <;> omega

/-- 涨步只改写候选步长，其余控制器历史保持不变。 -/
theorem applyGrowth_previousU (c : Control) (s : NonlinearIncrementState) (dtTry : Int) :
    (c.applyGrowth s dtTry).previousU = s.previousU := by
  unfold Control.applyGrowth
  cases h : c.grows s.consecutiveFastIncrements dtTry <;> simp

theorem applyGrowth_previousDt (c : Control) (s : NonlinearIncrementState) (dtTry : Int) :
    (c.applyGrowth s dtTry).previousDt = s.previousDt := by
  unfold Control.applyGrowth
  cases h : c.grows s.consecutiveFastIncrements dtTry <;> simp

theorem applyGrowth_hasPrevious (c : Control) (s : NonlinearIncrementState) (dtTry : Int) :
    (c.applyGrowth s dtTry).hasPreviousIncrement = s.hasPreviousIncrement := by
  unfold Control.applyGrowth
  cases h : c.grows s.consecutiveFastIncrements dtTry <;> simp

/-- 提交后的下一候选步长不超过“本次候选步长与步长上限的较大者”。 -/
theorem nextControl_nextDt_le (c : Control) (h : NonlinearIncrementState) (dtTry dtStep : Int)
    (iters : Nat) (uStart : List Int) (flux : Option Int) :
    (c.nextControl h dtTry dtStep iters uStart flux).nextDt ≤ max dtTry c.dtMax := by
  unfold Control.nextControl
  exact applyGrowth_nextDt_le c _ dtTry

theorem commitFields_time (c : Control) (before t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) :
    (c.commitFields before t dtTry dtStep iters flux).time = before.time + dtStep := rfl

theorem commitFields_increment (c : Control) (before t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) :
    (c.commitFields before t dtTry dtStep iters flux).increment = before.increment + 1 := rfl

theorem commitFields_previousU (c : Control) (before t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) :
    (c.commitFields before t dtTry dtStep iters flux).nonlinear.previousU = before.u := by
  simp [Control.commitFields, Control.nextControl, promoteStaged, applyGrowth_previousU]

theorem commitFields_previousDt (c : Control) (before t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) :
    (c.commitFields before t dtTry dtStep iters flux).nonlinear.previousDt = dtStep := by
  simp [Control.commitFields, Control.nextControl, promoteStaged, applyGrowth_previousDt]

theorem commitFields_hasPrevious (c : Control) (before t : Fields) (dtTry dtStep : Int)
    (iters : Nat) (flux : Option Int) :
    (c.commitFields before t dtTry dtStep iters flux).nonlinear.hasPreviousIncrement = true := by
  simp [Control.commitFields, Control.nextControl, promoteStaged, applyGrowth_hasPrevious]

/-- 没有上一增量时不外推：首个增量沿用已接受位移。 -/
theorem initialGuess_of_no_history (c : Control) (f : Fields) (dt : Int)
    (h : f.nonlinear.hasPreviousIncrement = false) :
    initialGuess c f dt = f.u := by
  simp [initialGuess, Control.extrapolates, h]

end NovaFEA.Core
