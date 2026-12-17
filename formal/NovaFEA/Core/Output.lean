/-
  结果输出与索引：帧、采样网格、精确输出时刻，以及“失败帧不进入结果索引”（04 阶段）。

  对应 C++：
  - `system/nonlinearstatic/NonlinearStaticOutput.cpp`：`begin_frame_series`、
    `is_requested_output_time`、`output_frame_if_due`、`write_final_frame_if_needed`、
    `write_pvd`（索引即 `frame_records_`）；
  - `system/explicit_runner.cpp`：`frame_records`、`next_output_time`、失败时的告警。

  设计原则：P5（结果与续算状态分离；失败帧不得留在结果索引里）、
  P2（用户声明的精确输出时刻必须实际写出结果）。
-/
import NovaFEA.Core.Control

namespace NovaFEA.Core

/-- 一帧结果：写出时刻与帧号。 -/
structure Frame where
  time : Int
  index : Nat
  deriving DecidableEq, Repr

/-- 结果索引：已成功写出的帧、下一个帧号与采样网格上的下一个输出时刻。 -/
structure Ledger where
  nextIndex : Nat
  nextGrid : Int
  frames : List Frame
  deriving DecidableEq, Repr

/-- `begin_frame_series` 成功后的索引：第 0 帧（t = 0）已写出，采样网格从间隔开始。 -/
def Ledger.initial (c : Control) : Ledger :=
  { nextIndex := 1, nextGrid := c.gridInterval, frames := [{ time := 0, index := 0 }] }

/-- 是否到达采样网格上的下一个输出时刻（`t >= next_output_time_`）。 -/
def Control.onGrid (c : Control) (l : Ledger) (t : Int) : Bool :=
  decide (0 < c.gridInterval) && decide (l.nextGrid ≤ t)

/-- 是否命中用户声明的精确输出时刻（`is_requested_output_time`，t = 0 由初始帧覆盖）。 -/
def Control.requestedTime (c : Control) (t : Int) : Bool :=
  c.outputTimes.any fun x =>
    decide (x - c.doneTol ≤ t) && decide (t ≤ x + c.doneTol) && decide (0 < x)

/-- 提交后是否需要写帧：采样网格或精确输出时刻命中，且不与上一帧同一时刻。 -/
def Control.frameDue (c : Control) (l : Ledger) (t : Int) : Bool :=
  (c.onGrid l t || c.requestedTime t) &&
    match l.frames.getLast? with
    | none => true
    | some fr =>
        !(decide (t - fr.time ≤ c.doneTol) && decide (fr.time - t ≤ c.doneTol))

/-- 成功写出一帧后的索引更新：帧号递增，采样网格前移。
    写失败的帧不调用它，因此不会进入索引。 -/
def Ledger.appendFrame (c : Control) (l : Ledger) (t : Int) : Ledger :=
  { l with
    nextIndex := l.nextIndex + 1
    nextGrid := if c.onGrid l t then l.nextGrid + c.gridInterval else l.nextGrid
    frames := l.frames ++ [{ time := t, index := l.nextIndex }] }

/-- 索引良构：已记录的帧号都小于下一个帧号。 -/
def Ledger.wf (l : Ledger) : Prop :=
  ∀ fr ∈ l.frames, fr.index < l.nextIndex

theorem Ledger.wf_initial (c : Control) : (Ledger.initial c).wf := by
  intro fr h
  simp [Ledger.initial] at h
  subst h
  simp [Ledger.initial]

theorem appendFrame_frames (c : Control) (l : Ledger) (t : Int) :
    (l.appendFrame c t).frames = l.frames ++ [{ time := t, index := l.nextIndex }] := rfl

theorem appendFrame_nextIndex (c : Control) (l : Ledger) (t : Int) :
    (l.appendFrame c t).nextIndex = l.nextIndex + 1 := rfl

/-- 追加一帧保持索引良构：帧号严格递增。 -/
theorem Ledger.wf_appendFrame (c : Control) (l : Ledger) (t : Int) (h : l.wf) :
    (l.appendFrame c t).wf := by
  intro fr hmem
  rw [appendFrame_frames] at hmem
  rcases List.mem_append.mp hmem with hold | hnew
  · have := h fr hold
    rw [appendFrame_nextIndex]
    omega
  · simp at hnew
    subst hnew
    rw [appendFrame_nextIndex]
    dsimp only []
    omega

/-- 追加的帧不在原索引里：索引只增不减地记录新帧。 -/
theorem appendFrame_length (c : Control) (l : Ledger) (t : Int) :
    (l.appendFrame c t).frames.length = l.frames.length + 1 := by
  simp [appendFrame_frames]

end NovaFEA.Core
