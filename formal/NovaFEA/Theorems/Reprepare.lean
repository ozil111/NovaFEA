/-
  重复准备等价与旧数据隔离。

  对应 C++：`prepare::prepare` 的 `discard_preparation`（丢弃派生数据、
  还原 Tie ADJUST、移除节点镜像）、`StateManager::reset` 与 `epoch_`、
  `DataContext::clear` / `data::reset_derived`。
  设计原则：P2（派生数据声明依赖，依赖变化时失效或阻止读取旧值）、
  P5（镜像只在提交后写入）、P3（跨模型引用只用稳定标识）。

  这里证明的是“读取条件”而不是“计数器加一”：
  世代推进之后，旧映射、旧镜像与旧缓存即使仍留在容器里也读不出来；
  修订前策略（只递增 epoch、读取不设防）下同样的数据照样可读，见 `ScopeGaps.lean`。
-/
import NovaFEA.Semantics.Scope

namespace NovaFEA.Theorems

open NovaFEA.Core NovaFEA.Semantics

/-! ## 重复准备等价于从原声明重新准备 -/

/-- 重复准备得到同一份参考几何：先还原再调整，第二次调整仍在原始参考几何上积分权重。 -/
theorem prepare_geometry_idempotent (s : Session) (rows : List TieRow) (sc : NodeScope) :
    ((s.prepare rows sc).prepare rows sc).geometry = (s.prepare rows sc).geometry :=
  prepareGeometry_idempotent rows s.geometry

/-- 准备不写输入坐标：输入坐标只有解析器能写。 -/
theorem prepare_keeps_input (s : Session) (rows : List TieRow) (sc : NodeScope) :
    (s.prepare rows sc).geometry.input = s.geometry.input := rfl

/-- 重新准备不继承上一次的运动状态：已接受状态、派生映射与镜像全部作废。 -/
theorem invalidate_clears_state (s : Session) :
    s.invalidate.accepted = none ∧
    s.invalidate.scope = ⟨[]⟩ ∧
    s.invalidate.mirrors = ⟨[]⟩ ∧
    s.invalidate.geometry = restore s.geometry ∧
    s.invalidate.generation = s.generation + 1 :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- 重新导入模型后从原声明开始：几何回到输入坐标，派生数据与状态全部作废。 -/
theorem reimport_starts_from_declarations (s : Session) (a : Analysis) (nodes : List NodeUid)
    (input : NodeUid → Int) :
    (s.reimport a nodes input).accepted = none ∧
    (s.reimport a nodes input).scope = ⟨[]⟩ ∧
    (s.reimport a nodes input).mirrors = ⟨[]⟩ ∧
    (s.reimport a nodes input).geometry = { input := input, position := input, backup := none } ∧
    (s.reimport a nodes input).generation = s.generation + 1 :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- 切换分析类型与重新准备同样作废派生数据与求解状态。 -/
theorem switchAnalysis_drops_state (s : Session) (a : Analysis) :
    (s.switchAnalysis a).accepted = none ∧
    (s.switchAnalysis a).scope = ⟨[]⟩ ∧
    (s.switchAnalysis a).mirrors = ⟨[]⟩ ∧
    (s.switchAnalysis a).analysis = a ∧
    (s.switchAnalysis a).generation = s.generation + 1 :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ## 旧数据不可读 -/

/-- 重新准备之后，上一份离散问题的自由度映射无法通过读取条件。 -/
theorem stale_scope_unreadable_after_invalidate (s : Session) (d : Derived NodeScope)
    (hd : d ∈ s.scope.entries) (h : s.scope.fresh s.generation) :
    readDerived s.invalidate.planStamp d = none :=
  stale_unreadable d s.generation s.owner 0 (h d hd)

/-- 重新准备之后，上一次求解留下的节点镜像无法通过读取条件。 -/
theorem stale_mirror_unreadable_after_invalidate (s : Session) (d : Derived (NodeUid → Int))
    (hd : d ∈ s.mirrors.entries) (h : s.mirrors.fresh s.generation) :
    readDerived s.invalidate.mirrorStamp d = none :=
  stale_unreadable d s.generation s.owner 0 (h d hd)

/-- 即使旧数据仍留在容器里（修订前策略只递增 epoch），世代推进后也读不出任何一项。 -/
theorem bumpOnly_reads_nothing_stale (s : Session) (h : s.derivedFresh) :
    s.bumpOnly.readScope = none ∧ s.bumpOnly.readMirrors = none := by
  obtain ⟨hs, hm⟩ := h
  constructor
  · unfold Session.readScope Session.planStamp Session.bumpOnly
    dsimp only
    rw [cache_read_stale_empty s.scope s.generation s.owner 0 hs]
    rfl
  · unfold Session.readMirrors Session.mirrorStamp Session.bumpOnly
    dsimp only
    rw [cache_read_stale_empty s.mirrors s.generation s.owner s.revision hm]
    rfl

/-- 列表头部是某元素时，该元素在列表里。 -/
theorem mem_of_head?_eq_some {α : Type} {l : List α} {a : α} (h : l.head? = some a) :
    a ∈ l := by
  cases l with
  | nil => cases h
  | cons x xs =>
    have hx : x = a := by simpa using h
    subst hx
    exact List.mem_cons_self

/-- 合法读取只返回当前世代的数据：会话里读到的映射与镜像都产生于当前世代。 -/
theorem session_reads_are_current (s : Session) (sc : NodeScope) (m : NodeUid → Int)
    (hsc : s.readScope = some sc) (hm : s.readMirrors = some m) :
    ∃ d ∈ s.scope.entries, d.stamp = s.planStamp ∧ d.value = sc ∧
    ∃ d' ∈ s.mirrors.entries, d'.stamp = s.mirrorStamp ∧ d'.value = m := by
  unfold Session.readScope at hsc
  unfold Session.readMirrors at hm
  have hmem : sc ∈ s.scope.read s.planStamp := mem_of_head?_eq_some hsc
  have hmem' : m ∈ s.mirrors.read s.mirrorStamp := mem_of_head?_eq_some hm
  obtain ⟨d, hd, hgd, hvd⟩ := cache_read_current s.planStamp s.scope sc hmem
  obtain ⟨d', hd', hgd', hvd'⟩ := cache_read_current s.mirrorStamp s.mirrors m hmem'
  exact ⟨d, hd, hgd, hvd, d', hd', hgd', hvd'⟩

/-! ## 镜像与权威状态 -/

/-- 提交后的镜像在同一世代可读，且与权威状态一致。 -/
theorem commit_mirror_matches_accepted (s : Session) (u : NodeUid → Int) :
    (s.commit u).readMirrors = some u ∧
    (s.commit u).accepted = some u ∧
    (s.commit u).generation = s.generation := by
  refine ⟨?_, rfl, rfl⟩
  unfold Session.readMirrors Session.commit Cache.read
  simp [readDerived, Session.mirrorStamp]

/-- 提交不推进世代：镜像与权威状态属于同一份离散问题。 -/
theorem commit_keeps_generation (s : Session) (u : NodeUid → Int) :
    (s.commit u).generation = s.generation := rfl

/-- 重新准备后，先前的提交不再可见：镜像不可读，权威状态被清空。 -/
theorem invalidate_hides_previous_commit (s : Session) (u : NodeUid → Int) :
    (s.commit u).invalidate.readMirrors = none ∧
    (s.commit u).invalidate.accepted = none ∧
    (s.commit u).invalidate.readScope = none := by
  refine ⟨?_, rfl, ?_⟩
  · unfold Session.readMirrors Session.invalidate Cache.read
    simp
  · unfold Session.readScope Session.invalidate Cache.read
    simp

theorem foreign_unreadable {α : Type} (d : Derived α) (cur : Stamp)
    (h : d.stamp.owner ≠ cur.owner) : readDerived cur d = none :=
  readDerived_none_of_ne cur d (fun e => h (congrArg Stamp.owner e))

theorem commit_replaces_mirror (s : Session) (u v : NodeUid → Int) :
    (s.commit u).mirrors.read ((s.commit u).commit v).mirrorStamp = [] ∧
    (s.commit u).readScope = s.readScope := by
  refine ⟨?_, rfl⟩
  simp [Session.commit, Session.mirrorStamp, Cache.read, readDerived]

theorem old_caches_rejected (s : Session) (a : Analysis) (ns : List NodeUid)
    (x : NodeUid → Int) (h : s.derivedFresh) :
    s.scope.read (s.reimport a ns x).planStamp = [] ∧
    s.mirrors.read (s.reimport a ns x).mirrorStamp = [] ∧
    s.scope.read (s.switchAnalysis a).planStamp = [] ∧
    s.mirrors.read (s.switchAnalysis a).mirrorStamp = [] := by
  have hs := cache_read_stale_empty s.scope s.generation s.owner 0 h.1
  have hm := cache_read_stale_empty s.mirrors s.generation s.owner 0 h.2
  exact ⟨hs, hm, hs, hm⟩

theorem prepare_commit_fresh (s : Session) (rows : List TieRow) (sc : NodeScope)
    (u : NodeUid → Int) : ((s.prepare rows sc).commit u).derivedFresh := by
  simp [Session.derivedFresh, Cache.fresh, Session.prepare, Session.invalidate,
    Session.materialize, Session.commit, Session.planStamp]

theorem reprepare_from_input (s : Session) (a : Analysis) (ns : List NodeUid)
    (x u : NodeUid → Int) (r t : List TieRow) (p q : NodeScope) :
    let fresh := s.reimport a ns x
    let retry := ((fresh.prepare r p).commit u).prepare t q
    retry.geometry = adjust t ⟨x, x, none⟩ ∧ retry.readScope = some q ∧
    retry.readMirrors = none ∧ retry.accepted = none := by
  simp [Session.prepare, Session.reimport, Session.invalidate, Session.materialize,
    Session.commit, Session.readScope, Session.readMirrors, Session.planStamp,
    Cache.read, readDerived, restore_adjust, restore_restore]
  rfl

theorem failed_prepare_cleanup (s : Session) (r : List TieRow) (p : NodeScope) :
    (s.prepare r p).abortPreparation = s.invalidate := by
  simp [Session.prepare, Session.materialize, Session.abortPreparation, Session.invalidate,
    restore_adjust, restore_restore]

theorem observe_wrong_field (s : Session) (d : Derived (Equation → Int)) (n : NodeUid)
    (h : d.stamp ≠ s.mirrorStamp) : s.observe d n = none := by
  simp [Session.observe, readDerived_none_of_ne _ _ h]

theorem observe_after_commit (s : Session) (rows : List TieRow) (sc : NodeScope)
    (u : NodeUid → Int) (f : Equation → Int) (n : NodeUid) :
    let t := (s.prepare rows sc).commit u
    t.observe ⟨f, t.mirrorStamp⟩ n = readNode sc f n := by
  simp [Session.observe, Session.prepare, Session.commit, Session.readScope,
    Session.materialize, Session.planStamp, Cache.read, readDerived]

end NovaFEA.Theorems
