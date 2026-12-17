/-
  会话：准备、重新准备、重新导入、切换分析与提交镜像。

  对应 C++：`prepare::prepare` 与 `discard_preparation`
  （`system/prepare/PrepareAnalysis.cpp`）、`DataContext::clear` 与 `data::reset_derived`
  （`system/state/ModelScope.cpp`）、`state::StateManager` 的 `reset` / `accept_trial`
  与节点镜像写入。

  设计原则：P2（派生数据声明依赖，依赖变化时失效）、P3（跨模型引用只用稳定标识）、
  P5（镜像只在提交后写入）。

  简化（有意为之）：
  - 离散问题在这里只体现为“作用域链”（自由度映射）与参考几何，不重复 01 阶段的绑定内容。
  - 已接受状态只保留按稳定标识索引的位移；单元历史与接触历史在 `Core/Identity.lean`
    中单独讨论它们的键。
  - `bumpOnly` 是修订前策略：只递增 epoch，不清空派生数据，也不校验读取。
    保留它是为了说明“只证明 epoch 加一”为什么不够。
-/
import NovaFEA.Core.Capability
import NovaFEA.Core.Derived
import NovaFEA.Core.Geometry

namespace NovaFEA.Semantics

open NovaFEA.Core

/-- 一次求解会话：模型声明、派生数据与已接受状态。 -/
structure Session where
  owner : Nat
  revision : Nat
  /-- 模型世代：重新导入、重新准备或重置状态时递增。 -/
  generation : Generation
  analysis : Analysis
  /-- 模型声明的节点（稳定标识）。 -/
  nodes : List NodeUid
  /-- 输入坐标、参考构形与调整前坐标。 -/
  geometry : Geometry
  /-- 自由度映射（依赖离散问题）。 -/
  scope : Cache NodeScope
  /-- 节点上的状态镜像（依赖已接受状态）。 -/
  mirrors : Cache (NodeUid → Int)
  /-- 已接受位移（权威，按稳定标识索引）。 -/
  accepted : Option (NodeUid → Int)

def Session.planStamp (s : Session) : Stamp := ⟨s.owner, s.generation, 0⟩
def Session.mirrorStamp (s : Session) : Stamp := ⟨s.owner, s.generation, s.revision⟩

/-- `discard_preparation`：丢弃上一份离散问题的派生数据与求解状态，
    还原参考几何，世代加一。 -/
def Session.invalidate (s : Session) : Session :=
  { s with
    revision := 0
    generation := s.generation + 1
    geometry := restore s.geometry
    scope := ⟨[]⟩
    mirrors := ⟨[]⟩
    accepted := none }

/-- 物化离散问题：作用 Tie ADJUST，并写入本次世代的自由度映射。 -/
def Session.materialize (s : Session) (rows : List TieRow) (scope : NodeScope) : Session :=
  { s with
    geometry := adjust rows s.geometry
    scope := ⟨[{ value := scope, stamp := s.planStamp }]⟩ }

/-- `prepare()`：先作废上一份离散问题，再物化新的离散问题。 -/
def Session.prepare (s : Session) (rows : List TieRow) (scope : NodeScope) : Session :=
  (s.invalidate).materialize rows scope

/-- 重新导入模型：声明整体替换，派生数据与求解状态全部作废。 -/
def Session.reimport (s : Session) (a : Analysis) (nodes : List NodeUid)
    (input : NodeUid → Int) : Session :=
  { s with
    revision := 0
    generation := s.generation + 1
    analysis := a
    nodes := nodes
    geometry := { input := input, position := input, backup := none }
    scope := ⟨[]⟩
    mirrors := ⟨[]⟩
    accepted := none }

/-- 切换分析类型：与重新准备同样作废派生数据与求解状态。 -/
def Session.switchAnalysis (s : Session) (a : Analysis) : Session :=
  { s.invalidate with analysis := a }

/-- 提交一个增量：权威状态更新，镜像在同一世代写入。 -/
def Session.commit (s : Session) (u : NodeUid → Int) : Session :=
  { s with
    revision := s.revision + 1
    accepted := some u
    mirrors := ⟨[{ value := u, stamp := ⟨s.owner, s.generation, s.revision + 1⟩ }]⟩ }

/-- 修订前策略：只递增 epoch，既不清空派生数据也不校验读取。 -/
def Session.bumpOnly (s : Session) : Session :=
  { s with generation := s.generation + 1 }

/-- 当前世代下可读的自由度映射。 -/
def Session.readScope (s : Session) : Option NodeScope :=
  (s.scope.read s.planStamp).head?

/-- 当前世代下可读的节点镜像。 -/
def Session.readMirrors (s : Session) : Option (NodeUid → Int) :=
  (s.mirrors.read s.mirrorStamp).head?

/-- 会话里的派生数据都不新于当前世代。 -/
def Session.derivedFresh (s : Session) : Prop :=
  s.scope.fresh s.generation ∧ s.mirrors.fresh s.generation

/-- 已物化部分数据后出错，撤销调整并清除本轮产物。 -/
def Session.abortPreparation (s : Session) : Session :=
  { s with geometry := restore s.geometry, scope := ⟨[]⟩, mirrors := ⟨[]⟩, accepted := none }

/-- 通过当前计划读已接受的方程向量。映射和向量分别验证，未提交时不可见。 -/
def Session.observe (s : Session) (field : Derived (Equation → Int)) (uid : NodeUid) :
    Option Int := do
  let _ ← s.accepted
  let sc ← s.readScope
  let f ← readDerived s.mirrorStamp field
  readNode sc f uid

end NovaFEA.Semantics
