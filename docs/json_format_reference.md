# NovaFEA JSON 格式参考

## 目录

- [概述](#概述)
- [文件结构](#文件结构)
- [解析顺序与依赖](#解析顺序与依赖)
- [详细说明](#详细说明)
  - [1. Material（材料）](#1-material材料)
    - [1.1 线弹性材料 (typeid: 1)](#11-线弹性材料-typeid-1)
    - [1.2 减缩多项式超弹材料 (typeid: 102)](#12-减缩多项式超弹材料-typeid-102)
    - [1.3 Hyperfoam 材料 (typeid: 104)](#13-hyperfoam-材料-typeid-104)
    - [未来扩展](#未来扩展)
  - [2. Property（属性 / 截面）](#2-property属性--截面)
    - [2.1 固体单元属性 (typeid: 1)](#21-固体单元属性-typeid-1)
  - [3. Mesh（网格）](#3-mesh网格)
    - [3.1 Nodes（节点）](#31-nodes节点)
    - [3.2 Elements（单元）](#32-elements单元)
  - [4. NodeSet（节点集）](#4-nodeset节点集)
  - [5. EleSet（单元集）](#5-eleset单元集)
  - [5.5 Contact（接触与绑定）](#55-contact接触与绑定)
    - [5.5.1 general（通用接触）](#551-general通用接触)
    - [5.5.2 tie（绑定）](#552-tie绑定)
    - [5.5.3 诊断输出](#553-诊断输出)
  - [6. Curve（时间曲线）](#6-curve时间曲线)
  - [7. Load（载荷）](#7-load载荷)
    - [7.1 节点载荷 (typeid: 1)](#71-节点载荷-typeid-1)
    - [未来扩展](#未来扩展-1)
  - [8. Boundary（边界条件）](#8-boundary边界条件)
    - [8.1 单点约束 (typeid: 1)](#81-单点约束-typeid-1)
  - [9. Analysis（分析设置）](#9-analysis分析设置)
  - [10. Output（输出请求）](#10-output输出请求)
- [完整示例](#完整示例)
- [使用方法](#使用方法)
  - [命令行（批处理模式）](#命令行批处理模式)
  - [交互 / 脚本模式](#交互--脚本模式)
  - [注释支持](#注释支持)

## 概述

NovaFEA 支持使用 JSON 格式定义有限元模型。JSON 格式比传统的 `.xfem` 文本格式更易读、更易解析，并且支持注释（使用 `.jsonc` 扩展名）。

JSON 解析器（`system/parser_json/JsonParser.cpp`）基于 nlohmann::json 实现，采用 N-Step 解析策略，严格按照实体依赖顺序解析，并以 ECS（EnTT）Plan B 引用模式建立实体间关系。

## 文件结构

完整的 JSON 文件结构如下（所有顶层键均为可选，按需提供）：

```jsonc
{
    "material": [ /* 材料定义 */ ],
    "property": [ /* 属性（截面）定义 */ ],
    "mesh": {
        "nodes":    [ /* 节点定义 */ ],
        "elements": [ /* 单元定义 */ ]
    },
    "nodeset":  [ /* 节点集定义 */ ],
    "eleset":   [ /* 单元集定义 */ ],
    "contact":  [ /* 接触定义 */ ],
    "curve":    [ /* 时间曲线定义 */ ],
    "load":     [ /* 载荷定义 */ ],
    "boundary": [ /* 边界条件定义 */ ],
    "analysis": [ /* 分析设置（数组，取第一个元素生效）*/ ],
    "output":   { /* 输出请求（单个全局对象）*/ }
}
```

## 解析顺序与依赖

解析器按以下依赖顺序解析各实体（摘自 `JsonParser.h`）：

1. **Material**（无依赖）
2. **Property**（依赖 Material）
3. **Node**（无依赖）
4. **Element**（依赖 Node、Property）
5. **NodeSet**（依赖 Node）
6. **EleSet**（依赖 Element）
7. **Curve**（无依赖，须先于 Load）
8. **Contact**（依赖 EleSet）
9. **Load**（依赖 Curve）
10. **Boundary**（无依赖）
11. **Apply Load**（依赖 Load、NodeSet）
12. **Apply Boundary**（依赖 Boundary、NodeSet）
13. **Analysis / Output**（最后解析）

## 详细说明

### 1. Material（材料）

材料是独立的实体，通过 `mid` (Material ID) 标识。

#### 1.1 线弹性材料 (typeid: 1)

```jsonc
{
    "mid": 1,           // Material ID（必填）
    "typeid": 1,        // 类型：1 = 各向同性线弹性
    "rho": 1000.0,      // 密度（必填）
    "E": 2e9,           // 弹性模量（必填）
    "nu": 0.3           // 泊松比（必填）
}
```

> **注意**：缺少 `mid` / `typeid` / `rho` / `E` / `nu` 任一必填字段会导致解析失败。重复 `mid` 会告警并跳过。

#### 1.2 减缩多项式超弹材料 (typeid: 102)

减缩多项式（Reduced Polynomial / Yeoh 形式）超弹材料，仅支持隐式 NLGEOM（大变形）求解路径
（对应 Abaqus `*HYPERELASTIC, REDUCED POLYNOMIAL, N=1..3`）：

```jsonc
{
    "mid": 1,                  // Material ID（必填）
    "typeid": 102,             // 类型：102 = Reduced Polynomial N=1..3
    "rho": 1000.0,             // 密度（必填）
    "c_i0": [4038461.54],      // 偏量系数 [C10, C20, C30]（必填，长度 N ∈ [1,3]）
    "d_i": [1.142857e-07],     // 体积系数 [D1, D2, D3]（必填，与 c_i0 等长）
    "E": 2.1e7,                // 沙漏尺度回退杨氏模量（可选，缺省按 mu0=2*C10、K0=2/D1 推导）
    "nu": 0.3                  // 沙漏尺度回退泊松比（可选，默认 0.3）
}
```

应变能势：

\[ W = \sum_{i=1}^{N} C_{i0}\,(\bar I_1-3)^i + \sum_{i=1}^{N} \frac{1}{D_i}(J-1)^{2i} \]

**说明**：
- `c_i0` / `d_i` 长度必须一致且 ≤ 3，否则解析报错中止
- `E` / `nu` 仅作为沙漏模量的回退值（UEL props(10:11) 语义）；生产路径的沙漏模量由
  T036/T041 状态公式从上一收敛增量状态推导，一般无需提供
- 单元内核为 Puso (2000) §5.3 总位移超弹格式（真体积均值场 + 状态公式沙漏模量 +
  §5.1 稳定化总位移回放），移植自（已移除的）vuel 子模块 `src/uel_implicit_puso53*.for`
- Ogden (103) / Polynomial (101) 等其他超弹形式尚未接入 JSON 解析

#### 1.3 Hyperfoam 材料 (typeid: 104)

Hyperfoam 直接系数材料（对应 Abaqus `*HYPERFOAM, N=1/2`，等温、隐式静力 NLGEOM）：

```jsonc
{
    "mid": 1,                  // Material ID（必填）
    "typeid": 104,             // 类型：104 = Hyperfoam
    "rho": 0.0,                // 密度（可选）
    "mu": [1.0, 0.5],          // 有序 mu_i（长度 N ∈ {1,2}，必填）
    "alpha": [2.0, 4.0],       // 有序 alpha_i（与 mu 等长，必填）
    "nu": [0.1, 0.35]          // 有序 nu_i（与 mu 等长；缺省全部按 0 处理）
}
```

应变能势与名义应力（`beta_i = nu_i / (1 - 2 nu_i)`，`J = det F`）：

\[ W = \sum_i \frac{2\mu_i}{\alpha_i^2}\left[\sum_{a=1}^3(\lambda_a^{\alpha_i}-1)+\frac{J^{-\alpha_i\beta_i}-1}{\beta_i}\right] \]

\[ \tau = \sum_i \frac{2\mu_i}{\alpha_i}\left[b^{\alpha_i/2}-J^{-\alpha_i\beta_i}I\right],\quad \sigma=\tau/J \]

**说明**：
- `mu` / `alpha` 必须等长且长度 N ∈ {1,2}；`nu` 省略时按 0，给出时必须与 N 等长
- 首版仅在 C3D4（Tet4）+ 隐式非线性静力下可用；C3D8R 等其他单元组合在准备阶段拒绝
- 旧 `typeid` 1/102 含义不变；Abaqus 导入导出保留每项独立的 `mu/alpha/nu` 顺序

#### 未来扩展

组件层（`material_components.h`）已预留以下类型定义，但 JSON 解析尚未接入：

```jsonc
{"mid": 2, "typeid": 101, "order": 2, "c_ij": [...], "d_i": [...]}   // Polynomial
{"mid": 4, "typeid": 103, "order": 2, "mu_i": [...], "alpha_i": [...], "d_i": [...]}  // Ogden

// 塑性材料（预留）
{"mid": 5, "typeid": 301, ...}   // IsotropicPlasticJC (LAW2)
{"mid": 6, "typeid": 302, ...}   // RateDependentPlastic (LAW36)
```

### 2. Property（属性 / 截面）

属性定义单元的截面与积分特性，并通过 `mid` 引用材料。材料绑定实际通过 `MaterialBinding` 完成（解析器在 Step 4.5 自动为每个 Property 建立 Part 与绑定关系）。

#### 2.1 固体单元属性 (typeid: 1)

```jsonc
{
    "pid": 1,                       // Property ID（必填）
    "typeid": 1,                    // 类型：1 = 固体单元
    "mid": 1,                       // 引用的 Material ID（必填）
    "integration_network": 2,       // 积分点数，默认 1（可选）
    "formulation": "C3D8",          // 单元公式身份（可选，见下）
    "kinematic_formulation": "TL",  // 大变形运动学公式：Auto / UL / TL（可选，缺省 Auto）
    "hourglass_control": "eas"      // 沙漏控制，默认 ""（可选）
}
```

**字段说明**：
- `integration_network`：积分点数（如 Hex8 全积分 8 或每方向 2、缩减积分 1）
- `formulation`：显式单元公式名，可选。接受 Abaqus 名（`C3D8`、`C3D8I`、`C3D8R`、`C3D4`、`C3D10`、`C3D20`）与 Simdroid 名（`Hex8`、`Hex8RPH`、`Tet4` 等）。省略时按 `integration_network` 推导：308 且 1 点 → `C3D8R`，308 且 2 或 8 点 → `C3D8`，304 → `C3D4`，310(4 点) → `C3D10`，320(27 点) → `C3D20`；`C3D8I` 与 `C3D8` 同为 8 点规则，无法由积分点推导，必须显式指定。显式值与积分点规则冲突（如 `C3D8R` 配 8 点）会在准备阶段报错。
- `kinematic_formulation`：大变形运动学公式，可选，取值 `Auto`（缺省，等价于省略）、`UL`、`TL`。偏好跟随 Property（同一材料可被多个 Property 引用），由准备阶段结合公式、分析和材料解析：C3D4 隐式静力 NLGEOM 下，线弹性材料缺省/`Auto`/显式 `UL` 绑定 UL 算子，Hyperfoam 材料缺省/`Auto`/显式 `TL` 绑定 TL 算子；显式选择与材料或分析不相容时在准备阶段拒绝（例如 C3D4 + 线弹性 + 显式 `TL`、C3D4 + Hyperfoam + 显式 `UL`、其他单元或非 NLGEOM 分析的显式 `UL`/`TL`）。JSON 导出保留显式声明的字段值（包括显式 `Auto`），不会把 `Auto` 写成运行期解析出的默认值；Abaqus 输入无法表达该偏好，导出时记录模型诊断。
- `hourglass_control` 可取值：`eas`、`rph`、`enhanced`、`stiffness`、`relax_stiffness`、`standard`、`viscous`、`""`（无）。当前缩减积分内核固定使用 enhanced assumed strain：`eas`/`enhanced`/空值与之一致，其他取值会被记录为「已识别但未生效」警告，不影响求解。

**说明**：
- 一个 Material 可以被多个 Property 引用
- `mid` 必须指向已定义的 Material，否则该 Property 被跳过；重复 `pid` 也会被跳过
- 未知 `typeid` 会报错并**中止整个解析**
- 显式 `formulation` 无法由 `integration_network` 推导时，`JsonExporter` 才会在保存的 JSONC 中写出该字段；其余情况保持原有文件内容不变
- 每个 Property 自动生成名为 `Part_pid_<pid>` 的 Part（含 `MaterialBinding`）和对应单元集，派生实体带 `Component::JsonDerived` 标记
- 未来可扩展 Shell Property、Beam Property 等

### 3. Mesh（网格）

#### 3.1 Nodes（节点）

```jsonc
{
    "nid": 1,       // Node ID
    "x": 1.0,       // X 坐标
    "y": 1.0,       // Y 坐标
    "z": 1.0        // Z 坐标
}
```

#### 3.2 Elements（单元）

```jsonc
{
    "eid": 1,                           // Element ID
    "etype": 308,                       // 单元类型，308 = Hexa8
    "pid": 1,                           // 引用的 Property ID
    "nids": [5, 6, 8, 7, 1, 2, 4, 3]   // 节点 ID 列表
}
```

**支持的单元类型 (etype)**：
- `102`: Line2（2 节点线单元）
- `103`: B31（梁单元，导出用）
- `203`: Triangle3（3 节点三角形）
- `204`: Quad4（4 节点四边形）
- `304`: Tetra4（4 节点四面体）
- `306`: Wedge6（6 节点楔形）
- `308`: Hexa8（8 节点六面体）
- `310`: Tetra10（10 节点四面体）
- `320`: Hexa20（20 节点六面体）

**说明**：
- `pid` 必须指向已定义的 Property，否则该单元被跳过；重复 `eid` 也会被跳过
- `nids` 中任一节点未定义会报错并**中止整个解析**

> **注意**：当前求解器的刚度/质量组装内核覆盖 `308`（`C3D8R`、`C3D8`、`C3D8I`）和 `304`（`C3D4`），线性静力与非线性静力（NLGEOM）都可用；`310`（C3D10）与 `320`（C3D20）线性静力与非线性静力都可用（NLGEOM 走逐积分点 HW 中点增量内核：C3D10 为 4 高斯点，C3D20 为 27 高斯点）；其余类型仅保证解析与导出。显式分析目前只有 `C3D8R` 与 `C3D4` 有内力内核。

### 4. NodeSet（节点集）

节点集用于定义一组节点，通常用于施加边界条件或载荷。

```jsonc
{
    "nsid": 1,              // NodeSet ID
    "name": "fix",          // 节点集名称，默认 "nodeset_<nsid>"（可选）
    "nids": [3, 4, 7, 8]    // 包含的节点 ID 列表
}
```

**说明**：
- `nids` 中未定义的节点 ID 会告警并跳过（不影响其余节点）
- 成员按节点实体去重，重复出现的节点只保留一次，顺序保持首次出现顺序

### 5. EleSet（单元集）

单元集用于定义一组单元，用于分析或后处理。

```jsonc
{
    "esid": 1,      // EleSet ID
    "name": "all",  // 单元集名称，默认 "eleset_<esid>"（可选）
    "eids": [1]     // 包含的单元 ID 列表
}
```

**说明**：
- `eids` 中未定义的单元 ID 会告警并跳过（不影响其余单元）

### 5.5 Contact（接触与绑定）

接触是抽象的定义实体，通过引用 EleSet（`esid`）声明接触面。支持两类定义：
`type: "general"`（无摩擦罚函数通用接触）与 `type: "tie"`（绑定；罚函数或精确
自由度消元）。`general` 在显式动力学与隐式非线性静力（NLGEOM）路径均可用；
`tie` 在线性静力与隐式非线性静力路径可用，其中点面绑定
（`tie_type: "node_to_surface"`）目前仅线性静力支持。**同一 EleSet 不得同时被
tie 与 general contact 引用**（解析报错中止）。

#### 5.5.1 general（通用接触）

```jsonc
{
    "ctid": 1,               // Contact ID（必填，整数；命名为 ctid 以避开 Curve 的 cid）
    "name": "gc",            // 名称（可选，默认无）
    "type": "general",       // 类型（可选，默认 "general"）
    "surfaces": [1, 2],      // 接触面引用的 EleSet ID 列表（必填，≥1 项）
    "self_contact": false,   // 自接触开关（可选，默认 false；解析但不支持）
    "exclude": [[1, 2]],     // 排除的表面对（可选；元素为 [esid_a, esid_b]）
    "stiffness_scale": 1.0,  // 罚刚度缩放因子（可选，默认 1.0，必须为正数）
    "friction": {            // 库仑摩擦（可选，缺省无摩擦；仅隐式 NLGEOM 路径）
        "coefficient": 0.3,          // 摩擦系数 mu（可选，默认 0 = 无摩擦，须 ≥ 0）
        "shear_stiffness_scale": 1.0 // 切向罚刚度缩放 k_t = scale × k_n（可选，默认 1.0，须为正数）
    },
    "normal_behavior": "penalty"  // 法向行为（可选，默认 "penalty"；仅隐式 NLGEOM 路径）
                                  // "penalty" = 罚函数；"augmented_lagrange" = 增广拉格朗日
}
```

**接触面的确定**：每个 `surfaces` 条目引用一个 EleSet；预处理阶段经 `TopologyData` 提取该 EleSet 内实体单元的**外表面**（仅被一个单元共享的面）作为接触面。面节点序保持单元局部面定义，法向在求解时按父单元质心几何定向。

**接触检测与力计算**（显式每步执行）：

- 桶排序（均匀网格）全局搜索候选配对；排除同体（`self_contact=false` 时）、`exclude` 命中的表面对、以及节点自身所属面
- 单侧配对：面 `i` 的节点作为从节点仅对面 `j > i` 的主面检测（经典主从语义，每个几何干涉只建模一次）
- 节点到面做平面投影，投影需落在面多边形内（含边界）；带限过滤剔除几何上的非局部假贯入
- 罚刚度为质量基 `k = 0.05 × stiffness_scale × m_slave / dt²`，并施加法向粘性阻尼（0.1 临界阻尼比）抑制接触振铃；主面反力按形函数权分配
- 接触力作为独立的节点力贡献（`ContactForce`）参与显式积分净力合成，动量严格成对守恒

**接触检测与力计算**（隐式 NLGEOM，每 Newton 迭代以 `x0 + u_trial` 重估，状态自由、不污染 `Position`）：

- 与显式共享同一套桶搜索 + 投影几何（`ContactGeometry`），同样排除同体/排除对/自身面
- 激活带宽：`gap ≤ 0.05 × 搜索网格尺寸` 的对进入活跃集（提供切线刚度；`gap=0` 的对有力为零的切线，保证增量起步时切线非奇异）；仅 `gap < 0` 的对贡献罚力
- **罚刚度为刚度基**：`k = stiffness_scale × E_ref × h_char`，其中 `E_ref` 取从面侧材料弹性模量，`h_char` 取主面父单元特征长度（平行六面体体积^(1/3)；矩形 Hex8 为 `|det(x2−x1, x4−x1, x5−x1)|^(1/3)`，Tet4 为 `(|det(x2−x1, x3−x1, x4−x1)|/6)^(1/3)`）。注意与显式路径的质量基公式不同源，`stiffness_scale` 的参考量随求解器而异
- 切线取冻法向对称形式 `k·n·nᵀ`（一期不含几何刚度项）；接触残差计入内力（约束反力）
- 隐式接触收敛判据相对无接触路径放宽（力 1e-4 相对 + 1e-6 绝对，位移 1e-6 相对；残差滞留时接受当前状态），与接触类问题的工程惯例一致
- 保留"最深贯入只取一个主面"规则（一期简化假设）

**库仑罚摩擦**（隐式 NLGEOM，`friction` 提供且 `coefficient > 0` 时启用）：

- 增量式 return mapping：每个从节点对维护冻结锚点（增量提交时冻结的主面 +
  随动形函数权重 + 相对位置偏移），切向滑移相对锚点度量
- 试切向牵引 `t_trial = t_n − k_t·Δg_t`；`|t_trial| ≤ mu·p_n` 为 stick
  （粘着，切向力连续），否则 slip（滑移，切向力饱和于 `mu·p_n`，方向取
  `t_trial` 方向），`p_n` 为该对法向力，`k_t = shear_stiffness_scale × k_n`
- 状态接受语义（P5）：Newton 试算是接受状态的纯函数，不写历史；仅增量
  收敛提交时更新锚点/牵引/slip 标记；cutback 无需恢复；接触分离时历史清零
- 切线：stick 对携带完整对称块 `k_n·n·nᵀ + k_t·(I − n·nᵀ)`；slip 对仅保留
  法向块（文档化对称近似：省略非对称的 mu 法向-切向耦合项 `∂t/∂g_n`，
  保持 LDLT 适用）
- 摩擦只接隐式 general contact；tie（已约束全部方向）与显式路径不支持

**增广拉格朗日法向行为**（隐式 NLGEOM，`normal_behavior: "augmented_lagrange"`）：

- 每个接触对维护乘子估计 `lambda`（不增加自由度，复用罚切线与 LDLT）；
  Newton 内层法向力为 `p_n = max(0, lambda + k·max(0, −g_n))`
- 增量收敛后在试算状态上做乘子更新 `lambda ← max(0, lambda − k·g_n)`
  （带符号间隙：贯入对增大 lambda，张开对减小到 0），并以更新后的乘子
  重跑同一增量，直到修正量 `k·|g_n|` 低于 `1e-6 × 增量外力尺度`（外层上限
  30 次）；增量提交时试算乘子晋升为接受状态
- 收敛后贯入量远小于纯罚路径（乘子精确平衡外力），反力仍精确；
  与摩擦组合时库仑饱和值 `mu·p_n` 不再受罚贯入误差影响

**校验规则**：

- 缺少 `ctid` 或 `surfaces`（或 `surfaces` 为空/非数组）会报错并**中止整个解析**
- `surfaces` 中引用未定义的 `esid` 会报错并**中止整个解析**
- `exclude` 引用未定义的 `esid` 或格式不是二元数组会报错并**中止整个解析**
- 重复 `ctid` 会告警并跳过
- `type` 不是 `"general"` 或 `"tie"` 会告警"暂不支持"并跳过该接触定义
- `self_contact: true` 会告警"暂不支持"并跳过该接触定义
- `stiffness_scale` 非正或非数字时告警并使用默认值 1.0
- `friction` 不是对象会报错并**中止整个解析**；`coefficient` 为负或非数字时
  告警并使用 0（无摩擦）；`shear_stiffness_scale` 非正或非数字时告警并使用
  默认值 1.0
- `normal_behavior` 不是 `"penalty"` / `"augmented_lagrange"`（或非字符串）时
  告警并使用默认 `"penalty"`
- **tie 与 general contact 引用重叠的 EleSet 会报错并中止整个解析**（错误信息含 "overlap"）
- 预处理阶段若某接触面提取不到任何外表面（eleset 为空、无实体单元或无边界面），求解中止并报错

**求解器支持**：`general` 支持 `explicit` 与 `static`+`nlgeom`（隐式非线性静力）。线性静力路径忽略 `general` 定义。

#### 5.5.2 tie（绑定）

```jsonc
{
    "ctid": 1,                 // Contact ID（必填，整数）
    "name": "bond",            // 名称（可选，默认无）
    "type": "tie",             // 类型：绑定
    "tie_type": "surface_to_surface", // 约束类型（可选，默认 "surface_to_surface"）
                               // "surface_to_surface" = dual mortar S2S 权重（Puso 2004）
                               // "node_to_surface"   = 从节点对主面最近点投影 + 主面形函数
    "slave": 1,                // 从面 EleSet ID（给出 slave_nodes 时可省略；建议取网格较密一侧）
    "slave_nodes": [9, 11],    // 节点型从面（可选；Abaqus *SURFACE, TYPE=NODE 导入时写出）
    "master": 2,               // 主面 EleSet ID（必填；同一集合须显式指定双方不同面片）
    "position_tolerance": 0.15,// 绑定容差（可选；缺省：点面 5% / 面面 10% × 主面最长面片尺寸）
    "stiffness_scale": 1.0,    // 罚刚度缩放因子（可选，默认 1.0，必须为正数；仅 penalty 方法）
    "method": "penalty",       // 约束施加方法（可选，默认 "penalty"）
                               // "penalty"     = 位置修正罚函数 N2S（原有行为）
                               // "elimination" = 精确自由度消元（面面与点面共用；
                               //                 旧别名 "mortar" 仍可导入）
    "integration": "overlap",  // 面面权重积分：overlap（精确重叠积分）或 equal_weight（等权采样）
    "adjust": true             // 消元路径的从节点参考坐标调整，默认 true
}
```

**语义**（position-adjusted 罚绑定，对应 Abaqus `*TIE`）：

- 从面候选节点取从面 EleSet 外表面中**外法向指向主面一侧**的面的节点
- 预处理在参考构形一次性计算投影、形函数权重与初始偏距并冻结（几何冻结，Newton 看到光滑约束）；从节点到主面的最近可投影面距离 ≤ `position_tolerance` 时绑定，容差外的从节点**逐节点告警**（`untied slave node`，含节点号与距离）并保持自由
- 约束只作用于相对运动：`g(u) = u_s − Σ wᵢ·u_m,i = 0`，初始几何偏距被保留
- 罚刚度同 5.5.1 隐式公式（`k = stiffness_scale × E_ref × h_char`，`E_ref` 取从面侧材料，`h_char` 取主面父单元特征长度）
- SPC 优先于 tie：被绑定的从节点若同时被 SPC 约束，SPC 消去占优，tie 罚项的贡献进入反力

**面面绑定**（`tie_type: "surface_to_surface"` + `method: "elimination"`，旧别名 `"mortar"`；
Puso 2004 双 mortar S2S + 自由度消元）：

- 未指定面片时，从/主面取各自 eleset 外表面，双方均按外法向朝向对侧实体过滤界面，避免薄主块背面被重复积分。
- 可选 `slave_faces` / `master_faces` 显式指定 `[[element_id, face_id], ...]`，面号沿用 Abaqus `S1…S6`（例如 `"slave_faces": [[2, 1]]`）。面片须属于对应 eleset；显式选择优先于自动方向推断。双方可引用同一 eleset，但须同时显式选择且不能包含相同面片。此字段也支持 penalty 方法。
- INP `*TIE` 导入保留 `*SURFACE` 的单元和面号，JSON 导出/再导入保持这些选择。**无法解析的 `*TIE`（未定义曲面、引用未知 ELSET/单元、不支持的单元/面、主从共用同一面片）现在记为 Error 诊断，准备阶段拒绝分析**，不再静默跳过。
- 预处理在参考构形计算固定约束权重：每从侧面片构造 dual 基（式 18-20），段对
  投影/裁剪/Gauss-Radau 积分（式 5-8），按式 (22) 归一化为每从节点可变长稀疏行
  `u_A = Σ W_AB u_B`；权重对位移三分量一致
- `integration` 只有两种方法：`overlap` 为重叠区域裁剪积分（JSON 缺省），
  `equal_weight` 为等权采样。Abaqus INP 导入使用 `equal_weight`，JSON 导出保留该选择。
  等权采样逐个按**从面**类型选择：线性三角形 28 点、线性四边形 7×7 点（每方向
  `sqrt(3)/2·{-1,-2/3,…,1}`，点权重 A/49）、二阶三角形（T6）45 点
  （原生 S48 观测的加权重心格点）、二阶四边形（Q8）9×9 点（原生 S06 观测）；
  主面按自身 T3/Q4/T6/Q8 类型插值，支持三角形与四边形混合界面。要求平行平面、
  从面完整覆盖，线性 Q4 须为平行四边形。条件不满足时报错，不自动切换方法。
- 施加方式为自由度消元（式 23-25，`K' = TᵀKT`），无罚参数、无罚误差；SPC 优先
  于 tie（从节点被 SPC 约束时该行丢弃）；链式 tie（主节点同时是另一 tie 的从节点）报错
- 一个模型可以同时定义 penalty 和 mortar tie：先装配 penalty 刚度，再施加 mortar 消元。
- 当前主要适用范围：平面界面、从侧完整覆盖、不匹配网格。`adjust: true` 按固定权重
  调整从节点的参考坐标，之后计算刚度和载荷；`false` 保留原坐标。调整会检查关联单元
  的 Jacobian，暂不支持限制移动量的 shift 修正。重叠积分的覆盖不完整通过
  off-diagonal dual mass 比率告警。
- 非线性静力路径暂不支持：解析告警并忽略该绑定

**点面绑定**（`tie_type: "node_to_surface"` + `method: "elimination"`；Abaqus
`*TIE, TYPE=NODE TO SURFACE` 导入时映射到此组合）：

- 从侧是节点集合：`slave_nodes`（节点型从面，Abaqus `*SURFACE, TYPE=NODE`），
  或从面 EleSet 外表面中**外法向指向主面一侧**的面的节点；主侧必须是单元型曲面。
- 约束方程按 Abaqus 文档的传统 node-to-surface 方式：先求从节点在主面上的**最近点**，
  再以该点处的主面形函数作为约束系数，`u_s = Σ Nᵢ(ξ_p, η_p)·uᵢ`。面内投影落在
  面片外时取面片边界上的最近点（边界点权重由沿边参数给出）；多个主面等距时取
  输入顺序中的第一个，结果确定。
- 权重在参考构形冻结，按自由度消元施加（与面面绑定共用同一 `TieRow` 与
  `K' = TᵀKT` 路径）；SPC 优先，链式 tie 由消元展开，环状链报错。
- 距离超过 `position_tolerance`（缺省 5% × 主面最长面片尺寸）的从节点逐节点告警并
  保持自由；**若一个从节点都绑不上则报错中止**，避免绑定被静默忽略。
- `adjust: true` 把已绑从节点移动到加权主面位置（参考几何修正，先于所有几何相关
  计算），并检查关联单元的 Jacobian；`false` 保留原坐标。
- 当前限制（超出即报错，不做静默降级）：仅线性静力；仅线性主/从面片（二阶面片
  报错）；`method: "penalty"` 与节点型从面组合不支持；约束为纯位移插值，ADJUST=NO
  且存在初始间隙时未建模保留间隙的法向旋转耦合；主面按平面面片投影，翘曲四边形为
  近似。

**求解器支持**：`tie` 支持 `static`（线性静力）与 `static`+`nlgeom`（隐式非线性静力；仅 penalty 方法）。
点面绑定目前仅线性静力可用，其余分析在准备阶段拒绝。显式路径忽略 `tie` 定义。

#### 5.5.3 诊断输出

存在接触定义且命令行指定 `--output-csv` 时：

- 显式：写出 `<prefix>_contact.csv`（每行一个时间步）
- 隐式 NLGEOM：写出 `<prefix>_contact.csv`（每行一个收敛增量）

列格式相同：`time, active_pairs, max_penetration, px, py, pz, ke` 及每个接触面的合力 `s{i}_fx, s{i}_fy, s{i}_fz`（面序号按 `surfaces` 声明顺序；隐式路径 `px/py/pz/ke` 恒为 0）。

**预留扩展**：`self_contact`（自接触）、单体拉格朗日乘子（鞍点系统，需扩展
DofMap）、几何刚度项等将在后续版本接入（摩擦与增广拉格朗日已实现，见上）。

### 6. Curve（时间曲线）

时间曲线用于随时间缩放载荷值。每条曲线通过 `cid` 标识。

```jsonc
{
    "cid": 1,               // Curve ID（必填）
    "type": "linear",       // 曲线类型（必填）："linear" 或 "periodic"
    "x": [0.0, 1.0],        // 自变量数组（通常是时间）
    "y": [0.0, 1.0]         // 因变量数组（缩放因子）
}
```

**类型说明**：
- `linear`：分段线性插值，`x`/`y` 等长（Abaqus 表格幅值）
- `periodic`：Abaqus `*AMPLITUDE, DEFINITION=PERIODIC` 周期幅值，参数打包在 `x` 中、
  `y` 为空数组：`x = [N, ω, t0, A0, A1, B1, ...]`，求值
  `amp(t) = A0 + Σₙ [Aₙ·cos(nω(t−t0)) + Bₙ·sin(nω(t−t0))]`，要求 `x` 长度 ≥ 4 且
  `(长度−4)` 为偶数

**校验规则**：
- `linear` 曲线 `x` 与 `y` 数组长度必须一致，且不能为空，否则该曲线被跳过
- Load 未指定 `curve` 时，自动使用默认曲线 `cid: 0`（`type: "linear"`，`x: [0,1]`、`y: [1,1]`，即常值 1.0 不缩放）

### 7. Load（载荷）

载荷是抽象的定义，通过 NodeSet 应用到节点上。

#### 7.1 节点载荷 (typeid: 1)

```jsonc
{
    "lid": 1,       // Load ID（必填）
    "typeid": 1,    // 类型：1 = 节点载荷
    "nsid": 2,      // 应用到的 NodeSet ID（必填）
    "dof": "y",     // 载荷方向（必填）
    "value": 100.0, // 载荷值 N（必填）
    "curve": 1      // 时间曲线 ID（可选，默认使用 Curve 0）
}
```

**dof 取值**：
- 显式求解器 / 载荷装配支持：`"all"`（或 `"xyz"`，三方向同时施加）、`"x"`、`"y"`、`"z"`
- 线性静力求解器额外支持组合：`"xy"`、`"xz"`、`"yz"`（及逆序写法）

**说明**：
- 载荷按曲线缩放：实际载荷 = `value × curve(t)`
- 一个节点可同时被多个载荷引用（1-to-Many）
- `curve` 引用未定义的 Curve ID 时告警并忽略，回退到默认曲线 0
- 未知 `typeid` 会告警并跳过该载荷的参数

#### 未来扩展

```jsonc
// 压力载荷等面载荷类型尚未在 JSON 解析器中实现
```

### 8. Boundary（边界条件）

边界条件是抽象的定义，通过 NodeSet 应用到节点上。

#### 8.1 单点约束 (typeid: 1)

```jsonc
{
    "bid": 1,       // Boundary ID（必填）
    "typeid": 1,    // 类型：1 = SPC (Single Point Constraint)
    "nsid": 1,      // 应用到的 NodeSet ID（必填）
    "dof": "all",   // 约束自由度（必填），取值同 Load 的 dof
    "value": 0.0,   // 指定位移（必填）
    "curve": 1      // 幅值曲线 ID（可选；对应 *BOUNDARY, AMPLITUDE=...）
}
```

**说明**：
- `value` 是该自由度上的**指定位移**：`0.0` 表示固定，非零值即位移载荷（线性静力分析支持位移控制加载）
- `dof` 取值同第 7 节（`"all"` / `"xyz"` / `"x"` / `"y"` / `"z"` / `"xy"` / `"xz"` / `"yz"`）
- Boundary 通过 `nsid` 引用 NodeSet，应用到该集合中的所有节点
- 隐式非线性静力求解器中，指定了 `curve` 的边界按 `value × curve(t)` 逐增量求值；
  未指定 `curve` 时按 `value × (t / endtime)` 线性 RAMP（历史行为，保持不变）

### 9. Analysis（分析设置）

`analysis` 是**数组**，每个元素通过 `aid` 标识。**数组中第一个元素**被同步为 DataContext 的活动分析实体；文件中没有 `analysis` 字段时默认按 `static` 处理。

```jsonc
"analysis": [
    {
        "aid": 1,                    // Analysis ID（必填，整数）
        "analysis_type": "static",   // "static"（线性静力）或 "explicit"（显式动力学），默认 "static"
        "endtime": 1.0,              // 终止时间（可选）
        "fixed_time_step": 1.0,      // 固定时间步长（可选）
        "min_increment": 1e-6,       // 最小时间步长（可选）
        "max_increment": 0.1,        // 最大时间步长（可选）
        "nlgeom": false,             // 是否开启几何非线性（可选，默认 false）
        "output_time_intervals": [0.1],  // 精确输出时刻间隔（可选；来自 *OUTPUT, TIME INTERVAL）
        "convergence_control": {     // 平衡迭代收敛判据（可选；来自 *CONTROLS, PARAMETERS=FIELD）
            "residual_ratio": 5e-3,          // R_n：力残差比
            "correction_ratio": 1e-2,        // C_n：位移修正比
            "initial_avg_flux": 1e-2,        // q_0：时间平均力初值
            "user_avg_flux": 0.0,            // q_u：用户指定平均力，<=0 表示未指定
            "flux_epsilon": 1e-5,            // eps：零通量判定（相对时间平均力）
            "zero_flux_residual": 1e-5,      // 零通量时的残差判据（绝对量）
            "zero_flux_correction": 1e-3,    // C_eps：零通量时的位移修正比
            "linear_residual_ratio": 1e-8    // R_l：线性增量的残差比（数据行第 8 项）
        }
    }
]
```

**说明**：
- 重复 `aid` 会告警并跳过
- `analysis_type` 不是字符串、时间字段不是数字、`nlgeom` 不是布尔值时，对应字段被忽略（按默认值处理）
- `output_time_intervals` 非空时，隐式非线性静力求解在每次尝试前把步长截断到下一个输出时刻（该间隔的整数倍），截断不改写涨步控制器的候选步长；缺省或为空数组表示没有精确输出时刻要求
- `convergence_control` 缺省时模型沿用求解器原有的紧容差判据；给出时按 Abaqus/Standard 公开判据检查平衡。`linear_residual_ratio`（R_l）与 `residual_ratio` 相互独立：归一化残差不超过 `linear_residual_ratio` 时本增量响应视为线性，不再检查位移修正即接受

### 10. Output（输出请求）

`output` 是**单个对象**（非数组），当前只支持一个全局输出实体。

```jsonc
"output": {
    "node_output":    ["displacement"],   // 节点输出变量列表（可选）
    "element_output": ["stress", "strain", "vonmises"], // 单元输出变量列表（可选）
    "interval_time": 0.01                 // 输出时间间隔（可选）
}
```

**支持的输出变量**（大小写不敏感，无别名）：

| 位置 | 变量 | 含义 | 支持单元 |
|---|---|---|---|
| node | `displacement` | 节点位移矢量 | 全部 |
| element | `stress` | 积分点应力分量 S11,S22,S33,S12,S23,S13 | Tet4(304), C3D8R(308) |
| element | `strain` | 积分点应变分量 E11,E22,E33,E12,E23,E13 | Tet4(304), C3D8R(308) |
| element | `vonmises` | von Mises 等效应力（标量） | Tet4(304) |

**说明**：
- `node_output` / `element_output` 未提供时保持默认行为（输出位移，不输出单元场）
- 列表存在时按列表精确控制：例如 `node_output` 中不含 `displacement` 则不输出位移
- 不支持的单元类型输出 0 占位，保证数据数组长度一致

## 完整示例

以下是一个完整的单单元立方体模型（线性静力，节点力加载）：

```jsonc
{
    "material": [
        {"mid":1, "typeid":1, "rho":1000.0, "E":2e9, "nu":0.3}
    ],
    "property": [
        {"pid":1, "typeid":1, "mid":1, "integration_network":2, "hourglass_control":"eas"}
    ],
    "mesh": {
        "nodes": [
            {"nid":1, "x":1.0, "y":1.0, "z":1.0},
            {"nid":2, "x":1.0, "y":0.0, "z":1.0},
            {"nid":3, "x":1.0, "y":1.0, "z":0.0},
            {"nid":4, "x":1.0, "y":0.0, "z":0.0},
            {"nid":5, "x":0.0, "y":1.0, "z":1.0},
            {"nid":6, "x":0.0, "y":0.0, "z":1.0},
            {"nid":7, "x":0.0, "y":1.0, "z":0.0},
            {"nid":8, "x":0.0, "y":0.0, "z":0.0}
        ],
        "elements": [
            {"eid":1, "etype":308, "pid":1, "nids":[5, 6, 8, 7, 1, 2, 4, 3]}
        ]
    },
    "nodeset": [
        {"nsid":1, "name":"fix",  "nids":[3, 4, 7, 8]},
        {"nsid":2, "name":"load", "nids":[1, 2, 5, 6]}
    ],
    "eleset": [
        {"esid":1, "name":"all", "eids":[1]}
    ],
    "curve": [
        {"cid":1, "type":"linear", "x":[0.0, 1.0], "y":[0.0, 1.0]}
    ],
    "boundary": [
        {"bid":1, "typeid":1, "nsid":1, "dof":"all", "value":0.0}
    ],
    "load": [
        {"lid":1, "typeid":1, "nsid":2, "dof":"y", "value":100.0, "curve":1}
    ],
    "analysis": [
        {"aid":1, "analysis_type":"static", "endtime":1.0, "fixed_time_step":1.0}
    ],
    "output": {
        "node_output": ["displacement"],
        "interval_time": 1.0
    }
}
```

实际测试用例可参考 `test_case/implicit/element/hex8/legacy_implicit/hex8_mat1_im.jsonc`（最小模型）。完整模型可运行 `test_case/implicit/element/c3d8r/small_strain/T01/import_export.nova`，由原始 INP 生成 `T01_im.jsonc`。

## 使用方法

### 命令行（批处理模式）

```bash
# 解析并求解，输出 VTK 结果
NovaFEA_app -i model.jsonc --output result.vtk

# 解析并求解，输出 CSV 结果（Abaqus 格式，<prefix>_disp.csv / <prefix>_elements.csv）
NovaFEA_app -i model.jsonc --output-csv result

# 仅导入并导出预处理网格
NovaFEA_app -i model.jsonc -e output.jsonc
```

主要选项（`NovaFEA_app --help`）：
- `--input-file, -i <file>`：输入文件（`.json` / `.jsonc`，按扩展名自动选择解析器）
- `--export, -e <file>`：导出预处理网格（`.json` / `.jsonc`）。导出的是参考构形：准备阶段的参考几何修正（如 Tie ADJUST）会体现在其中，求解状态与位移不在其中。
- `--output, -o <file>`：输出结果文件（`.vtk`）
- `--output-csv <prefix>`：输出 CSV 结果前缀
- `--script, -s <file>`：脚本模式（每行一条命令，`#` 为注释）
- `--log-level, -l` / `--log-directory, -d`：日志设置

### 交互 / 脚本模式

```text
> import model.jsonc        # 导入模型（清空后解析，支持 .json/.jsonc/.inp）
> json_apply patch.jsonc    # 将 JSON 片段合并进当前模型（不清空、可引用已有实体）
> build_topology            # 构建拓扑
> list_bodies               # 列出 Part
> save output.jsonc         # 保存
> quit
```

`json_apply` 与完整导入使用相同的顶层键和实体结构，适合分步建模（如先导入网格，再施加边界与载荷）。

### 注释支持

使用 `.jsonc` 扩展名可以添加注释：

```jsonc
{
    // 这是单行注释
    "material": [
        {"mid":1, "typeid":1, "rho":1000.0, "E":2e9, "nu":0.3}  // 线弹性材料
    ],
    /*
     * 这是多行注释
     */
    "mesh": {
        "nodes": [ /* ... */ ]
    }
}
```
