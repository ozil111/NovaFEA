# system/element — 单元内核与大变形公共算子

本目录按单元族分目录存放内核（`c3d8/`、`c3d8r/`、`c3d8i/`、`c3d6/`、`hex20/`、`tet4/`、`tet10/`），
公共部分放在目录根部：`FormulationRegistry.*`（公式身份与能力声明）、
`GeometryStressSource.h`（几何切线应力来源的公共语义）、
`large_deformation/`（大变形公共算子）。

新增的 `.cpp` 由 `CMakeLists.txt` 对 `system/element` 的 `GLOB_RECURSE` 自动收集，不需要改构建脚本。

---

## 1. 大变形公共算子在哪

`large_deformation/` 下三个模块，全部在命名空间 `element::large_deformation`（内核里通常写
`namespace ld = element::large_deformation;`），只做纯数值计算，不依赖 EnTT、单元编号和单元类型：

| 头文件 | 内容 |
| --- | --- |
| `large_deformation/HughesWinget.h` | 增量运动学与 Cauchy 应力更新（Hughes-Winget 中点格式）、Voigt 互转、Cayley 旋转；定义 `Mat3/Vec3/Vec6/Mat6` |
| `large_deformation/SpatialOperator.h` | 终点构形的节点内力、B̄ 算子、材料切线块、任意列数 B 的材料刚度累加 |
| `large_deformation/SpatialTangent.h` | 终点构形的解析几何切线（初始应力刚度）、体积对数二阶导数块、几何切线应力来源选择 |

几何切线用哪个应力是跨单元的公共语义，枚举在 `GeometryStressSource.h`
（`element::GeometryStressSource`），选择规则由 `SpatialTangent.h` 的
`select_geometry_stress` 统一给出。

### 统一约定

- Voigt 顺序 `[11,22,33,12,23,13]`；应变用工程剪，应力剪分量为张量分量。
- Cayley 旋转 `dR = (I − W/2)⁻¹ (I + W/2)`，`W = skew(H)`。
- Cauchy 应力增量更新 `σ = dR σ_n dRᵀ + C : de`。

### 核心思想：单元之间的差别只有"两个梯度"

各种大变形单元的空间离散差异，都可以归结为每个积分点、每个节点 A 的两个空间梯度：

- `g_A`：偏应变部分使用的空间梯度；
- `v_A`：体积应变部分使用的空间梯度。

记 `p = tr(σ)/3`、`s = σ − p·I`，则节点内力统一为 `f_A = w·(s·g_A + p·v_A)`，
应变算子统一为 `B̄_A = B(g_A) + (1/3)·m·(v_A − g_A)ᵀ`，材料切线块统一为
`K_AB^mat = w·B̄_Aᵀ·D·B̄_B`。`g_A = v_A` 时退化为 `f_A = w·σ·g_A` 与标准 `BᵀDB`（普通全积分单元）。

几何切线同样统一：`K_AB^geo = w·[G(g_A, g_B, s) + p·L_AB]`，
`L_AB = ∂²lnV/∂x_A∂x_B` 由单元提供（全积分单元直接用 `local_volume_log_hessian`）。

**单元负责准备梯度、权重、历史量和几何护栏；公式本身交给公共算子。**

---

## 2. 怎么用

### 2.1 运动学与应力更新（`HughesWinget.h`）

```cpp
#include "element/large_deformation/HughesWinget.h"

namespace ld = element::large_deformation;

// 常规情形：de = sym(H)，一次调用完成旋转 + 应力更新
const ld::HughesWingetUpdate up = ld::update_stress(h_mid, sigma_n, D);

// 需要单元特有的应变修正（如 B-bar 体积平均）时，分两步走
Vec6 de = ld::symmetric_strain_increment(h_mid);   // 对称张量 -> Voigt 工程剪
de(0) += vol_corr; de(1) += vol_corr; de(2) += vol_corr;
const ld::HughesWingetUpdate up =
    ld::update_stress(ld::cayley_rotation(h_mid), de, sigma_n, D);

up.trial_stress;    // 完整试算应力 dR σ_n dRᵀ + C:de —— 内力与材料切线用
up.rotated_stress;  // 旋转后的收敛应力 dR σ_n dRᵀ     —— 几何切线可能用
```

`sigma_n` 是增量起点的已提交 Cauchy 应力（首增量取零），`D` 是 Voigt 材料矩阵（工程剪）。
`stress_to_voigt` / `stress_from_voigt` 用于内核内部按 Voigt 存放历史量的情况。

### 2.2 内力与材料切线（`SpatialOperator.h`）

```cpp
#include "element/large_deformation/SpatialOperator.h"

// 内力：逐积分点、逐节点累加
for (int A = 0; A < nnode; ++A) {
    const Eigen::Vector3d f = ld::internal_force(sigma, g[A], v[A], w);
    f_int.segment<3>(3 * A) += f;
}

// 材料切线：两种等价写法
// (a) 逐节点块，适合按节点对循环
ke.block<3, 3>(3 * A, 3 * B) += ld::material_tangent_block(g[A], v[A], g[B], v[B], D, w);
// (b) 先拼整张 B（6×N，可含增强自由度/标量模态），再一次累加
ld::accumulate_material_tangent(b, D, w, k);   // k += w·Bᵀ·D·B
```

`bbar_columns(g, v)` 返回单个节点列的 B̄（6×3），用于自己拼 B 的场景。

**一致性要求**：内力与材料切线必须用同一组 `g/v`、同一个权重 `w`、同一个完整试算应力。

### 2.3 几何切线（`SpatialTangent.h`）

```cpp
#include "element/large_deformation/SpatialTangent.h"

// 应力来源由分析流程决定，内核只按统一规则选取
const Mat3& sigma = ld::select_geometry_stress(geometry_stress,
                                               up.trial_stress, up.rotated_stress);
const double p = sigma.trace() / 3.0;
const Mat3 s = sigma - p * Mat3::Identity();

// 偏应力部分 + 压力部分
ke.block<3, 3>(3 * A, 3 * B) +=
    ld::geometric_tangent_block(g[A], g[B], s, w)
    + ld::pressure_tangent_block(w * p, L_AB);
```

`L_AB` 的两种来源：

- 全积分单元（局部体积）：`L_AB = ld::local_volume_log_hessian(g[A], g[B])`，此时整块退化为 `w·G(g_A, g_B, σ)`；
- 体积平均/B-bar 单元：`L_AB = H_v/V − v·vᵀ`，`H_v = ∂²V/∂x∂x` 由单元提供（单元体积的二阶导数）。

压力项可以用逐点 `w·p`，也可以先累加 `Σ w·p` 再乘整块的 `L_AB`（C3D8 的做法），
取决于 `L_AB` 是逐点量还是单元量。

### 2.4 一个大变形内核的标准流程

1. 几何护栏：初始/中点/终点构形逐积分点算 `detJ` 与物理梯度，`detJ` 非有限、非正或相对奇异
   → 返回 `geom_ok = false`，交给调用方 cutback，不要产出无意义的残差或切线。
2. 取已提交历史：逐积分点 `σ_n`（首增量取零），每次试算都从已提交状态出发。
3. 中点增量梯度 `H = grad_mid(u_trial − u_n)` → `ld::update_stress` 得到试算应力与旋转后收敛应力。
4. 终点构形梯度 `g_A`、`v_A` 与权重 `w` → `ld::internal_force` 累加内力。
5. 需要切线时：同一组 `g/v/w` 走 `material_tangent_block` / `accumulate_material_tangent`，
   几何项按 `select_geometry_stress` 选出的应力走 `geometric_tangent_block` + `pressure_tangent_block`。
6. 输出 trial 状态（逐积分点应力、对数应变、体积），由调用方决定是否提交。

---

## 3. 新开发大变形内核的要求

1. **优先使用公共算子。** 增量运动学与应力更新、节点内力、材料切线、几何切线、几何切线应力来源选择，
   都应通过 `element::large_deformation` 完成，不要在内核里重写公式。
2. **公共算子不覆盖时，先扩展公共算子再使用。** 在 `large_deformation/` 增加接口（保持纯数值、
   不引入单元类型/EnTT 依赖）并补测试；确实无法抽象的，在内核注释和交付说明里写清偏离点与理由。
3. **保持一致性。** 内力与材料切线用同一组梯度、同一权重、完整试算应力；
   几何切线用 `select_geometry_stress` 选出的应力，压力项与偏应力项用同一个应力。
4. **声明能力。** 实现了几何切线应力来源选择的内核，要在
   `formulation::supports_geometry_stress_source`（`FormulationRegistry.cpp`）中返回 `true`；
   没有解析几何切线的内核返回 `false`，分析流程不得向其传递该请求。
5. **单元只准备数据。** 梯度、权重、历史量、几何护栏、`L_AB` 由内核提供；
   状态读写、试算/接受、cutback 传播遵循 `AGENTS.md` 的 P2/P5 与 `docs/state.md`。
6. **验证。** 单元级测试放 `tests/element/`（如 `tet10_lg_test.cpp`、`c3d8_lg09_predictor_test.cpp`）；
   涉及切线时优先直接检验线性化与残差的关系（P7）。构建与回归按 `docs/testing.md`，
   统一用 `python run_build_and_test.py --build --utest --itest --mode release`。
   `tests/` 下目前没有直接针对公共算子的单元测试，扩展公共算子时需自带测试。

### 不作为先例的遗留实现

`tet4/Tet4LargeDeformation.cpp`（FD 切线、未接入公共算子）与 `c3d8r` 超弹核（解析均值场切线、
无应力来源选择）是历史实现，不构成"可以自己写一套"的先例。新内核按上面第 1～6 条执行；
确需沿用不同切线规则的，说明原因并保证与 `supports_geometry_stress_source` 的声明一致。
