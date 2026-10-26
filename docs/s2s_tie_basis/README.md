# S2S Tie 开发依据与 Abaqus 2019x 调查

维护入口（2026-10-23）：Abaqus Tie 逆向研究已整理至独立仓库 [abaqus-research](../../../abaqus-research/README.md)，当前函数认识见 [Tie 模型](../../../abaqus-research/model/preprocess/constraints/tie/README.md)，继续工作见 [权重调查](../../../abaqus-research/investigations/surface-tie-weights/README.md)。本文件以下保留历史研究记录，NovaFea 实现范围与文献依据仍留本项目；新的 Abaqus 逆向结论在独立仓库修订。

初始化固定引用：`abaqus-research@8ec3ad0f9ed5d19885c783e0e2a9c8c4695b1430`，路径 `model/preprocess/constraints/tie/README.md`；上述相对链接打开的是当前工作区版本，审查历史依据时以固定提交为准。

## 2026-10-23：论文算法复现实施状态（NovaFea 第一阶段）

复现范围与验收四项（独立参考权重、消元一致性、拉伸/剪切 patch test、匹配网格退化）已按计划实施，代码与验证记录如下：

- **算法核** `system/contact/TieMortar.h/.cpp`（纯函数，无 entt 依赖）：面片级 dual 基（式 18-20，quad 2×2 Gauss / tri 闭式）；权重装配复用 `mortar::integrate_segment_pair`（§2.2 裁剪积分，n1/n2 经 dual 系数线性组合，式 21-22 归一化，可变长稀疏行）；自由度消元（式 22-25，`u = Tq + u0`、`K' = TᵀKT`，SPC 优先、链式 tie 拒绝，LDLT+LU 回退）。
- **单测** `tests/contact/tie_mortar_test.cpp` 与 `tests/contact/tie_preprocessor_test.cpp`（23 项 tie 测试全绿）：双正交性与单位分解；匹配网格退化单位行（验收4单元级）；2:1 加密与切向错位权重 vs 独立参考实现（不走裁剪路径的张量积 Gauss，验收1）；手造 SPD 系统消元 vs 独立鞍点拉格朗日乘子求解（验收2第一层）；C3D8R 双块不匹配界面拉伸/剪切 patch test——拉伸精确到 1e-9、约束残差 1e-12、鞍点交叉核对、上块平衡（验收2第二层+验收3）；tie vs 合并节点共形模型全等（验收4模型级）。
- **求解器接入**：`ContactTie` 新增 `mortar_elimination`（jsonc `method: "mortar"`，默认 `penalty` 行为不变）；`ContactPreprocessor::build_tie_mortar` 物化 `TieMortarData`；`linearstatic_runner` 按方法分派（罚路径不动）；非线性路径显式告警并忽略。Abaqus INP 侧补齐 `*TIE` 模型级解析（TYPE=SURFACE TO SURFACE→mortar，缺省亦按 S2S；POSITION TOLERANCE 透传；曲面引用保留精确单元/面号选择（目前限单一 eleset））与 JsonExporter 的 contact 导出（此前 INP→jsonc 管线会静默丢弃 `*TIE`）。
- **验证结果**（`validate_solver.py --mode release`）：`seg2seg_tie_t01` **通过**（位移最大绝对误差 4.36e-13，单元场最大绝对误差 3.31e-7）；`seg2seg_tie_t02` **未通过**（位移差 3–5%，max_abs 5.2e-3）：T02 界面为平行面 + 法向初始间隙 0.1，Abaqus `ADJUST=YES` 将从节点重定位到主面（单元 2 的 x 宽度 1.0→1.1），本实现保持原始几何施加齐次约束——即论文 §3.4 的节点重定位（Eq. 26）尚未实现，属于既定范围外事项，非权重/消元错误。另修复权重内核 AABB 粗筛对平行间隙面片对的误拒（粗筛容差取绑定容差）。
- **审查修复与回归**：混用 penalty/mortar 时先装配全部 penalty 刚度，再做 mortar 消元；dual 基在归一化坐标上按活动质量矩阵的相对秩判定退化，三角形只求解 3×3 块；自动界面推断同时过滤从/主侧，排除薄主块背面；新增 `slave_faces` / `master_faces` 精确面片选择贯穿 INP→JSON→预处理，保留 Abaqus 面号映射，并允许同一 eleset 的不同面。新增测试覆盖单位缩放、三角形、小界面、薄块、显式/自动混合选择、六个 hex 面号、非法 JSON 面片、同 eleset 往返和混合方法实际求解。Release **63 项单测、54 项集成回归全部通过**；再次运行 T01/T02 Abaqus 对照，T01 通过，T02 的 max_abs 仍为 0.005204795，未调整容差或更新基线。验证记录保存在本地 `test_case/reports/validation/release/validation.md`。
- **下一步候选**（未实施）：§3.4 从节点重定位（ADJUST 语义，预处理需前移到刚度装配之前）；曲面界面与 Hermite 平滑；cross-point 处理；T02 转绿验证。

---

## 2026-10-26：§3.4 节点重定位 α=1 分支实施状态（NovaFea 第二阶段）

复现范围：§3.4 的式 (26) 完整重定位分支（α=1），即 `X'_A = Σ_B W_AB X_B`；式 (27)–(29) 的 α<1 缩回与 shift 修正**未实施**（边界与 `abaqus_uel_vuel` 侧记录见 Obsidian 面面绑定开发 2026-10-26 条目）。

- **数据与解析**：`Component::ContactTie` 新增 `adjust`（Abaqus `*TIE ADJUST`，缺省 YES，对齐 Abaqus；仅 mortar 路径消费，penalty N2S 保持既有 initial_offset 行为）；INP 解析、`JsonExporter`（`"adjust"` 字段）、`JsonParser` 三处透传，T02 的 INP→jsonc 管线自动携带该开关。
- **算法核** `tiemortar::relocate_slave_nodes`（`TieMortar.h/.cpp`，纯函数）：在共享整数 id 空间内按既有权重行执行式 (26)，主节点/非界面节点不动，untied 不动；空主行、重复从行、越界 id 返回 false 且不改坐标。权重始终由**原始几何**生成并保持固定，重定位后同一组 W 满足 `X'_s − W X_m = 0`。
- **预处理**：`build_tie_mortar` 物化权重后按 `tie.adjust` 把从节点坐标写回 `Component::Position`（参考构形变更，有副作用，头文件文档已声明）；诊断字段 `adjust_applied` / `max_adjust_move`；论文 80% 边长规则仅作 warning（扫描从侧父实体单元全部边，α 恒为 1 不缩回）。
- **求解器顺序**：`linearstatic_runner` 把 `has_mortar_tie` 检测与 `build_tie_mortar` 前移为第 2.5 步（DOF map 之后、面压/刚度装配之前），第 5 步消元直接读已物化的 `TieMortarCollection`；penalty 路径与消元逻辑未动。材料 D 矩阵、DOF map、TopologyData 均不依赖几何，无额外缓存同步。
- **验收**（对应计划四项）：①公式验收——`TieRelocation.FlatNormalGap*`：带 0.1 法向间隙的 2:1 不匹配网格，X' 落在主平面（x/y 精确再现）、同 W 残差 0、主/非界面节点不变、权重 vs 独立参考 1e-9；②参考几何验收——`AdjustMatchesManuallyRelocatedGeometry`：自动调整模型 vs 人工预改坐标+ADJUST=NO 模型，位移全等（1e-10），零载荷模型位移 <1e-12（无调整引起的应力）；③开关与回归——ADJUST=NO/零间隙不移动节点、INP 缺省 YES、JSON 往返保留开关；新增 10 项单测（73 单测全绿）+ 55 项集成回归全绿，T01 精度不变（4.36e-13 / 3.31e-7）。
- **T02 转绿**：`seg2seg_tie_t02` 位移 max_abs **5.2e-3 → 2.58e-9**、单元场 max_abs 1.81e-9，0 mismatched cells（rtol 0.02，容差与基线未改动）。定位到主面后单元 2 的 x 宽度 1.0→1.1，与 Abaqus ADJUST=YES 行为一致。
- **下一步候选**（未实施）：α<1 缩回与 shift 修正（式 27–29）；曲面界面与 Hermite 平滑；cross-point 处理；链式绑定；Abaqus 完整容差/降级规则（见 abaqus-research 侧调查）。

本轮审查修复：T02 回归所需的原始坐标 JSONC 纳入版本控制；ADJUST 写回前检查所有关联实体单元（含不拥有绑定面的邻接单元）的候选 Jacobian，hex 检查中心、2×2×2 Gauss 点及角点，tet 检查常 Jacobian。非正或非有限 Jacobian 拒绝调整，命令行返回失败并停止结果导出；80% 边长变化仍仅作诊断，不能替代有效性检查。新增测试覆盖整体翻转、塌缩、中心仍有效的局部翻转及邻接四面体翻转，并检查拒绝时该 Tie 不修改坐标。

修复验证：Release 重新构建，76 项单测、56 项集成回归全部通过（含 T01/T02）；原翻转复现模型命令行退出码为 1，未生成 VTK/CSV。未修改基线或容差。

---



结论：**适合作为 NovaFea 三维实体 S2S mesh tying 的主要算法参考，足以从理论候选进入具体算法设计；不能单独作为 Abaqus S2S Tie 的精确兼容规格。** 论文实现对象是 NIKE3D；公开理论与 Abaqus 实际权重仍需分别验证。

全文现已由用户提供：[Markdown](../reference_abaqus/s2s_tie_puso/s2s_tie_puso.md)、[原 PDF](../reference_abaqus/s2s_tie_puso.pdf)。本次已阅读正文相关章节，并渲染核对 PDF 印刷页 318、323–326 的关键公式。下方 2026-10-22 的“未取得全文、仅核实摘要”保留为历史状态，已被本段评估取代。

### 可以直接支撑的开发内容

| 论文位置 | 可用于 NovaFea 的内容 | 适用说明 |
| --- | --- | --- |
| §2.1，式 (3)–(5) | 界面位移连续的弱约束及两侧积分系数 | 约束完整位移向量，区别于仅处理法向不穿透的接触 |
| §2.2，式 (6)–(8) | 局部投影平面、重叠多边形裁剪、三角分片及积分 | Tie 系数在初始化计算；可研究复用现有 mortar 几何核，但需核对参考几何、乘子插值和积分度量 |
| §3.2，式 (17)–(20) | 用局部质量矩阵 m 与对角矩阵 d 构造 dual 基函数：a = d m^{-1} | 不能把双线性位移形函数直接当成 dual 乘子形函数；退化面片、积分一致性和边界条件需处理 |
| §3.3，式 (21)–(25) | 主节点支撑集、归一化权重、从自由度代换、载荷/内力及刚度的变换装配 | 可在当前线性静力路径中实现；不需要先开启几何非线性或引入接触激活集 |
| §5.1–§5.2 | 平面不匹配 patch test 与曲面网格收敛的参考思路 | 是算法正确性验证；论文误差数字不是 Abaqus 对标容差 |

特别是式 (22) 已明确给出此前待核实的权重定义：

\[
W_{AB}=\frac{\int_\Gamma\hat N_A N_B^2\,d\Gamma}{\int_\Gamma N_A^1\,d\Gamma},\qquad
u_A=\sum_{B\in M(A)}W_{AB}u_B.
\]

在论文的几何覆盖与双正交条件成立、相关额外约束妥善处理时，这就是固定稀疏约束。式 (24)–(25) 对应力向量与刚度的代换装配，可概括为 T^T f 与 T^T K T；外载、非零边界条件及结果恢复也应按一致的变换处理。每行可能涉及多个主面片，不能固定为 4 个主节点。

### 不能省略的边界与兼容性问题

1. **Bilinear mortar 与 dual mortar 是论文中的不同选择。** §3.1 的普通乘子插值一般产生非对角从侧矩阵，不能直接套用 §3.3 的逐节点权重代换。实现时应明确选择 dual 路线，并检查离散积分后的双正交性；部分覆盖、边界截断不能无条件沿用完整界面的公式。
2. **几何初始化不是无关附录。** §2.4–§2.5 和 §3.4 指出，仅约束位移并不自动保证初始不一致曲面的角动量守恒及大转动不变性。论文采用节点调整和必要的 shift 修正；不能直接认定这就是 Abaqus 的 ADJUST/offset 规则。第一阶段可明确限定平面、初始几何一致且充分覆盖的实体界面；已有 ADJUST=NO 输入不能被擅自改成论文的节点移动。
3. **Cross-point 处理有条件。** §3.1 说明，界面边界还有额外约束时要避免过约束；不是所有开放边界都一律改成常数乘子。重复绑定、边界条件与约束链必须单独判断。
4. **§4 的 Hermite 平滑是进一步的抗弯改进。** 无需作为首个平面 Tie 版本的前置条件，也不能声称 Abaqus 使用该平滑。后续曲面和粗细网格弯曲测试若暴露过硬，再评估。
5. **单点积分的说法有特定范围。** §2.2 的平面 patch test 说明不能推广为“所有积分都只用一个点”；尤其不能用单点形成待求逆的四节点局部质量矩阵。扭曲映射、积分面积权重和 dual 基函数构造必须保持一致。
6. **Markdown 是阅读索引，原 PDF 是公式核对依据。** 文中存在记号不一致：例如式 (2) 的 i/k/m、式 (26) 的增量 prime；这些在所核 PDF 中也存在，不能全部归咎于转换。式 (24)–(25) 的权重记号也应结合式 (22) 理解，不能无审查逐字转成代码。

### Abaqus 证据边界及下一步

本次参考 `abaqus-research@5c1916e2ca782e77e9a1348652874edd63687db1` 的 `model/preprocess/constraints/tie/README.md`、`pre_tieweights.c` 及 `investigations/surface-tie-weights/README.md`。该提交仍未恢复两个权重实体，未证明 Abaqus 使用 dual 基函数、论文的积分域或归一化规则。本次只评估文献，不重新运行 REA，不在 NovaFea 维护新的 Abaqus 函数解释。

建议先把论文 §2.1–§2.2、§3.2–§3.3 转为明确的算法设计及局部数值检查，再在 `abaqus-research` 验证实际权重实体或用不匹配网格辨识。检查刚体平移、适用几何下的线性位移再现、双正交性及界面力平衡；当前 T01/T02 的流程通过不能单独证明系数与 Abaqus 相同。求解器框架合并、曲面初始化和 Hermite 平滑分阶段处理。

---

日期：2026-10-22。目标：为小变形、线弹性三维实体的 surface-to-surface tie 提供可追溯的开发依据；本轮不修改求解器。

## 当前结论

1. S2S Tie 可形成固定线性约束，当前任务无需以合并线性/非线性静力求解框架为前提。
2. 公开算法首选候选是 Puso 的 **A 3D mortar method for solid mechanics**，不是仓库现有的 Puso–Laursen 大滑移接触论文。
3. Abaqus 用户手册是兼容行为的依据；公开 mortar 文献是可实现算法的依据。两者不能未经验证就等同。
4. 应分别确定“绑定系数如何生成”和“约束如何施加”。目前 NovaFea 用罚函数，Abaqus/Standard 文档说明采用自由度消元。只替换系数生成，仍会保留罚约束误差。
5. REA 已完成第一轮定点分析：定位预处理权重分派入口及两个内部目标；尚未恢复权重公式。一个名称含 `nodeint` 的候选实际主要执行整数集合整理，不能按名称认定为积分核。下一轮应从实际权重实体继续追踪。

## 1. 文献与阅读顺序

### A. Abaqus 行为规范（已读在线正文）

- [Mesh Tie Constraints](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECSTRefMap/simacst-c-tiedconstraint.htm)。本地已有 `../reference_abaqus/Mesh_Tie_Constraints.pdf`，本轮核对的是在线 2025 文档，不能当作本机 2019x 的逐项验证。
- [Surface-based tie constraint 验证算例](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEVERRefMap/simaver-c-tie.htm)。包含 `xtie_solid.inp`、混合阶次实体、壳偏置等参考算例，可用于后续扩展验证范围。

已确认的关键要求：S2S 在有限区域平均施加约束；每条 Tie 约束只有一个 secondary 节点，可以涉及多个 main 节点；Standard 通过消除受约束 secondary 自由度施加绑定。手册还规定位置容差、初始调整和降级 N2S 的条件。所读章节未给出完整 S2S 系数构造公式。

### B. 最直接的算法候选（已核实出版社摘要，尚未逐式核验全文）

Michael A. Puso, **A 3D mortar method for solid mechanics**, International Journal for Numerical Methods in Engineering, 59(3), 315–336 (2004).

- DOI：[10.1002/nme.865](https://onlinelibrary.wiley.com/doi/abs/10.1002/nme.865)。在线发表时间为 2003-12-03，卷期按 2004 引用。
- 研究对象是任意不匹配三维网格的绑定。
- 摘要明确说明：表面投影积分可在初始化完成，保存系数供后续使用；使用 dual-space 插值进行自由度约减，允许不保留拉格朗日乘子的直接线性求解。
- 因此非常适合支撑“预处理生成固定约束，再接入线性求解器”的方向。但摘要不足以确定具体 dual 基函数、边界节点处理和积分规则，正式实现前仍需全文核验。

### C. 数学基础与补充

- **已取得可核验全文**：Barbara I. Wohlmuth, **A comparison of dual Lagrange multiplier spaces for Mortar finite element discretizations**, ESAIM: M2AN 36(6), 995–1012 (2002), [DOI:10.1051/m2an:2003002](https://doi.org/10.1051/m2an:2003002)。[本地 PDF](references/wohlmuth_2002_comparison_dual_spaces.pdf)，[来源及阅读记录](references/README.md)。印刷页 997 的式 (1.3)–(1.5) 给出弱连续条件、鞍点形式及界面矩阵，正文说明双正交性质产生对角从侧矩阵并允许局部消元。式 (1.5) 还含边界/wirebasket 分组，不能省略相应边界处理。第 2.2 节从印刷页 1000 开始讨论三维空间。注意该文以标量椭圆问题为模型，不等于已经给出了实体弹性全部工程细节。
- Barbara I. Wohlmuth, **A Mortar Finite Element Method Using Dual Spaces for the Lagrange Multiplier**, SIAM Journal on Numerical Analysis 38(3), 989–1012 (2000). [DOI:10.1137/S0036142999350929](https://epubs.siam.org/doi/10.1137/S0036142999350929)。用于双正交乘子空间及局部消元的理论基础；本轮未完成全文核验。
- **Mesh tying on curved interfaces in 3D**, Engineering Computations 20, 305–319 (2003). [DOI:10.1108/02644400310467225](https://doi.org/10.1108/02644400310467225)。出版社摘要涉及位移跳跃投影、三维表面积分和边界条件稳定性；尚未逐式核验全文。
- T. A. Laursen and M. W. Heinstein, **Consistent mesh tying methods for topologically distinct discretized surfaces in non-linear solid mechanics**, IJNME 57, 1197–1242 (2003). [DOI:10.1002/nme.721](https://doi.org/10.1002/nme.721)。作为曲面及初始不一致几何的后续参考，本轮不据此声称已解决相关问题。

现有 `../contact_s2s_puso/contact_s2s_puso.md` 对应 **A mortar segment-to-segment contact method for large deformation solid mechanics**, CMAME 193, 601–629 (2004), [DOI:10.1016/j.cma.2003.10.010](https://doi.org/10.1016/j.cma.2003.10.010)。可研究其几何求交与积分模块的复用，但不能直接将接触激活集、仅法向约束变为完整 Tie 算法。

## 2. 可检验的候选数学结构

以下是分析者给出的标准 mortar 候选推导，不是从 Abaqus 二进制恢复的公式，也不是对尚未取得论文全文的逐式转写。

在选定的参考界面及主从映射上，位移连续性的弱约束为：

\[
\int_{\Gamma_s}\Phi_i\left(\sum_jN_j^s u_j^s-\sum_kN_k^m u_k^m\right)\,d\Gamma=0.
\]

令

\[
D_{ij}=\int_{\Gamma_s}\Phi_iN_j^s\,d\Gamma,\qquad
M_{ik}=\int_{\Gamma_s}\Phi_iN_k^m\,d\Gamma,
\]

以下简式假设边界/wirebasket 与其他独立从侧自由度已妥善处理；一般形式可能还含额外独立变量项，不能机械省略。

则 \(D u_s-Mu_m=0\)。若选取满足双正交性质的乘子空间使 D 对角且相应对角元非零，可得：

\[
u_i^s=\sum_k W_{ik}u_k^m,\qquad W_{ik}=M_{ik}/D_{ii}.
\]

这种结构与手册中“每条约束一个 secondary 节点、多个 main 节点”相容。但 **相容不等于已证明 Abaqus 使用 dual mortar**；节点区域平均等其他方法也可能形成相同稀疏结构。

固定几何与系数后，可写 \(u=Tq+u_0\)，由虚功得到：

\[
T^TKTq=T^T(f-Ku_0).
\]

这解释了为何可以接入线性求解器。实际还要处理非零边界条件、约束链、重复/冲突约束及反力恢复。不能只将从节点从 DOF map 删除而不变换刚度与载荷。

## 3. REA 调查范围和证据

历史入口：`abaqus_uel_vuel/research/rea_c3d8r_2019x/TARGET.md`；本轮只参考其目标识别、导出表、定点反编译、原始证据归档与数值核验方法，不改动该项目。

### 已观察：本机文件身份与 PE 导出表

安装目录：`D:/Program Files/Dassault Systemes/SimulationServices/V6R2019x/win_b64/code/bin`。

| 文件 | SHA-256 | 证据类型 |
| --- | --- | --- |
| ABQSMAStaCore.dll | `664f2bac87538af3f2b721bbb2e1d68c18d7ec6169fac55d9c70138cb192eb41` | 本轮 PowerShell 文件哈希及 REA open_binary；与历史目标相同 |
| ABQSMAPreCore.dll | `f45ec958a5354d65a5af1aed37caec1f4dd34ed1f57eac8bcff8a30f25228f34` | 本轮只读 PE 解析器及 REA open_binary |

原始预处理导出表：[precore_exports.json](rea_2019x/precore_exports.json)。复用历史 `pe_exports.py`，通过 NovaFea `.venv` 执行；未加载 DLL、未运行目标代码。这份表是普通 PE 静态观察，不冒称 REA 反编译证据。

下表为 **preferred VA**，运行时必须按模块基址换算 ASLR；地址仅适用于上述预处理 DLL 哈希。

| 候选函数 | Preferred VA | 待核实的问题 |
| --- | --- | --- |
| pre_tieweights | `0x181752050` | 系数计算、归一化及 S2S/N2S 分支 |
| pre_tiesurfnodeint | `0x18174d9a0` | 已见代码为整数键集合整理，不能解释为积分核 |
| pre_formtierecord | `0x1811e7bd0` | 是否将系数及节点列表写入约束记录 |
| pre_findtieprojections | `0x1811be090` | 投影与候选配对 |
| pre_tieslvnormarea3d | `0x18174c040` | 从节点法向/面积及其与权重的关系 |
| pre_rerankelimtie | `0x1815fae20` | 约束排序/消元关联 |

仅靠函数名和相邻地址，不能认定这些函数共同实现了某条执行链，也不能认定 T01 调用了任何具体分支。

定点 REA 脚本：[probe_precore.mjs](rea_2019x/probe_precore.mjs)，运行日志：[precore_run.log](rea_2019x/precore_run.log)。使用已安装 REA 6.5.0、Ghidra 12.1.4、JDK 21；进程内关闭 `Non-Returning Functions - Discovered` 与 `Decompiler Switch Analysis`，该配置沿用历史 lean 经验，会影响控制流恢复能力。未修改全局配置。分析结果和限制应以实际产生的 Evidence 为准。

过程限制：先对 StaCore 发起的名称查询因首次全库分析超过 MCP 客户端 300 秒等待上限而超时，不能据此报告任何函数搜索结果；转向更直接的 PreCore 定点查询采用独立客户端和上述 lean 配置。原始启动曾被沙箱以 `spawn EPERM` 拒绝，随后经执行器批准启动分析进程，未绕过或修改沙箱配置。

### 已完成的第一轮 REA 静态观察

原始 [Evidence bundle](rea_2019x/precore/evidence.json) 已导出；分析会话已正常关闭。首次自动分析及权重入口反编译耗时约 490 秒，之后两个定点查询均正常完成。Ghidra 数据库为临时数据库，关闭后删除；没有可直接复用的持久数据库，不应宣称下次可直接打开本轮数据库。

分析配置摘要 SHA-256：`9b52f3629a648d66455656918ba938ed24a0b8614d8f5dd0419547307f106f3f`。

| 观察 | Evidence ID | 原始记录 |
| --- | --- | --- |
| `pre_tieweights` 根据同一全局标志掩码选择 `0x181752090` 或 `0x1817524d0`，另有初始化调用 `0x181858760` | `ev_ee15ed645385c30ed8a37b4e742f36f0f9101a6d2aacaad35fbf48d4ab6d2624` | [入口伪代码](rea_2019x/precore/pre_tieweights.json) |
| 已解析的上述三个静态调用目标 | `ev_95af1c29564aa867b6540fe7ea88f014f172211a93f8d4e7d3f3bfe8796308c2` | [callee 记录](rea_2019x/precore/pre_tieweights_callees.json) |
| `pre_tiesurfnodeint` 创建整数哈希结构，按数组条件查找/插入整数键并更新数量；已见伪代码没有浮点积分 | `ev_e904a0e2ace6d870e784253dffab0c25942d0e8c8f1c104ff15a1e8f570a326e` | [伪代码](rea_2019x/precore/pre_tiesurfnodeint.json) |
| `pre_formtierecord` 计算内存片段偏移，调用 `pre_counttierecords` 后释放临时内存句柄；未直接显示权重生成式 | `ev_25b4ab792099caad6a26e61e1bc403bccb795ba74c2c57a477b050a80804914f` | [伪代码](rea_2019x/precore/pre_formtierecord.json) |

解释边界：入口形态与此前 C3D8R 的 CPU 分派桩相似，因此“这是 CPU 多版本分派”是当前推断，尚未核实全局标志定义。这不是已证明的 S2S/N2S 分支。Ghidra 报告入口的两个终止调用在其流模型下无 fallthrough，原因未知；没有原始参数类型或 PDB 载入确认。上述伪代码均不是原始源码，也未观察到 T01 运行时执行。

下一轮最小查询范围：先反编译 `0x181752090` 与 `0x1817524d0`，判断实体边界、权重算法和两分支的一致性；再依据其中真实调用定位平均区域/积分，而不继续按函数名猜测。保存相同哈希与配置的新 Evidence，旧证据不覆盖。

### 待闭合的证据链

1. 从输入解析识别 S2S/N2S 标志，确认权重函数消费的实际分支。
2. 从几何与积分恢复权重的公式、支撑域、归一化与边界处理。
3. 跟踪权重进入 Tie 记录、MPC 和消元路径；区分约束系数与罚参数。
4. 用真实 2019x 小算例截取或恢复系数验证；静态伪代码不能替代运行证据。

## 4. 最有效的数值辨别实验（尚未执行）

不要仅以当前两个单元 T01 通过作为辨别依据：若界面网格恰好匹配，N2S 与不同 S2S 候选可能给出相同结果。

- 平面不匹配网格：一粗多细、切向错位、从节点投影跨多个主面片；分别运行 N2S 与 S2S。
- 先请求模型定义打印（`*PREPRINT, MODEL=YES`），核对 `.dat` 中每个从节点关联的主节点列表，便于判断支撑域和降级情况。手册保证节点关联表，不保证输出完整系数；不能将节点表冒称权重数据。
- 系数辨识：对主面节点逐一施加单位基位移，读取无额外运动约束的从节点响应。需用能够直接观测约束映射的模型，避免未绑定节点的实体平衡或额外边界条件混入系数恢复。
- 检查刚体平移再现 \(\sum_k W_{ik}=1\)；共面、初始几何一致且完备覆盖的模型再检查线性位移再现与 patch test。初始间隙、边界截断及曲面需另行定义预期。
- 改变弹性模量和载荷尺度：排查罚约束误差及实体响应混入。不能凭单一位移/应力误差反推权重公式。
- 分开测试 `ADJUST=NO`、位置容差、初始间隙及手册描述的降级行为。

## 5. 对 NovaFea 实现范围的影响

源码定位基于 `fbfc0b43761ef60d96c3ba5edba754a9f1604d1c` 的干净工作区（本轮新增研究文件之前）。

- `system/contact/ContactPreprocessor.h` 的 TiePairData::Pair 只保存 4 个主节点及权重。S2S 可能跨主面片，不能预设每行最多 4 个主节点；应由辨识结果确定可变长稀疏行。
- `system/contact/ImplicitContact.cpp` 与 `system/linearstatic_runner.cpp` 目前采用固定权重罚刚度。后续需独立选择约束施加方法；若目标是对齐 Standard 的约束精度，优先研究消元。
- 先处理平面、零初始间隙、实体平移自由度及明确指定的面。壳厚、转动、复杂曲面和多层绑定属于后续范围。
- 当前任务仍是找依据和判断方向，尚未实现 S2S Tie，也未运行新的 Abaqus 对照、修改容差或更新基线。
