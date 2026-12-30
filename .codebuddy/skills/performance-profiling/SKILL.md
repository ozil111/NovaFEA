---
name: performance-profiling
description: 所有 NovaFea 性能优化均在 NovaFea-perf 工作树执行。支持指定模型提速，也支持只指定功能、算法或模块时自主选取、扩充或构造性能案例，使用 Release、rg、VTune 和 symtest 验证收益与精度。
---

# NovaFea 模型与功能性能优化

目标是在保持计算结果精度的前提下，降低验收模型的 Release 实际运行耗时。先确定任务模式并构建 Release 与 rg，冻结验收模型后依次进行 Release 基准测量、rg 热点分析、优化、重建和精度与耗时验证。没有性能证据时，不宣称优化成功。

所有 NovaFea 性能优化统一在 `F:\workspace\NovaFea-perf` 工作树进行，包括从主目录或其他 worktree 发起的任务。以下 PowerShell 命令均在该工作树根目录执行；示例中的模型路径和输出前缀按实际任务替换。Windows 默认使用 VTune CLI。先读该工作树 `README.md`、`docs/testing.md`、适用的本地指导和构建脚本，以当前工作树实际支持的接口为准。

## 1. 固定任务与构建

- **指定模型**：用户要求加速某个具体算例时，以原模型验收，即使同时点名了目标功能也保留原输入及运行设置。额外扩充的模型仅供诊断。
- **指定功能**：用户只指定功能、算法或模块，或明确允许用示例派生验收模型时，记录目标代码路径和用户约束，按下节自主准备案例。缺少现成模型或回归用例时继续构造，无需用户提供输入文件或决定网格倍率。
- 先用 `git -C F:\workspace\NovaFea-perf rev-parse --show-toplevel` 和 `git -C F:\workspace\NovaFea-perf worktree list` 核对性能工作树，再查看其 `git status --short`，记录 HEAD 和已有改动。代码修改、构建、基准运行、采样和回归全部在 `NovaFea-perf` 中完成，不在主目录或其他 worktree 做优化，不混用它们的可执行文件、PDB 或结果。性能工作树不存在或不匹配时报告阻碍，不能回退到主目录执行。
- 用户模型位于主目录、其他 worktree 或外部目录时，将模型及所需依赖完整复制到性能工作树的独立任务目录，记录来源和哈希，并核对相对引用；不覆盖或修改原始输入。若任务依赖尚未进入性能工作树的功能改动，先说明版本差异并确定如何纳入，不擅自切换工作树或合并功能分支。
- 优先使用当前工作树 `.venv`；若未配置，按项目环境指导使用 `NovaFea/.venv` 并记录实际解释器，不自动安装或升级依赖。下文 `$py`、`$symtest` 分别指已确认的解释器和同环境 CLI：

```powershell
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$symtest = (Resolve-Path '.\.venv\Scripts\symtest.exe').Path
& $py run_build_and_test.py --build --mode release
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
& $py run_build_and_test.py --build --mode rg
if ($LASTEXITCODE -ne 0) { throw 'rg build failed' }
```

当前 Windows 产物为 `bin/Release/NovaFEA_app.exe` 和 `bin/RelWithDebInfo/NovaFEA_app.exe`。rg 是项目提供的 Release with debug info 模式，不是 Debug。检查本轮构建日志、产物更新时间及 rg 的符号文件，不能用残留旧产物继续。构建入口若尚不支持 `rg`，先确认工作树版本，不自行退回 Debug 测性能。

建立独立任务目录，例如 `test_case/.work/performance/<case>/<时间戳>/`，分为 `baseline/`、`profile-before/`、`candidate-01/`、`profile-after-01/`。每次采样使用新的 VTune result-dir。输入如有相对引用，保持原工作目录或完整复制依赖；先核实模型是否会在输入旁生成额外文件，不只隔离 CSV。日志、缓存及其他默认输出如不能重定向，需按项目运行方式隔离，避免与其他任务争用。

### 仅指定功能时，选取并试跑性能案例

1. **确认目标路径。** 从源码查明触发条件和主要工作量。检索 `test_case/test_cases.json`、`test_case/validation_cases.json`、对应输入及 `test_case/tools/`。优先选取真实触发目标、物理合理、易扩充且其他开销较少的回归案例，其次选验证案例。核对实际输入和执行路径，不能只凭名称或标签选择。
2. **准备输入。** 合适的案例可直接复制使用。规模不足时优先复用已有生成脚本，必要时在任务目录 `model/` 编写参数化生成脚本。没有合适案例时，根据输入规范和功能实现从零生成可求解的小模型。保留原始用例和正式基准，派生案例默认不注册到回归套件。
3. **按目标扩大工作量。** 先跑小规模，再逐级试探。可尝试原工作量的 10、100、1000 倍，结合耗时、峰值内存和输出体积决定是否继续，避免换页或磁盘耗尽。保持物理含义，重建集合、载荷和约束，检查合力、约束覆盖和网格质量。

   | 目标 | 扩充方式与检查项 |
   |---|---|
   | 实体、壳单元 | 细化实体网格或壳面网格。三维结构化网格每方向细分 10 倍约为 1000 倍单元数。优化 C3D8 大变形时确认启用 NLGEOM 且发生有效变形。 |
   | 材料本构 | 增加有效积分点或加载历程，确认触发目标材料分支。 |
   | 接触搜索 | 扩大接触面和候选对规模，检查实际接触状态。 |
   | 稀疏求解 | 增加耦合自由度和矩阵规模，保留代表性的连接关系。 |
   | 模型读取 | 增加节点、单元和集合规模，单独核对读取阶段耗时。 |
   | 显式动力学 | 增加单元数，评估稳定时间步及总步数变化。 |

4. **验证代表性。** 在 `pilot/` 按规模隔离 Release 试跑和第 3 节的 rg 预采样。检查求解终点、有限值及适用的物理量（如反力平衡、能量或已知解），用日志和调用栈确认目标路径实际执行。缺少独立正确性证据时记录风险。可参考单次 Release 10～60 秒、目标计算路径 CPU 时间占比约 20% 或以上，均为指导值。I/O 或等待问题关注相应阶段的实际耗时。
5. **选择规模。** 样本充足、目标开销可测且资源可控即可停止扩充。若细化使无关的线性求解等成本主导，调整案例设计并重新试跑。必要时增加局部 benchmark 辅助归因，保留端到端验收，分别报告收益。仍无法触发或可靠测量目标时说明限制，不擅自改为优化其他热点。

在 `model/README.md` 记录来源、选择理由、生成命令及参数、规模、试跑数据、目标路径证据和验证限制。保留生成脚本和最终输入，试跑数据不计入正式基准。

### 两种模式共同冻结验收模型

在正式测量前固定输入及依赖、材料、网格、启动参数、收敛阈值、时间步、输出频率、预期终点、比较输出和精度标准。指定模型沿用用户原设置，指定功能使用选定的性能案例。冻结后如需更换案例，须另建任务目录并用优化前版本重新测量基准，禁止跨模型计算提速。

## 2. 用 Release 留存基准

在任何求解器代码优化前运行冻结的验收模型，保存独立的基准结果和日志。至少留存：

- HEAD、工作树 diff、构建参数、编译器、求解器 SHA-256、模型及依赖的 SHA-256。
- 完整命令、工作目录、机器/CPU、线程数与相关环境变量。
- 每轮退出码、wall-clock 秒数、完成状态/终止时刻、Newton 迭代和 cutback 等关键求解统计，以及位移、应力/应变等实际输出文件清单。

通过外部计时测量整个求解器进程，不包含构建、采样和结果比较。示例（目录需预先建立）：

```powershell
$timer = [System.Diagnostics.Stopwatch]::StartNew()
& .\bin\Release\NovaFEA_app.exe -i $model --output-csv $outputPrefix > $runLog 2>&1
$solverExit = $LASTEXITCODE
$timer.Stop()
$elapsedSeconds = $timer.Elapsed.TotalSeconds
if ($solverExit -ne 0) { throw "Solver failed: $solverExit" }
```

退出码为 0 后还要核实模型达到预期终点、文件来自本次运行且内容完整。基准本身失败或只完成部分步骤时，记录阻碍，不能以提前退出的耗时作为完整求解 benchmark。

建议先做一次预热，再测 3 次，使用独立输出目录，记录所有耗时、中位数和范围。长模型可按成本减少次数，明确样本数；波动明显时补测，不用单次最快值作结论。前后保持预热策略、线程数、输入、硬件及输出设置一致。计时期间不要并行构建、采样或运行其他重负载任务。

将选定有效轮次的输出冻结在 `baseline/`，以后只读；重复测量不覆盖它。这个任务基准与仓库 `test_case/baselines/novafea/` 的正式回归基准分开保存。

## 3. 用 rg 采样并检查报告质量

先确认 `vtune --version` 可执行；若 PATH 不含 VTune，查本机安装位置或环境初始化脚本。优先利用现有安装，不自动下载或更改系统配置。

```powershell
vtune -collect hotspots -result-dir $vtuneResult -- .\bin\RelWithDebInfo\NovaFEA_app.exe -i $model --output-csv $profilePrefix
vtune -report summary -r $vtuneResult -report-output $summaryReport
vtune -report hotspots -r $vtuneResult -group-by function -format csv -report-output $hotspotsReport
vtune -report callstacks -r $vtuneResult -report-output $stacksReport
```

`$vtuneResult` 必须是本轮新目录，其他变量为本轮独立报告/结果路径。逐条检查退出码、采集日志和实际报告；参数或报告类型不支持时，查本机 `vtune -help collect hotspots`、`vtune -help report hotspots`、`vtune -help report callstacks` 再调整。

进入优化前确认：有足够样本；能识别主要函数、模块和关键调用路径；符号对应本轮 rg 二进制。尽量解析源码行。只有地址、乱码或大量 unknown 时，先排查 PDB、符号搜索路径和栈回溯；不能把“采集成功”当成“热点可用”。保留采集时的二进制和符号，重建后不要用新符号解释旧样本。

采样不足时可重复运行冻结模型辅助定位，采样耗时与正式计时分开。指定模型时，较大模型只能辅助诊断，仍不足则报告限制。指定功能时，可返回第 1 节调整案例并重新冻结、建立基准。

## 4. 由热点提出并实施优化

从函数自身 CPU 时间、调用路径及源码判断成本来源，例如装配、稀疏求解、材料计算、分配或 I/O。不要把栈上累计时间重复相加，也不要将采样次数当成精确调用次数。CPU 热点不能解释大部分 wall time 时，结合日志检查等待、I/O 和并行情况，不凭 CPU 排名推断全部瓶颈。

先写出“热点证据 → 成本原因 → 预期改法 → 正确性风险”，再做局部、可归因的修改。保留物理公式、边界条件、收敛判据、精度和输出语义。缓存需考虑 Newton 迭代、变形几何、材料状态及接触状态的失效条件；并行修改需检查共享写入和归约误差。

每轮完成一项可检验改动，执行适用的单元/定向回归，再重新构建 Release 和 rg。候选使用新目录，重复第 2 节相同的 Release 测量；用新 rg 采样确认热点变化。VTune 下的耗时及 rg/Debug 耗时都不能充当 Release 提速数据。

## 5. 对比精度、耗时和回归

比较原始 Release 基准与本轮 Release 输出。逐一核对预期文件存在、表头、行列数、节点/单元 ID、帧/时间点、非有限值和求解终点；不能只比较一个末帧或挑选更容易通过的列。对 CSV 使用当前项目环境的 `symtest compare`，先用 `--help` 确认接口：

```powershell
& $symtest compare $baselineCsv $candidateCsv --file-type csv --csv-rtol 1e-5 --csv-atol 1e-8 --error-analysis > $compareReport 2>&1
if ($LASTEXITCODE -ne 0) { throw "CSV comparison failed: $compareReport" }
```

该命令对每个预期 CSV 分别执行，保存报告和返回码。以上为当前 `docs/testing.md` 的普通 CSV 回归容差；用例另有更严格或分量级要求时沿用用例标准。编号、行顺序、非数值内容和时间点需按模型语义核对。禁止通过放宽容差、过滤差异、减少输出或覆盖基准使比较通过。前后结果一致证明没有引入该模型可见的回归，不能替代已有物理正确性验证。

按改动范围运行项目回归：先用受影响用例定位问题，最终执行默认回归并保留报告：

```powershell
& $py run_build_and_test.py --build --itest --mode release
if ($LASTEXITCODE -ne 0) { throw 'Release regression failed' }
```

涉及数值算法且现有回归不足以覆盖风险时，按 `docs/testing.md` 补做相应物理验证；不以性能任务为由晋升基准。比较失败先定位原因，修复或撤销本轮相关改动；不要撤销用户已有更改。

用前后 Release 中位数计算 `speedup = T_before / T_after`，耗时降低百分比为 `(T_before - T_after) / T_before * 100%`。同时给出样本数和范围；差异落在波动内时结论为收益尚未证实。回归失败、结果不完整或实际变慢的候选不能作为成功优化交付。

有明确热点且收益仍可验证时继续迭代；达到用户目标、没有可靠收益方向或遇到实际阻碍时停止，保留有效改动和证据，并明确尚未完成的验证。

## 交付

在任务目录保存简短记录，列出基准与候选版本、主要热点及修改原因、各次 Release 耗时和提速、每个结果文件的精度比较、回归结果、证据路径及限制。最终向用户报告可复现的收益和未完成项。采样原始数据、符号及大体积 CSV 留在本地任务目录，默认不提交；不要自动提交、合并或修改 Obsidian 日志。

## 平台边界和参考

本流程的 `rg` 接口当前仅支持 Windows。Linux 请求先核对当地构建及符号配置，再用 `perf` 等可用工具建立等价证据；不能照搬 Windows 命令或把跨平台耗时直接比较。首次运行必须验证实际符号和调用栈质量。

- 项目命令和容差：目标工作树 `run_build_and_test.py`、`CMakePresets.json`、`docs/testing.md`。
- VTune 报告类型与输出选项：[Intel report 文档](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2025-4/report.html)。本机版本帮助优先用于确认可用参数。
