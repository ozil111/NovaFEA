# 验证与回归测试

NovaFEA 将「与独立参考结果一致」和「本项目结果没有意外改变」分开检查。TDD 是开发方式，可以持续使用验证套件；开发完成后，普通贡献者和 CI 运行回归套件。

| 用途 | 配置入口 | 比较对象 | 是否需要 Abaqus |
|---|---|---|---|
| 日常开发、PR、push 回归 | `test_case/test_cases.json` | 当前 NovaFEA 输出 vs 已冻结的 NovaFEA 输出 | 否 |
| 单元/算法开发中的校核 | `test_case/validation_cases.json` | 当前 NovaFEA 输出 vs 本次 Abaqus 求解结果 | 是 |
| 发布可信度材料 | `docs/validation/*.md` 与同名 JSON | 验证范围、容差、误差、版本和文件指纹 | 阅读无需 Abaqus |

两套配置共用模型输入，分别维护步骤和验收标准。`symtest` 已支持多步执行、文件比较、筛选、统计和 JUnit，测试直接使用其 CLI。验证记录和基准晋升属于 NovaFEA 项目流程，由 `test_case/validate_solver.py` 调用同一个 CLI 后处理结果。本次无需修改 symtest-cli。

```mermaid
flowchart LR
    I[共用模型输入] --> V[NovaFEA + Abaqus 验证]
    V --> P{选中用例全部通过}
    P -->|显式晋升| B[冻结 NovaFEA 输出]
    P --> D[保存验证记录]
    I --> R[开发者 / CI 运行 NovaFEA]
    B --> R
    R --> C[数值回归结果]
```

## 日常回归

安装 CI 同版本测试依赖，构建后运行：

```powershell
python -m pip install "symtest-cli==1.5.4" "numpy<2.5"
python run_build_and_test.py --build --itest --mode release
# 已有 Release 求解器时，在激活的项目 Python 环境中运行
cd test_case
symtest run
# 指定 Debug 或其他求解器（绝对路径最清楚）
symtest run --var solver=F:/workspace/NovaFea/bin/Debug/NovaFEA_app.exe
# 筛选、失败重跑、断点续跑及其他新 CLI 功能直接使用
symtest run -t c3d8r_im_t01
symtest run --last-failed
symtest run --resume
symtest run --error-analysis-all
# 从仓库根目录运行的等价形式
# symtest run --workspace test_case
```

`test_case/.symtest/symtest.json` 保存默认配置：回归配置、4 个并行 worker、历史目录和文本 / HTML / JUnit 报告路径。命令行参数优先于项目默认值。验证入口的默认值（验证配置、并行、误差分析、验证报告路径）保存在 `test_case/.symtest/validation.json`，通过 `--defaults` 显式选用，替代默认的 `symtest.json`（见下文）。每个用例通过原生 `variables` 提供默认 Release 求解器 `../bin/Release/NovaFEA_app`（Windows 自动查找 `.exe`）和 `python`；需要改变解释器时用 `--var python=<绝对路径>`。运行前应激活项目环境，保证 Python 及其 console scripts 位于 PATH。

CI 的 push/PR 工作流直接使用 `symtest run --workspace test_case`，既不调用 Abaqus，也不依赖 `extern/vuel` 或 `NOVAFEA_SKIP_ABAQUS`。当前回归套件包含 48 个用例，包括核心行为检查、C3D8R、超弹性、隐式绑定和接触验收。

日常回归直接在 `test_case/` 运行。每个用例在 `execution.outputs` 中声明生成文件，symtest 在执行前及重试前清理旧产物；`--resume` 使用框架对已完成步骤产物的信任规则。冻结基准从 `test_case/baselines/novafea/` 读取。旧的 `test_case/test.py` 与 `prepare_case.py` 已移除。

CSV 回归使用 `rtol=1e-5, atol=1e-8`，避免把跨编译器浮点舍入当成回归；位移和单元 CSV 使用 `double::max_digits10`（17 位有效数字）输出，采用数值比较，不要求字节相同。历史冻结 CSV 可能仅保留 6 位有效数字。VTK 和 INP 使用文本比较。容差改变需要说明理由，不能为了消除失败照搬 Abaqus 的 2% 容差。

`run_build_and_test.py --mode` 默认 debug；直接 `symtest run` 默认使用 Release。Release 基准也用于 Debug 回归。`run_build_and_test.py --mode msvc-release --itest` 会选择 MSVC Release 求解器。

## 开发阶段验证与基准晋升

验证需要可用的 Abaqus、许可证，以及 ODB 提取脚本 `extern/extractODB` 子模块（独立仓库 `ozil111/extractODB`）。克隆后先执行 `git submodule update --init`；也可用 `--extractor-dir` 临时指向开发中的提取器目录：

```powershell
# 保留原来的 TDD 验证流程，按正在开发的用例运行
python test_case/validate_solver.py --mode release -t c3d8r_im_t01 --workers 1
# 完整验证
python test_case/validate_solver.py --mode release --workers 1
# 确认有意改变的结果后，重新验证并晋升本次输出
python test_case/validate_solver.py --mode release --promote-baseline --workers 1
# 也可只晋升指定用例
python test_case/validate_solver.py --mode release -t c3d8r_im_t01 --promote-baseline
# 临时使用开发中的提取器版本
python test_case/validate_solver.py --mode release --extractor-dir F:/workspace/extractODB --workers 1
```

`--promote-baseline` 会完整重新运行选中用例；全部通过后，把用例在 `execution.outputs` 中声明的输出（如 JSONC、VTK、CSV、导出 INP）从 `.work` 复制回 `test_case/` 对应路径，并将回归比较所需的 NovaFEA 产物复制到 `test_case/baselines/novafea/<case>/`。它还会写入 `manifest.json` 和 `docs/validation/<UTC时间>.{md,json}`，记录晋升文件的哈希。选中用例失败、跳过或缺少输出时不会晋升。未选中的基准和源目录结果保留各自原有内容。局部晋升不代表当前版本的整套验证已通过；发布验证应不带 `-t`、`--tag` 等筛选运行完整套件。

`validate_solver.py` 只解析项目专用参数（`--solver`、`--mode`、`--workspace`、`--extractor-dir`、`--promote-baseline`），其余筛选、并行和历史参数传给 symtest CLI；不维护 runner 或报告生成器的 Python API 适配。默认 Release，报告固定包含全部误差统计。

验证脚本禁用 `--resume`、`--last-failed` 和 `--update-baseline`，确保记录本次完整步骤；原生 `symtest run` 提供这些选项，项目流程限制仅用于证据和晋升。不要对实时 Abaqus 参考配置使用 `--update-baseline`，它会覆盖独立参考文件。更新回归基准应使用上述验证后晋升流程。

只需要原生测试结果时，也可以在 `test_case/` 运行 `symtest run --defaults .symtest/validation.json --var extractor_dir=<脚本目录>`；`--defaults` 用显式默认参数文件替代 `.symtest/symtest.json`，其中已固定验证配置、并行与 `--error-analysis-all`，且严格校验（文件缺失或键写错直接报错）。此命令在源目录执行，不生成项目验证证据或晋升基准。需要隔离目录、版本和文件指纹时使用验证脚本。

每次验证重新生成 ODB 和参考 CSV，提取失败即失败。`NOVAFEA_SKIP_ABAQUS=1` 在验证中会报错；缺少 Abaqus 时使用回归套件。

回归失败时先判断是否是缺陷。如果是预期数值改动，先更新物理验证依据并通过验证，再显式晋升、审查基准 diff。提交代码、模型/验收配置、NovaFEA 基准、manifest 和验证记录，其他开发者即可直接运行回归。

## 产物与可追溯性

- `test_case/`：日常 regression 的默认执行目录。用例开始时清理它声明的输出，避免旧文件造成假通过；运行会更新该目录中的生成结果。
- Git 只跟踪模型输入、脚本与测试配置、独立参考文件以及 `baselines/novafea/` 中的冻结结果；源目录下生成的 JSONC、CSV、VTK、MTX 和导出 INP 留在本地，由 `.gitignore` 排除。作为测试输入的 JSONC 仍跟踪。
- `.work/validation/<mode>/`：validation 的默认隔离执行目录，复制输入和冻结基准，保存 ODB、CSV、VTK、导出 INP 及 symtest 状态；Git 忽略。regression 在自行准备输入后也可通过 `--workspace` 隔离运行。两套内置配置使用 `execution.outputs` 声明产物，比较的 actual 文件也须列入；隔离目录复制和晋升使用同一声明，symtest 负责运行前清理。
- `reports/regression/`：原生 CLI 的文本、HTML、JUnit 报告；需 JSON 时用 `--output-format json` 重定向。`reports/validation/<mode>/` 另含 `results.json` 与 `validation.md/json`。这些是本地报告，Git 忽略。
- `baselines/novafea/`：纳入版本控制的 NovaFEA 冻结输出及 manifest。
- `docs/validation/`：显式晋升时保存的验证证据，纳入版本控制，README 链接该目录。

日常回归历史默认保存在 `.symtest/regression/`，构建入口按 mode 进一步分目录；验证使用隔离工作目录。原生 `--workspace` 仅改变执行位置，不复制输入；需要自行准备模型、基准和 comparators。并发命令须使用不同工作目录及报告路径。验证脚本只使用内置验证配置，不能晋升自定义配置。

验证 JSON 保存运行时间、源代码 HEAD、工作树状态、求解器 SHA-256、输入/配置/提取器 SHA-256、Abaqus 版本、逐项断言统计及基准来源。SHA-256 标识本次实际二进制；源代码 HEAD 本身不能证明二进制来自该提交。正式发布前应从审查后的代码重建求解器，再生成验证记录。

## 目前能证明什么

本轮已实际运行 Abaqus 并生成 [验证记录](validation/20260922T023033970155Z.md)。这个记录涵盖 9 个通过用例，其中 6 个是数值对比、2 个是导出 INP 被 Abaqus 成功求解、1 个 tet4 只比较历史 NovaFEA VTK。

现有 Abaqus 容差和校核范围保留：位移相对容差 2%、绝对容差 `1e-8`；T01 与两种畸变单元的单元场相对容差 2%、绝对容差 `0.01`；T02 单元场仅比较 CSV 第 2–13 行（相对容差 2%、绝对容差 `1e-8`）。T05/T07 只校核位移。回归冻结更多单元场数据有助于发现行为变化，但不等于这些量已获得独立验证。

报告中的 CSV 误差统计包含数值编号，单元场还可能混合应力和应变；不要把汇总最大绝对误差当作某个物理量的误差。近零参考值的相对误差可能无穷大，JSON 将非有限统计值表示为字符串，判定仍以原始容差规则为准。

这些是特定算例、特定版本、特定输出量的对照证据，不代表整个有限元求解器已获得全面验证。后续建议按物理量添加通道统计，并逐步增加解析解、patch test、收敛性和守恒测试；这不影响现在保留 Abaqus TDD 与独立运行回归。
