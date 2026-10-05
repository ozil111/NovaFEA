# 验证与回归测试

NovaFEA 将「与独立参考结果一致」和「本项目结果没有意外改变」分开检查。TDD 是开发方式，可以持续使用验证套件；开发完成后，普通贡献者和 CI 运行回归套件。

| 用途 | 配置入口 | 比较对象 | 是否需要 Abaqus |
|---|---|---|---|
| 日常开发、PR、push 回归 | `test_case/test_cases.json` | 当前 NovaFEA 输出 vs 已冻结的 NovaFEA 输出 | 否 |
| 单元/算法开发中的校核 | `test_case/validation_cases.json` | 当前 NovaFEA 输出 vs 本次 Abaqus 求解结果 | 是 |
| 发布可信度材料 | `docs/validation/*.md` 与同名 JSON | 验证范围、容差、误差、版本和文件指纹 | 阅读无需 Abaqus |

两套配置共用模型输入，分别维护步骤和验收标准。`symtest` 已支持多步执行、文件比较、筛选、统计和 JUnit；本次无需修改 `D:\Document\cli-test-framework`，验证记录和基准晋升属于 NovaFEA 项目流程。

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
python -m pip install "symtest-cli==1.4.0" "numpy<2.5"
python run_build_and_test.py --build --itest --mode release
# 已有求解器时
python test_case/test.py --suite regression --mode release
# 指定求解器
python test_case/test.py --suite regression --var solver=D:/path/NovaFEA_app.exe
# 筛选、失败重跑与断点续跑
python test_case/test.py --suite regression -t c3d8r_im_t01
python test_case/test.py --suite regression --last-failed
python test_case/test.py --suite regression --resume
```

默认 `--suite regression`。CI 的 push/PR 工作流明确选择它；既不调用 Abaqus，也不依赖 `extern/vuel` 或 `NOVAFEA_SKIP_ABAQUS`。当前回归套件包含 43 个用例，覆盖 tet4、解析器、C3D8R、核心行为检查，以及隐式绑定（tie）与隐式一般接触的解析解验收用例（`contact_implicit/`，判据为平衡量精确 + 罚公式预测的界面运动量）。

日常回归默认直接在 `test_case/` 运行。每个用例先清理自己声明的旧输出，再在源目录生成 JSONC、VTK、CSV 或导出 INP；冻结基准仍从 `test_case/baselines/novafea/` 读取，日常运行不会更新基准。需要隔离运行时，可显式传入 `--workspace <目录>`。

CSV 回归使用 `rtol=1e-5, atol=1e-8`，避免把跨编译器浮点舍入当成回归；当前 CSV 输出精度约 6 位有效数字，不宜要求字节相同。VTK 和 INP 使用文本比较。容差改变需要说明理由，不能为了消除失败照搬 Abaqus 的 2% 容差。

`--mode` 默认 debug；Release 基准也用于 Debug 回归。`run_build_and_test.py --mode msvc-release --itest` 会选择 MSVC Release 求解器。

## 开发阶段验证与基准晋升

验证需要可用的 Abaqus、许可证，以及通过 `--extractor-dir` 显式提供的 ODB 提取脚本（原 `extern/vuel/extractODB` 已随 vuel 子模块移除）：

```powershell
# 保留原来的 TDD 验证流程，按正在开发的用例运行
python test_case/test.py --suite validation --mode release -t c3d8r_im_t01 --workers 1
# 完整验证
python run_build_and_test.py --itest --suite validation --mode release
# 确认有意改变的结果后，重新验证并晋升本次输出
python test_case/test.py --suite validation --mode release --promote-baseline --workers 1
# 也可只晋升指定用例
python test_case/test.py --suite validation --mode release -t c3d8r_im_t01 --promote-baseline
```

`--promote-baseline` 会完整重新运行选中用例；全部通过后，把用例在 `prepare_case.py` 中声明的输出（如 JSONC、VTK、CSV、导出 INP）从 `.work` 复制回 `test_case/` 对应路径，并将回归比较所需的 NovaFEA 产物复制到 `test_case/baselines/novafea/<case>/`。它还会写入 `manifest.json` 和 `docs/validation/<UTC时间>.{md,json}`，记录晋升文件的哈希。选中用例失败、跳过或缺少输出时不会晋升。未选中的基准和源目录结果保留各自原有内容。局部晋升不代表当前版本的整套验证已通过；发布验证应不带 `-t`、`--tag` 等筛选运行完整套件。

验证禁用 `--resume`，晋升不与 `--last-failed` 混用，防止把历史成功步骤误记为本次完整验证。`--update-baseline` 在项目入口中明确拒绝，避免错误地把 NovaFEA 结果写进 Abaqus 参考文件；不应绕过入口直接执行 symtest 的基准覆盖功能。

每次验证重新生成 ODB 和参考 CSV，提取失败即失败。`NOVAFEA_SKIP_ABAQUS=1` 在验证中会报错；缺少 Abaqus 时使用回归套件。

回归失败时先判断是否是缺陷。如果是预期数值改动，先更新物理验证依据并通过验证，再显式晋升、审查基准 diff。提交代码、模型/验收配置、NovaFEA 基准、manifest 和验证记录，其他开发者即可直接运行回归。

## 产物与可追溯性

- `test_case/`：日常 regression 的默认执行目录。用例开始时清理它声明的输出，避免旧文件造成假通过；运行会更新该目录中的生成结果。
- Git 只跟踪模型输入、脚本与测试配置、独立参考文件以及 `baselines/novafea/` 中的冻结结果；源目录下生成的 JSONC、CSV、VTK、MTX 和导出 INP 留在本地，由 `.gitignore` 排除。作为测试输入的 JSONC 仍跟踪。
- `.work/validation/<mode>/`：validation 的默认隔离执行目录，复制输入和冻结基准，保存 ODB、CSV、VTK、导出 INP 及 symtest 状态；Git 忽略。显式指定 `--workspace` 时，regression 也可隔离运行。两套内置配置的第一步都必须是 `{python} prepare_case.py <输出路径...>`，比较的 actual 文件也必须在清理列表中；运行前会检查这个契约，违反时直接报错。
- `reports/<suite>/<mode>/`：文本报告、`results.json`、可选 JUnit；验证另含 `validation.md/json`。这些是本地报告，Git 忽略。
- `baselines/novafea/`：纳入版本控制的 NovaFEA 冻结输出及 manifest。
- `docs/validation/`：显式晋升时保存的验证证据，纳入版本控制，README 链接该目录。

两套测试的失败重跑/断点状态不会混用。同一套件和 mode 的并发命令需各自指定不同 `--workspace`；自定义配置文件不自动复制输入，不能用于基准晋升。

验证 JSON 保存运行时间、源代码 HEAD、工作树状态、求解器 SHA-256、输入/配置/提取器 SHA-256、Abaqus 版本、逐项断言统计及基准来源。SHA-256 标识本次实际二进制；源代码 HEAD 本身不能证明二进制来自该提交。正式发布前应从审查后的代码重建求解器，再生成验证记录。

## 目前能证明什么

本轮已实际运行 Abaqus 并生成 [验证记录](validation/20260922T023033970155Z.md)。这个记录涵盖 9 个通过用例，其中 6 个是数值对比、2 个是导出 INP 被 Abaqus 成功求解、1 个 tet4 只比较历史 NovaFEA VTK。

现有 Abaqus 容差和校核范围保留：位移相对容差 2%、绝对容差 `1e-8`；T01 与两种畸变单元的单元场相对容差 2%、绝对容差 `0.01`；T02 单元场仅比较 CSV 第 2–13 行（相对容差 2%、绝对容差 `1e-8`）。T05/T07 只校核位移。回归冻结更多单元场数据有助于发现行为变化，但不等于这些量已获得独立验证。

报告中的 CSV 误差统计包含数值编号，单元场还可能混合应力和应变；不要把汇总最大绝对误差当作某个物理量的误差。近零参考值的相对误差可能无穷大，JSON 将非有限统计值表示为字符串，判定仍以原始容差规则为准。

这些是特定算例、特定版本、特定输出量的对照证据，不代表整个有限元求解器已获得全面验证。后续建议按物理量添加通道统计，并逐步增加解析解、patch test、收敛性和守恒测试；这不影响现在保留 Abaqus TDD 与独立运行回归。
