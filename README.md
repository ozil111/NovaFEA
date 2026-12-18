# NovaFEA

[![License](https://img.shields.io/badge/license-MPL--2.0-blue.svg)](LICENSE)

**NovaFEA** 是一个工业有限元软件的开源替代项目。包括隐式结构求解器和显式结构求解器。

[NovaFEA 的核心设计](docs/design.md)从一个双块拉伸算例出发，介绍模型、离散问题和已接受状态。

## 核心特性

当前支持的求解功能：

- **单元**：C3D8R 八节点六面体（单点缩减积分，几何非线性路径采用 Puso, Michael A.. “A highly efficient enhanced assumed strain physically stabilized hexahedral element.” International Journal for Numerical Methods in Engineering 49 (2000): 1029-1064 的 EAS 稳定化；行为对标 Abaqus C3D8R）；C3D8 全积分八节点六面体；C3D8I 不相容模式八节点六面体（13 个内部自由度逐单元静力凝聚，含 NLGEOM 大变形内核，仅线弹性）；Tet4 四节点四面体（含 NLGEOM 大变形内核）；C3D10 二阶四面体（线性静力与结果导出，暂不支持非线性/显式/接触）
- **材料**：各向同性线弹性；减缩多项式（N=1..3，含 Yeoh 与 NEO HOOKE）超弹性，支持试验数据拟合
- **分析类型**：线性静力；隐式几何非线性静力（Newton-Raphson + cutback，跟随载荷、指定位移加载）；显式动力学（中心差分 + 集中质量，CFL 稳定步长估算）
- **接触**：penalty 节点对面通用接触（含库仑摩擦、增广拉格朗日法向）；Puso & Laursen mortar 面对面接触；接触诊断 CSV 输出
- **绑定约束**：面面绑定（mesh tying），支持 penalty 与 dual mortar（Puso & Laursen 2004）自由度消元两种方法；mortar 消元支持线性与非线性静力路径、不匹配网格与从节点 ADJUST 重定位，行为对标 Abaqus `*TIE`（SURFACE TO SURFACE）
- **载荷与边界**：节点集中力（`*CLOAD`）、面压（`*DSLOAD`）、SPC 位移约束（含指定位移加载）、幅值曲线（线性/周期）
- **输入输出**：Abaqus INP 解析/导出、JSON/JSONC 原生格式双向、VTK 与 Abaqus 兼容 CSV 结果输出
- **验证与回归分离**：开发时使用 Abaqus 校核；日常与 CI 使用已冻结的 NovaFEA 输出回归。[测试流程](docs/testing.md) · [验证记录](docs/validation/README.md)

## 安装与构建

项目使用 `vcpkg`管理 C++ 依赖，并提供了一套脚本来简化环境配置。

### 1. 依赖管理 (Vcpkg)

在首次构建前，需安装 C++ 依赖项：

- **Windows**: 运行 `.\build_scripts\vcpkg_install.bat`
- **Linux/macOS**: 运行 `./build_scripts/vcpkg_install.sh`

该脚本会自动下载并引导 vcpkg，随后安装 `vcpkg.json`中定义的所有库。

> **Linux/macOS 前置条件**：需要 `cmake >= 3.19`、`ninja` 和支持 C++20 的编译器（GCC/Clang）；
> vcpkg 需可通过 `vcpkg` 命令访问，或设置环境变量 `VCPKG_ROOT`（CMake 据此定位 vcpkg 工具链）。
> Linux 构建使用 `linux` / `linux-release` 预设，即沿用原有命令：
> `python run_build_and_test.py --build --itest --mode release`。

### 2. 自动化构建与测试工具

我们推荐使用根目录下的 `run_build_and_test.py`脚本，它整合了构建与集成测试流程。

**基本用法：**

```bash
python run_build_and_test.py [OPTIONS]
```

**常用选项：**

- `--build`: 执行 CMake 构建流程。
- `--itest`: 运行回归测试（位于 `test_case/`目录，默认不需要 Abaqus）。
- `--suite {regression, validation}`: 选择回归或开发阶段的 Abaqus 验证。
- `--mode {debug, release, gcc, gcc-release, msvc, msvc-release}`: 指定构建模式（默认为 `debug`）。
- `--rebuild`: 在构建前清理之前的构建目录。

**示例：**

```bash
# 构建并运行集成测试
python run_build_and_test.py --build --itest
```

### VS Code 与 clangd

把当前 worktree 根目录作为 VS Code 文件夹打开。安装 clangd 和 CMake Tools 扩展，选择 Ninja 预设（Windows 可用 `default` 或 `release`，Linux 可用 `linux`）。CMake Tools 配置成功后会将当前 worktree 的 `compile_commands.json` 复制到根目录，clangd 会自动读取。首次配置需要先准备好 vcpkg 依赖。

如果用命令行配置，也可以将当前 worktree 构建目录里的 `compile_commands.json` 复制到该 worktree 根目录。

## 测试框架

基于 `symtest-cli`，默认回归无需安装 Abaqus；开发阶段保留显式选择的 Abaqus 验证。Python 依赖及版本统一以 [requirements.txt](requirements.txt) 为准，本地和 CI 使用同一安装入口。

```powershell
python -m pip install -r requirements.txt
# 日常 / CI：当前 NovaFEA 与冻结的 NovaFEA 结果比较
symtest run --workspace test_case
# 开发：重新运行 Abaqus 校核（提取脚本位于 extern/extractODB 子模块，
# 克隆后先执行 git submodule update --init）
python test_case/validate_solver.py --mode release --workers 1
# 验证全部通过后更新 NovaFEA 回归基准，并保存验证文档
python test_case/validate_solver.py --mode release --promote-baseline --workers 1
```

详细命令、容差、产物与提交规则见 [测试说明](docs/testing.md)。实际 Abaqus 对照结果见 [验证记录](docs/validation/README.md)。

## 目录结构

```markdown
.
├── system/             # C++ 求解系统（单元、材料、装配、时间积分、IO 等）
├── data_center/        # C++ 核心数据（网格、组件、上下文等）
├── extern/fea_codegen/ # FEA 代码生成器（git submodule）
├── docs/demos/jax/     # JAX 示例脚本
├── case/               # 仿真算例输入文件
├── build_scripts/      # 基础构建脚本 (vcpkg_install, build)
├── test_case/          # 基于 cli-test-framework 的集成测试
├── run_build_and_test.py # 统一工作流脚本
└── vcpkg.json          # C++ 依赖定义
```

## 许可

本项目采用[Mozilla Public License 2.0 (MPL-2.0)](LICENSE) 许可证
