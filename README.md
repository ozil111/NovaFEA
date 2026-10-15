# NovaFEA

[![License](https://img.shields.io/badge/license-MPL--2.0-blue.svg)](LICENSE)

**NovaFEA** 是一个实验性的工业有限元软件的开源替代项目。包括隐式结构求解器和显式结构求解器。

> 注：Simdroid 模型检查/修改工具（模型导入、Part 连接图、部件删除、连接保持缩减、蓝图回写导出、TUI 交互）已拆分至独立的 **simdroid-tool** 仓库，两仓库仅通过文件协作。

## 核心特性

- **高性能hex8r_EAS单元**：参考Puso, Michael A.. “A highly efficient enhanced assumed strain physically stabilized hexahedral element.” International Journal for Numerical Methods in Engineering 49 (2000): 1029-1064.构建了工业级的单点积分六面体单元
- **验证与回归分离**：开发时使用 Abaqus 校核；日常与 CI 使用已冻结的 NovaFEA 输出回归。[测试流程](docs/testing.md) · [验证记录](docs/validation/README.md)

## 安装与构建

项目使用 `vcpkg`管理 C++ 依赖，并提供了一套脚本来简化环境配置。

### 0. 获取子模块

```bash
git submodule update --init --recursive
```

后续更新子模块到各自分支最新提交：

```bash
git submodule update --remote --recursive
```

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

## 测试框架

基于 `symtest-cli`，默认回归无需安装 Abaqus；开发阶段保留显式选择的 Abaqus 验证。

```powershell
python -m pip install "symtest-cli==1.5.2" "numpy<2.5"
# 日常 / CI：当前 NovaFEA 与冻结的 NovaFEA 结果比较
symtest run --workspace test_case
# 开发：重新运行 Abaqus 校核
python test_case/validate_solver.py --extractor-dir F:/path/extractODB --mode release --workers 1
# 验证全部通过后更新 NovaFEA 回归基准，并保存验证文档
python test_case/validate_solver.py --extractor-dir F:/path/extractODB --mode release --promote-baseline --workers 1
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
