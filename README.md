# NovaFEA

[![License](https://img.shields.io/badge/license-MPL--2.0-blue.svg)](LICENSE)

**NovaFEA** 是一个实验性的工业有限元软件的开源替代项目。包括隐式结构求解器和显式结构求解器。

> 注：Simdroid 模型检查/修改工具（模型导入、Part 连接图、部件删除、连接保持缩减、蓝图回写导出、TUI 交互）已拆分至独立的 **simdroid-tool** 仓库，两仓库仅通过文件协作。

## 核心特性

- **高性能hex8r_EAS单元**：参考Puso, Michael A.. “A highly efficient enhanced assumed strain physically stabilized hexahedral element.” International Journal for Numerical Methods in Engineering 49 (2000): 1029-1064.构建了工业级的单点积分六面体单元
- **高精度回归测试**: 使用[symtest_cli](https://github.com/ozil111/symtest-cli)进行回归测试，可以进行高精度有限元结果对比，保证结果的正确性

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

### 2. 自动化构建与测试工具

我们推荐使用根目录下的 `run_build_and_test.py`脚本，它整合了构建与集成测试流程。

**基本用法：**

```bash
python run_build_and_test.py [OPTIONS]
```

**常用选项：**

- `--build`: 执行 CMake 构建流程。
- `--itest`: 运行集成测试（位于 `test_case/`目录）。
- `--mode {debug, release, gcc, gcc-release, msvc, msvc-release}`: 指定构建模式（默认为 `debug`）。
- `--rebuild`: 在构建前清理之前的构建目录。

**示例：**

```bash
# 构建并运行集成测试
python run_build_and_test.py --build --itest
```

## 测试框架

### 集成测试 (symtest_cli)

位于 `test_case/`目录，基于 symtest_cli 开发。

该框架通过 `test_case/test_cases.json`定义测试矩阵，自动运行 `NovaFEA`命令行工具并验证输出结果。

- **运行方式**：

```bash
python run_build_and_test.py --itest
```

- **手动运行**（需激活 Python 环境）：

**依赖安装：**

```bash
pip install cli_test_framework==0.9.0
```

`test.py` 基于 `cli_test_framework`，支持按案例名称和标签筛选运行。

**用法：**

```bash
cd test_case
python test.py [--test-target <name...>] [--tag <tag...>]
```

**参数说明：**

| 参数 | 说明 |
|------|------|
| `--test-target` | 指定要运行的测试案例名称，支持多个，例如：`--test-target tet4_mat1_im` |
| `--tag` | 按标签过滤测试案例，支持多个（OR 关系），例如：`--tag solver implicit` |

**示例：**

```bash
# 运行所有测试
python test.py

# 只运行指定案例
python test.py --test-target tet4_mat1_im

# 按标签过滤（运行 implicit 标签的案例）
python test.py --tag implicit

# 组合筛选
python test.py --test-target tet4_mat1_im --tag solver
```

测试结果将自动生成报告并保存于 `test_case/test_report.txt`。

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
