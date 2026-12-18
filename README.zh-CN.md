# NovaFEA

**一个用 C++20 编写的开源结构有限元求解器。**

[English](README.md) · [构建](#构建) · [用户手册](docs/manual.md) · [MPL 2.0](LICENSE)

## 开源有限元求解器能走多远？

我最初写 NovaFEA 是为了学懂有限元求解器。后来，在一根只用四个单元模拟的梁上，NovaFEA 和 Abaqus 的位移 CSV 最大绝对差只有 **8.15 × 10⁻¹¹**。我开始认真考虑，能否让更多工程师亲手检验一款开源求解器，逐步建立对它的信任。

这是一次 [C3D8I 纯弯算例对照](docs/validation/20261201T071013284477Z.md)的结果，按模型的长度单位计。同批五个算例均通过了位移比较。[几何非线性弯曲](docs/validation/20261215T071006685702Z.md)有单独的容差和结果。

**复现 Abaqus 是一个里程碑。最终要检验的是对真实结构的预测。** [为什么我想继续做下去](docs/how-far.zh-CN.md)

## 亲手检查这根梁

[构建](#构建)后在仓库根目录运行。第一条命令显示[输入文件](test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp)选中了什么公式，后两条分别求解 C3D8I 和 C3D8。三步都无需 Abaqus。

```sh
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp --explain
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp --output-csv incompatible
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect_c3d8.inp --output-csv full
```

在 `incompatible_disp.csv` 里找到节点 9，横向位移 `u2` 应约为 **0.0008**。在两份 `*_disp.csv` 中分别计算 `(u2[1] + u2[17]) / 2 - u2[9]`，下标为节点编号。跨中挠度分别约为 0.0008000 和 0.0004044。

## 求解范围

- 线性与几何非线性静力、模态分析、显式动力学。可研究超弹性、摩擦接触和非匹配网格绑定。
- 支持 [JSON/JSONC](docs/json_format_reference.md) 和部分 Abaqus INP 关键字，输出 VTK 和 CSV。先用 `--explain` 检查具体组合，或查阅[单元公式注册表](system/element/FormulationRegistry.cpp)。
- [Solid Core](docs/design.md) 区分输入模型、离散问题和已接受状态。[Lean 4 工程](formal/CONTRACT_INDEX.md)证明了形式模型的部分性质，C++ 数值行为由[算例](docs/validation)检验。

## 构建

准备支持 C++20 的编译器、CMake 3.30 及以上版本、Python 3.12 和已完成引导安装的 vcpkg。激活 Python 虚拟环境后执行以下命令。首页算例和日常回归都无需安装 Abaqus。

```sh
git clone https://github.com/ozil111/NovaFEA.git
cd NovaFEA
python -m pip install -r requirements.txt
```

**Linux** 下安装 Ninja，并将 `VCPKG_ROOT` 指向 vcpkg 根目录。

```sh
"$VCPKG_ROOT/vcpkg" install --triplet x64-linux
python run_build_and_test.py --build --itest --mode release
```

**Windows** 下使用 Visual Studio 2022，安装“使用 C++ 的桌面开发”。[预设文件](CMakePresets.json)中的 `msvc_release` 默认使用 `D:/Document/vcpkg`。如果安装位置不同，请同步调整该预设的 `toolchainFile` 和下面的命令，或参考 [CI 构建步骤](.github/workflows/ci.yml)。

```powershell
D:/Document/vcpkg/vcpkg.exe install --triplet x64-windows
python run_build_and_test.py --build --itest --mode msvc-release
```

`--itest` 将当前输出与冻结的 NovaFEA 结果比较。如需重新运行 Abaqus 做独立校核，请按[验证流程](docs/testing.md)准备 `extern/extractODB` 子模块。
