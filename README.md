# NovaFEA

**An open-source structural finite element solver written in C++20.**

[简体中文](README.zh-CN.md) · [Build](#build) · [CLI manual](docs/manual.md) · [MPL 2.0](LICENSE)

## How far can an open-source finite element solver go?

I started NovaFEA to learn how solvers work. Then I ran a four-element beam through NovaFEA and Abaqus. The largest absolute difference in the displacement CSV was **8.15 × 10⁻¹¹** in the model’s length units. That made me wonder what it would take to build an open solver that engineers could test and trust.

That figure comes from [one C3D8I pure bending test](docs/validation/20261201T071013284477Z.md). All five displacement comparisons in that run passed. [Geometrically nonlinear bending](docs/validation/20261215T071006685702Z.md) has its own tolerances and results.

**Matching Abaqus is a milestone. Matching reality is the goal.** [The story behind NovaFEA](docs/how-far.md)

## Try the beam

After [building](#build), run these commands from the repository root. The first shows which formulation the [input](test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp) selected. The next two solve the C3D8I and C3D8 variants. All three run without Abaqus.

```sh
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp --explain
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect.inp --output-csv incompatible
./bin/Release/NovaFEA_app -i test_case/implicit/element/c3d8i/c3d8i_bend_rect/c3d8i_bend_rect_c3d8.inp --output-csv full
```

In `incompatible_disp.csv`, look for node 9. Its transverse displacement `u2` should be about **0.0008**. In each `*_disp.csv`, compute `(u2[1] + u2[17]) / 2 - u2[9]` using node labels. Expect midspan deflections of 0.0008000 and 0.0004044, respectively.

## Solver scope

- Linear and geometrically nonlinear statics, modal analysis and explicit dynamics. Examples include hyperelasticity, frictional contact and ties between nonmatching meshes.
- [JSON/JSONC](docs/json_format_reference.md) and a subset of Abaqus INP in, VTK and CSV out. Check combinations with `--explain` or inspect the [formulation registry](system/element/FormulationRegistry.cpp).
- [Solid Core](docs/design.md) separates the input model, discrete problem and accepted state. [Lean 4 proofs](formal/CONTRACT_INDEX.md) cover selected properties of the formal model. [Numerical comparisons](docs/validation) exercise the C++ solver.

## Build

Use a C++20 compiler, CMake 3.30+, Python 3.12 and a bootstrapped vcpkg. Run from the repository root in an active Python environment. The example and regression suite run without Abaqus.

```sh
git clone https://github.com/ozil111/NovaFEA.git
cd NovaFEA
python -m pip install -r requirements.txt
```

**Linux** · Install Ninja and set `VCPKG_ROOT` to the vcpkg checkout.

```sh
"$VCPKG_ROOT/vcpkg" install --triplet x64-linux
python run_build_and_test.py --build --itest --mode release
```

**Windows** · Use Visual Studio 2022 with Desktop development with C++. The `msvc_release` [preset](CMakePresets.json) assumes vcpkg is at `D:/Document/vcpkg`. Adjust its `toolchainFile` for your installation or use the [CI build commands](.github/workflows/ci.yml).

```powershell
D:/Document/vcpkg/vcpkg.exe install --triplet x64-windows
python run_build_and_test.py --build --itest --mode msvc-release
```

`--itest` compares against frozen NovaFEA outputs. To compare with a fresh Abaqus run, follow the [validation workflow](docs/testing.md) with the `extern/extractODB` submodule.
