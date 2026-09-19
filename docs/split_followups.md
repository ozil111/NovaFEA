# 仓库拆分后续事项（与拆分必需项分离，均不在拆分范围内执行）

拆分（tag `pre-simdroid-tool-split` → simdroid-tool 仓库初始化）已完成的必需项不再重复记录。
以下事项按计划明确推迟，执行前需单独评估。

已解决事项（2025-09 批次）：
- 组件语义修正：`SimdroidPart` 已拆解为中性 `Part` + `MaterialBinding`（`simdroid_components.h`），
  JsonParser/AbaqusParser 写入端与 TopologySystems/JsonExporter/AbaqusExporter 读取端均已改造；
  JsonParser 派生实体的所有权改由 `Component::JsonDerived` 标签组件标记，
  `"Part_pid_"` 前缀识别机制已移除。
- 淘汰：`.xfem` 全链路已移除（FemParser/FemExporter、parser_base 的 BlockHandler/
  GenericLineParser/string_utils、mesh 下六个子 parser/exporter、`main_novafea.cpp`
  白名单与分派、CMake 引用）；`data_center/mesh.h` 与 `Component::CurveRef` 已删除。
  `Component::OriginalID` 及其回退读取按计划暂保留（parser_base 写入端随 .xfem 移除消失，
  AbaqusParser 写入端仍在）。
- Bug 修复：显式求解入口（`main0_explicit.cpp`）现于求解前惰性构建 TopologyData（对齐隐式入口）；
  `build_scripts/build.sh` 已补 `--gcc/--gcc-release` 分支并将 vcpkg 检查改为基于 `$VCPKG_ROOT`；
  `analysis_component.h` 中与组件同名的全局 `using AnalysisID = int;` 已删除。

## 1. INP 批处理入口完善

- 现状：`main_novafea.cpp` 批处理白名单仅 `.json/.jsonc`，`.inp` 被拒绝；
  而 `AbaqusParser` 已完整写入 `AnalysisType/analysis_entity`，具备驱动求解的数据条件。
- 待办：批处理白名单与分派加入 `.inp → AbaqusParser`，并明确记录 INP 支持的关键字范围
  （当前支持：`*NODE, *ELEMENT, *NSET, *ELSET, *MATERIAL(+*DENSITY,*ELASTIC), *SOLID SECTION,
  *AMPLITUDE, *STEP(+*DYNAMIC,*BOUNDARY,*CLOAD), *END STEP`，见 `AbaqusParser.h`）。

## 2. 自动 bug 缩减增强（Simdroid 工具仓）

- 自动二分缩减 + 自动运行目标程序判断 bug 是否复现。当前 remesh 按压缩比均匀抽稀，
  已有 `validate_preservation_detailed` 保真校验，但不自动驱动目标程序验证复现性。

## 3. 已发现 bug / 行为隐患登记（未修复，仅建档）

1. **SimdroidExporter 回写局限**（工具仓）：新增 Load/BC 不回写，仅保证 Material 与
   Analysis 修改回写（见该仓 SimdroidExporter.cpp 尾部注释）。
