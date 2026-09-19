# 仓库拆分后续事项（与拆分必需项分离，均不在拆分范围内执行）

拆分（tag `pre-simdroid-tool-split` → simdroid-tool 仓库初始化）已完成的必需项不再重复记录。
以下事项按计划明确推迟，执行前需单独评估。

## 1. INP 批处理入口完善

- 现状：`main_novafea.cpp` 批处理白名单仅 `.xfem/.json/.jsonc`，`.inp` 被拒绝；
  而 `AbaqusParser` 已完整写入 `AnalysisType/analysis_entity`，具备驱动求解的数据条件。
- 待办：批处理白名单与分派加入 `.inp → AbaqusParser`，并明确记录 INP 支持的关键字范围
  （当前支持：`*NODE, *ELEMENT, *NSET, *ELSET, *MATERIAL(+*DENSITY,*ELASTIC), *SOLID SECTION,
  *AMPLITUDE, *STEP(+*DYNAMIC,*BOUNDARY,*CLOAD), *END STEP`，见 `AbaqusParser.h`）。

## 2. 组件语义修正

- `Component::SimdroidPart`（`data_center/components/simdroid_components.h`）名称仍带 Simdroid，
  但求解端与 Abaqus/JSON parser 都在用。求解链已在 Phase 1 中性化（仅经
  `TopologyData::element_uid_to_material_map` 单跳取材料），后续可将其拆解为中性
  Part / MaterialBinding 组件。
- JsonParser 派生 Part 的 `"Part_pid_*"` 前缀识别机制（`JsonParser.cpp` 销毁逻辑）需重审。

## 3. 自动 bug 缩减增强（Simdroid 工具仓）

- 自动二分缩减 + 自动运行目标程序判断 bug 是否复现。当前 remesh 按压缩比均匀抽稀，
  已有 `validate_preservation_detailed` 保真校验，但不自动驱动目标程序验证复现性。

## 4. 淘汰候选（需先查实使用情况，勿凭感觉删除）

| 候选 | 现状 |
| --- | --- |
| `.xfem` 格式（parser_base/FemParser、exporter_base/FemExporter、mesh/node_/element_/set_parser+exporter） | 无测试矩阵引用；FemExporter 名义 .xfem 实际委托 JsonExporter 输出 JSON（名实不符） |
| `data_center/mesh.h` | `struct Mesh` 零引用孤儿文件 |
| `Component::OriginalID` | 已标注 Deprecated；parser_abaqus/json/simdroid 与 TopologySystems 仍在写入，淘汰前需先清写入端 |
| `Component::CurveRef` | 已标注 Deprecated，零有效使用 |

## 5. 已发现 bug / 行为隐患登记（未修复，仅建档）

1. **显式求解依赖预置 TopologyData**：`main0_explicit` 不调用 `extract_topology`，
   若 ctx 中无 TopologyData，C3D8Mass/C3D8RInternalForce 会 warn 后静默 skip，
   "程序退出成功"不代表求解正确。
2. **`build_scripts/build.sh` 滞后**：缺 gcc 参数分支，vcpkg 检查路径为占位符。
3. **SimdroidExporter 回写局限**（工具仓）：新增 Load/BC 不回写，仅保证 Material 与
   Analysis 修改回写（见该仓 SimdroidExporter.cpp 尾部注释）。
4. **分析实体语义**：`analysis_component.h` 中 `Component::AnalysisID` 与全局
   `using AnalysisID = int` 同名不同义，易混淆。
