# NovaFEA 用户手册

NovaFEA 是一个现代、高性能的有限元分析引擎。本手册介绍可执行程序 `NovaFEA_app` 的命令行用法和三种运行模式。

**相关文档**：
- [JSON 格式参考](./json_format_reference.md) —— JSON 输入文件格式详细定义
- 交互式模型检查/编辑命令已迁至 **novafea-pre** 仓库（`novafea_pre`），其命令文档随该仓库维护

---

## 1. 概述

`NovaFEA_app` 支持两种运行模式，按优先级依次为：

| 优先级 | 模式 | 触发参数 | 适用场景 |
|:------:|------|----------|----------|
| 1 | 脚本模式 | `--script` / `-s <file>` | 模型准备流水线（import/save/export_abaqus/info/json_apply） |
| 2 | 批处理模式 | `--input-file` / `-i <file>` | 直接求解、解析输入文件并运行求解器 |

交互式模型编辑（TUI）、Simdroid 导入/删除/缩减/回写等命令已拆分至 novafea-pre 仓库，不在 `NovaFEA_app` 中。

若同时指定了 `--script` 和 `--input-file`，脚本模式优先执行。

---

## 2. 命令行参数

```
Usage: NovaFEA_app [options]
```

| 参数 | 简写 | 说明 |
|------|------|------|
| `--input-file` | `-i` | 指定输入文件（`.inp`、`.json`、`.jsonc`），进入批处理模式 |
| `--export` | `-e` | 导出预处理后的网格（`.json` 或 `.jsonc`） |
| `--output` | `-o` | 指定结果输出文件（`.vtk`） |
| `--output-file` | - | [已废弃] `--export` 的别名 |
| `--script` | `-s` | 指定脚本文件，进入脚本模式 |
| `--log-level` | `-l` | 设置日志级别（trace/debug/info/warn/error/critical） |
| `--log-directory` | `-d` | 设置日志文件路径 |
| `--help` | `-h` | 显示帮助信息 |

---

## 3. 批处理模式

直接解析输入文件并运行求解器，适合自动化计算流程。

### 用法

```bash
NovaFEA_app -i case/model.jsonc -e case/output.jsonc -o case/result.vtk
```

### 直接求解 INP

```powershell
NovaFEA_app -i case/model.inp
NovaFEA_app -i case/model.inp -o result.vtk --output-csv result
```

第一条命令对支持的静力和固定步长显式模型直接求解，在输入文件旁写入或覆盖 `case/model.vtk`。第二条命令指定 VTK 路径并同时写 CSV。单独指定 `--output-csv` 或 `--export` 时不额外生成默认 VTK。`--explain` 只检查模型。模态分析沿用 `--output-csv` 频率输出。

在 ParaView 中打开终态 VTK。网格已包含位移，按实际变形查看时无需再次使用 Warp By Vector。直接 INP 求解默认写出下列场，暂不按 INP 的输出变量列表筛选。

| 位置 | 字段 |
|---|---|
| 节点 | `Displacement`（U），显式动力学另有 `Velocity`（V）、`Acceleration`（A） |
| 单元 | 应力 `S11` 等六分量、`VonMises`、小应变 `E11` 等或对数应变 `LE11` 等六分量、体积 `EVOL` |
| 多积分点单元 | 应力、应变及 Mises 另有 `_IP1` 等后缀。无后缀的应力和应变取积分点算术平均，单元 Mises 由平均应力计算。混合网格中超出本单元积分点数的列沿用单元值 |

显式 INP 需使用 `*DYNAMIC, EXPLICIT, DIRECT USER CONTROL` 并给出固定步长和总时长，且仅支持小应变 `NLGEOM=NO`；声明 `NLGEOM=YES` 尚未实现非线性显式算子，会在准备阶段拒绝。请检查日志中的未应用选项，例如 `*BULK VISCOSITY`。默认终态输出不启用逐增量帧。

### 执行流程

1. 根据文件扩展名自动选择解析器：
   - `.json` / `.jsonc` → `JsonParser`
   - `.inp` → `AbaqusParser`
2. 解析后进入**分析准备**：为每个单元绑定单元公式，并按分析所需能力检查材料与组合。不支持的输入（未实现的关键字、载荷、单元公式或分析/材料组合）会在此阶段带对象与来源拒绝，返回非零退出码，不进行装配、求解或结果导出。
3. 准备通过后按分析类型调用求解器：
   - `explicit` → 显式求解器
   - `static`（`nlgeom` 未开启）→ 线性静力求解器
   - `static`（`nlgeom` 开启）→ 非线性静力求解器（Newton + 增量/cutback）
   - `modal` → 模态（`*FREQUENCY`）求解器
4. 若指定了 `--export`，将网格导出为 `.json` 或 `.jsonc`
5. 若指定了 `--output`，将结果导出为 `.vtk`

### 支持的单元公式

| 公式 | 拓扑 | 线性静力 | 非线性静力 | 模态 | 显式 |
|------|------|----------|------------|------|------|
| `C3D8` | Hex8 | ✔ | ✔（线弹性） | ✔ | 质量 ✔ / 内力 ✘ |
| `C3D8I` | Hex8 | ✔（不相容模式，13 个内部自由度） | ✔（线弹性；不相容模式在试算构形上逐次求值凝聚） | ✔（Hex8 集中质量） | ✘ |
| `C3D8R` | Hex8 | ✔ | ✔（线弹性、ReducedPolynomial） | ✔ | ✔ |
| `C3D4` | Tetra4 | ✔ | ✔（线弹性） | ✔ | ✔ |
| `C3D10` | Tetra10 | ✔ | ✔（线弹性；4 高斯点 HW 中点增量，FD 切线） | ✘（无集中质量） | ✘ |
| `C3D20` | Hexa20 | ✔ | ✔（线弹性；27 高斯点 HW 中点增量，解析空间切线） | ✘（无集中质量） | ✘ |

已识别但没有内核的公式（`C3D8H`、`C3D10M/H/I`、`C3D20R/H`、`C3D6(R)`、壳/梁类型）会在准备阶段被明确拒绝，不会被近似成相邻公式求解。Abaqus 输入中的 `*DLOAD` 等会改变物理含义但尚未实现的载荷同样被拒绝；`*CONTROLS`、`*BULK VISCOSITY`、非 EAS 沙漏模式等会记录「已识别但未生效」警告后继续。

### 支持的输入格式

| 格式 | 扩展名 | 说明 |
|------|--------|------|
| JSON | `.json` / `.jsonc` | 推荐格式，支持注释 |
| Abaqus | `.inp` | 解析 `*NODE`、`*ELEMENT`、`*SOLID SECTION`、`*STEP`、`*STATIC` 等已支持关键字 |

> JSON 输入文件的完整语法（材料、属性、网格、集合、曲线、载荷、边界条件、分析设置、输出请求等各字段的详细定义）请参考 [JSON 格式参考](./json_format_reference.md)。

---

## 4. 脚本模式（Script Mode）

脚本模式从文件中逐行读取命令并执行，适合批量操作、回归测试和操作流程文档化。

### 用法

```bash
NovaFEA_app --script <脚本文件路径>
# 或简写
NovaFEA_app -s <脚本文件路径>
```

### 脚本语法

- **每行一条命令**，与交互模式输入格式完全一致
- **空行**自动跳过
- **注释行**：以 `#` 开头的行（允许前导空白）会被跳过
- 遇到 `quit` 或 `exit` 命令时停止执行（`session.is_running` 置为 `false`）
- 到达文件末尾时自然结束

### 脚本示例

```
# basic_mesh_workflow.nova
# 基本网格操作流程示例

# 1. 导入 Abaqus 模型
import test/cases/abaqus_T01.inp
info

# 2. 添加节点和单元
node_add 10.0 20.0 30.0
elem_add 304 1 2 3 9

# 3. 集合操作
list_sets
set_addnode myset 1 2 9
set_info myset

# 4. 修改材料参数
set_material 1 LinearElastic E 210000
set_material 1 LinearElastic nu 0.30

# 5. 导出结果
export_abaqus output/basic_mesh_out.inp
quit
```

运行：

```bash
NovaFEA_app -s basic_mesh_workflow.nova
```

### 脚本模式特性

- **日志可见**：每条命令执行前会打印 `[script:行号]> 命令内容`，便于定位
- **正常退出**：`quit` / `exit` 或文件末尾都会正常退出
- **命令集**：`NovaFEA_app` 脚本模式支持模型准备命令：`import` / `save` / `export_abaqus` / `json_apply` / `info` / `quit`；模型编辑命令见 novafea-pre 仓库

### 脚本模式用于回归测试

脚本模式天然适合端到端回归测试。典型流程：

1. 编写 `.nova` 脚本描述操作序列
2. 脚本末尾用 `export_abaqus` / `save` 导出结果文件
3. 将导出文件与 golden 参考文件对比

```
# regression_test.nova
import test/cases/abaqus_T01.inp
node_add 10.0 20.0 30.0
elem_delete 5
export_abaqus test/output/regression_out.inp
```

```bash
NovaFEA_app -s regression_test.nova
diff test/output/regression_out.inp test/golden/regression_out.inp
```

---

## 5. 交互模式（已迁出）

交互式模型编辑（FTXUI 终端界面）与 Simdroid 模型工作流命令已拆分至 **novafea-pre** 仓库。`NovaFEA_app` 不带参数启动时仅打印帮助信息。

---

## 6. 命令速查

`NovaFEA_app` 脚本模式支持的命令：

| 分类 | 命令 |
|------|------|
| 网格导入 | `import`（.json/.jsonc/.inp） |
| 网格导出 | `save`、`export_abaqus` |
| 片段合并 | `json_apply` |
| 信息 | `info` |
| 其他 | `quit` / `exit` |

以下命令已迁至 novafea-pre 仓库：`import_simdroid`、`export_simdroid`、`list_parts`、`delete_part`、`graph`、`remesh_plan`、`remesh_generate`、`validate_constraints`、`list_constraint_warnings`、节点/单元/集合编辑、`set_material`、`set_section`、`panel`、`build_topology`、`list_bodies`、`show_body`。

---

## 7. 日志配置

NovaFEA 使用 `spdlog` 同时输出日志到文件和控制台。

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `--log-level` | `info` | 日志级别：trace/debug/info/warn/error/critical |
| `--log-directory` | `logs/NovaFEA.log` | 日志文件路径 |

日志格式：`[YYYY-MM-DD HH:MM:SS.mmm] [LEVEL] message`

---

## 8. 典型使用场景

### 场景 1：求解有限元算例

```bash
NovaFEA_app -i case/beam_analysis.jsonc -o result/beam.vtk
```

### 场景 2：网格格式转换

```bash
NovaFEA_app -i case/model.inp -e case/model.jsonc
```

### 场景 3：批量修改并导出（脚本模式）

```bash
NovaFEA_app -s scripts/modify_and_export.nova
```

### 场景 4：交互式探索

```bash
NovaFEA_app
NovaFEA> import case/model.jsonc
NovaFEA> info
NovaFEA> panel node 1
NovaFEA> quit
```
