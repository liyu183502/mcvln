# MC-VLN 模板库与世界生成

这个项目用 Minecraft Java 版 1.16.5 的原生结构生成导航实验地图。项目自带 554 个模板，包括 296 个原版结构和 258 个自定义结构。542 个可参与地图生成，另有 12 个内嵌道路组件留作路网专用。要生成第一张地图，可以直接使用内置模板库。

## 快速生成一张地图

依赖由主项目根目录的 `requirements.txt` 统一管理。离线生成使用 `nbtlib==2.0.4` 和 `numpy>=1.24,<2`。安装主项目依赖后，从仓库根目录进入 `mcvln/world_generation/` 运行以下命令。省略 `--output-dir` 时，地图写入仓库根目录下的 `dataset/.staging/maps/map_<seed>/`。

```shell
python -m generation generate --seed 42
python -m generation verify-map --map-dir ../../dataset/.staging/maps/map_42
```

这会生成一张有 60 栋主体建筑的广场街区地图。校验命令从磁盘重新读取地图，检查世界存档、体素数组和语义清单是否一致。生成下一张地图时，换一个种子或用 `--output-dir` 指定新目录。固定种子、模板库和生成参数可以复现同一布局。

| 在仓库根目录的 `dataset/.staging/maps/map_42/` 中 | 内容与用途 |
| --- | --- |
| `world/` | Minecraft 世界存档，包含 `level.dat` 和 `region/*.mca`。将这个目录交给游戏或模拟器加载。 |
| `voxels.npz` | 方块网格、原点和调色板。网格按 `(X, Y, Z)` 排列，供 `walkable_map` 扫描地面、脚部和头部空间。 |
| `manifest.json` | 出生点、世界边界、建筑位置与朝向、入口坐标和路网。`walkable_map` 读取导航高度与路面信息，`route_generation` 读取世界边界、建筑入口与道路拓扑。 |

## 从地图生成长路线

| 模块 | 输入 | 默认输出（采集前均相对地图目录） |
| --- | --- | --- |
| `world_generation` | 模板库、生成参数 | `world/`、`voxels.npz`、`manifest.json` |
| `walkable_map` | `voxels.npz`、`manifest.json` | `walkable_map.json` |
| `route_generation` | `walkable_map.json`、`manifest.json` | `routes/routes.json`（完整长路线）、`routes/generation_report.json`（生成报告） |
| `instruction` | `manifest.json`、`routes/routes.json` | `instructions/instructions.json`（英文导航指令） |
| `capture` | 地图元信息、体素、可通行地图、`world/`、路线和指令 | [数据集](../dataset/README.md)的 `dataset/index.jsonl`、共享世界、参考路线与采集结果 |

上面的示例地图位于仓库的 `dataset/.staging/maps/map_42/`。从**仓库根目录**运行以下命令，路线命令会在缺少 `walkable_map.json` 时先生成它，再采样完整长路线。

```shell
python -m mcvln.route_generation --map-dir dataset/.staging/maps/map_42 --num-routes 10 --seed 42
```

坐标约定见[可通行地图 README](../walkable_map/README.md)，路线字段和采样参数见[路线生成 README](../route_generation/README.md)。

## 模板库与世界生成怎样配合

```text
Minecraft 1.16.5 JAR
    ↓ mc_template build
mc_template/library/       可重复使用的模板库
    ↓ generation generate
../../dataset/.staging/maps/map_42/    本次生成的地图
```

| 目录 | 职责 |
| --- | --- |
| `mc_template/` | 提取结构 NBT，分析材料和入口，构建、筛选和校验模板库。模板相关测试在 `mc_template/tests/`。 |
| `mc_template/library/` | `structures/` 保存原始 NBT，`templates.json` 是完整索引，`worldgen_templates.json` 是候选索引，`metadata.json` 记录来源和统计。 |
| `generation/` | 从模板库挑选建筑、旋转并布局、铺设道路、导出和校验地图。地图相关测试在 `generation/tests/`。 |
| `utils/` | 两个模块共用的 NBT 解码、方块常量、默认路径和命令行辅助代码。 |

### 重建或更换模板库

以下模板命令均在 `mcvln/world_generation/` 目录运行。检查内置模板库是否完整，可以单独运行：

```shell
python -m mc_template verify
```

内置扩展库合并了 MC_Template 的自定义结构和原版库的全部 296 个生成候选。同步时请保留其中 85 个废弃建筑、13 个废弃传送门、8 个沉船和 6 个营地组件，确保 `structures/` 与三份 JSON 索引一同更新，再运行上面的校验。`worldgen_templates.json` 中的 `name_en` 和 `building_ref` 会传到地图清单，供指令生成使用。仅用 JAR 构建只会得到原版库，请使用单独的输出目录以保留内置扩展库。

如果要从自己的 Minecraft 1.16.5 JAR 重建模板库，可把 JAR 放到 `mc_template/assets/minecraft.jar`，或将下一条命令的 `--jar` 改为实际路径。以下示例把模板导出到新目录，并让地图生成器读取这份库。

```shell
python -m mc_template build --jar mc_template/assets/minecraft.jar --output ../../dataset/.staging/custom_library
python -m mc_template verify --output ../../dataset/.staging/custom_library
python -m generation generate --library ../../dataset/.staging/custom_library --output-dir ../../dataset/.staging/maps/custom_demo --seed 42
```

修改候选筛选规则后，可用 `python -m mc_template filter --output ../../dataset/.staging/custom_library` 从已有模板库重建候选索引。省略模板命令的 `--output` 或地图命令的 `--library` 时，两边都使用 `mc_template/library/`。

### 调整地图

内置库的常规配额优先选择普通模板。可以通过 `--quota '{"shipwreck":1,"windmill":1}'` 同时指定沉船和风车。选择 `--theme frontier_abandoned` 时，地图至少包含一栋废弃建筑。如果指定风格缺少废弃模板，或配额占满所有位置且与主题冲突，生成器会说明原因并停止。使用 `auto` 时会避开无法保证废弃建筑的组合。

原版建筑及装饰属于乡村（`rural`），`mcvln:` 建筑及街景属于城市（`urban`）。所有道路拓扑都支持混合布局。默认的 `--district-layout auto` 根据种子随机选择下列六种布局之一，同一种子可复现相同选择。也可以直接指定布局，例如 `--district-layout rural_north`。

| 分区方式 | 可选布局 |
| --- | --- |
| 东西 | `rural_west` 乡村在西，`rural_east` 乡村在东 |
| 南北 | `rural_north` 乡村在北，`rural_south` 乡村在南 |
| 中心与外围 | `rural_center` 乡村居中，`urban_center` 城市居中。以原点为中心，按 `max(abs(x), abs(z))` 划分方形区域 |

两区之间至少留出 7 格无建筑的空间，主干道保持连通。混合地图的中央广场为公共路口，原版村庄中心放在乡村区。只有一类主体建筑时，自动装饰也只从该区选取，显式配额仍优先。`manifest.json` 用每个实例的 `district` 标记所属区域，仅在混合地图中用 `world.district_layout` 记录实际布局。缺少该字段的旧地图仍可校验。

默认的 `--topology plaza_grid` 在中心广场四周布置街区，用方形外环连接四边。按主体建筑数 1–10、11–25、26–45、46–60 分别生成 1×1、2×2、3×3、4×4 街区。道路间距由模板占地估算，地块不足时同时扩大两个方向并重新排布。随机种子决定内部街道偏移、建筑选择和朝向。

要复现原来的长街布局，显式指定 `--topology plaza_hub`。仍可选 `crossroads`（十字街）、`multi_cluster`（多聚落）。`auto` 保留旧版抽样范围。用 `--building-count` 设置主体建筑数，范围为 1 到 60，装饰物单独计数。要让脚本读取生成结果，可添加 `--json-stdout` 获取包含各产物路径的 JSON 回执。完整参数见 `python -m generation generate --help`。

## 运行测试

```shell
python -m unittest discover -v
```

测试覆盖模板导出与校验、候选模板旋转、布局、存档与体素一致性，以及两个包的独立入口。完整原版 JAR 的解析测试会在 `mc_template/assets/minecraft.jar` 存在时运行。
