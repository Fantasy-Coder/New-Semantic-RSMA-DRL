# 37 个封存算法留出场景一次性盲测计划（holdout37）

- **数据范围**：`downlink/audit/watch04/plan.json` 中 `order[15:]` 全部 **37 个此前未触碰的算法留出场景**（× 5 帧 `{10,30,50,70,90}` = **185 个快照**）。严格断言与 `train`、`dev`（21 场景）、`watch04`（5 场景）、`watch05`（10 场景）无任何重叠。
- **严谨声明**：这 37 个场景为**算法留出集**（不参与 `solver-dev6-v1` 及 `qos` 规则的参数选择与训练）；因早期脚本曾广泛扫描 `train` 集第 50 帧，论文中不得将其夸大为“全项目绝对未见盲测”。
- **冻结权重**：逐文件校验 `dev6/manifest.json` 的 SHA-256（`bc0..5`、`pair_v2 0..5`），零重训、零调参、零改冻结源码。
- **对比方法**：`Common`、`RSMA`（数学搜索）、`heur95_K5r`、`bc_K5r`（6 种子）、`pair_v2_K2r`（6 种子）、`pair_v2_K5r`（6 种子）。
- **对比装包**：`orig`（主线 `solver-dev6-v1`）与 `slack1_override`（探索分支末槽关键框保底规则）。
- **预设统计检验（37 场景配对）**：
  1. `pair_v2_K5r` 相对 `Common`、`heur95_K5r`、`RSMA`、`bc_K5r` 的驾驶效用差（95% t-CI + 双侧符号检验 + Wilcoxon）及相对 `RSMA` 的整体/五车 P50 加速比。
  2. 各方法 `slack1_override - orig` 的驾驶效用、全局/近场 IoU、双流%/私有%、需求加权与场景等权 `s5% / carAll5%`、零回波交付率及未完成归因。
- **运行命令**：`python -B -m downlink.holdout37_final`
- **纪律**：本轮运行结束后不基于 37 场景回头调参或重训。
