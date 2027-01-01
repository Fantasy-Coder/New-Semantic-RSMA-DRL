# 下行仿真源码导航

先读[建模与实验总记录](../THESIS_MODEL_RESULTS_CN.md)。结果保留在 [audit](audit/)，下表按论文问题定位入口。只查结论时直接读报告，避免重跑留出集或覆盖旧数据。

|问题|源码|报告|
|---|---|---|
|分级语义、传统多址与数学求解|[统一评价](03_experiments/unified_final37.py)|[统一主表](audit/unified_final37/report.txt)|
|独立训练的语义、Switch 与 SDMA 消融|[修正评估](03_experiments/joint_ablation_p1_fix.py)、[冻结权重](03_experiments/joint37.py)|[联合消融](audit/joint37/report.md)|
|学习型 RSMA、OMA、NOMA、SDMA|[动作头](03_experiments/main_access.py)、[评价](03_experiments/main_access_eval.py)|[多址对比](audit/main_access/report.md)|
|BC 与 PPO 各做什么|[BC](02_learning/bc_hppo.py)、[配对 PPO](02_learning/watch12.py)、[权重入口](03_experiments/dev6.py)|[求解器对照](audit/unified_final37/report.txt)|
|有限码长和截止保护|[短包计算](04_reliability/fbl_reval_dev.py)、[接收账本](04_reliability/urllc_joint_dev6.py)|[留出集确认](audit/urllc_joint_confirm37/report.md)|
|10 ms 预算与 ACK|[策略](04_reliability/two_stage_dev.py)、[离线分析](04_reliability/urllc_region_dev.py)|[条件可行域](audit/urllc_region_dev/report.md)|

## 目录

- [01_model](01_model/)　语义、信道、装包、效用和数学搜索。正式轨迹从 [step2a](01_model/step2a.py) 连接 [块衰落](01_model/stage2_joint_eval.py) 与 [接收账本](01_model/stage3_step1_fixed.py)。
- [02_learning](02_learning/)　策略、训练、候选生成与功率细化。历史编号沿用权重引用。
- [03_experiments](03_experiments/)　主实验、联合消融和报告生成。
- [04_reliability](04_reliability/)　关键业务、有限码长和 ACK 分析。
- [05_runtime](05_runtime/)　计时、加速和等价审计。
- [06_checks](06_checks/)　通信链路和一致性检查。
- [90_history](90_history/)　探索脚本，不能替代正式结果。旧 ppo_loss_decomp 未设置冻结物理上下文，overload_mt_probe 使用旧信道，均不可引用为主表。
- 顶层保留包入口、数据访问与索引、原始无线内核及旧评价入口，兼容原路径。

## 运行与复核

在项目根目录运行，保持原命令格式，例如 python -B -m downlink.dev6。它是实验入口，已有结果时不要直接执行。目录由 [包入口](__init__.py) 显式注册为同一包的模块搜索路径。使用 from downlink import dev6，不要直接运行子目录文件，也不要把目录名加到模块名。不同目录不能重名。旧报告中的源码路径指冻结时的位置，按文件名查找即可。

只读检查用 python -B -m downlink.verify_layout，检查源码解析、模块发现、冻结权重和主文档链接。加 --replay-dev 可对照种子 0 的 105 个开发快照，不重训、不写实验结果。需要本地依赖和外部缓存。

**不得清理的历史依赖**　[audit/joint_ablation_p1](audit/joint_ablation_p1/) 中的三套教师示范和种子 0 权重仍被正式实验引用。该目录的早期评分不可用，请引用 [修正结果](audit/joint_ablation_p1_fix/report.md)。watch01、watch03、watch04、watch12、watch13、watch26 等目录仍提供划分、训练记录或权重。
