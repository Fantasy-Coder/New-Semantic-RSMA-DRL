# 面向 RSMA-V2X 网络的语义通信策略研究

**当前可回溯版本 [rsma-unified37-qos-v1](CHECKPOINT_UNIFIED37.md)**，位于 `explore/urllc-qos`。已完成 37 个算法留出场景的统一复核、六种子求解器评估和开发集专项审计。恢复命令、结果索引、限制及后续研究入口见快照记录。

单台路侧单元向多车下发目标框或凸包。NoFB-Rel 不要求车端额外反馈回波点数。研究驾驶相关感知效用、RSMA 公私流调度、学习辅助的快速求解和截止期内关键记录交付。当前未证明 PPO 独立增益或端到端 URLLC 达标。

- [主要结果与场景配对区间](downlink/audit/unified_final37/report.txt)
- [权重、输入缓存散列及环境](downlink/audit/dev6/manifest.json)
- [开发集数学与计算耗时诊断](downlink/audit/math_and_latency_audit_dev/report.txt)

## 早期方案与数据准备

以下保留项目演进记录。早期 D1 的模型与训练状态不适用于当前快照。

- [研究方案与计算预算](downlink/REVIEW.md)
- [系统模型与求解方法](downlink/MODEL.md)
- [源码说明与数据准备](downlink/README.md)
- [数据校验记录](downlink/integrity.json)

本地数据和第三方参考源码放在 `external/`。CPU 环境位于 `envs/rsma_sem/`。两者均不纳入版本控制。
