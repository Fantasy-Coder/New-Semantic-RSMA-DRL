# 六种子联合消融留档

本地 Git 标签 `joint-dev6-v1`，分支 `probe/urllc-headroom`。本次记录仅涵盖开发集的 orig 版本，未对 37 场景运行联合消融。原有 `solver-dev6-v1` 和 `rsma-unified37-qos-v1` 继续单独保存。

## 检索与恢复

- [正式结果](downlink/audit/joint_dev6/report.md) · [事先判据](downlink/audit/joint_dev6/PLAN.md) · [复现说明](downlink/audit/joint_dev6/README.md) · [场景、种子及分轮统计](downlink/audit/joint_dev6/summary.json)
- [权重 SHA-256](downlink/audit/joint_dev6/manifest.json) 覆盖 24 个部署网络。完整方案沿用 [dev6 清单](downlink/audit/dev6/manifest.json) 内 watch12、watch13 和 watch26 的六份 pair 权重。三组消融的教师及种子 0 在 joint_ablation_p1，种子 1–5 在 joint_dev6，含 BC 与配对 PPO 权重、训练日志。不要使用旧单种子点集分数，原因见[修复记录](downlink/audit/joint_ablation_p1_fix/report.md)。
- 18 个 round*_seed*.json.gz 保存三轮交错测量。每轮 12,600 条，第一轮用于性能统计，三轮合并用于活跃槽计时。不能按 37,800 个独立观测推断显著性。分析单位为 21 个场景。
- 用 `git show joint-dev6-v1:downlink/audit/joint_dev6/report.md` 查阅结果。用 `git worktree add --detach ../joint-dev6-recovery joint-dev6-v1` 恢复到新目录。只读已有结果不需要数据集。重新训练和回放需要外部 V2X-Sim 数据与缓存，Git 不含 external 目录。归档时 tmp_2b_groups 的 SHA-256 为 `6a06ce8f0f2f3e24cd5a07889707e1d5f6ef9c3c853d9d58016679b272b6a46b`。

## 结论与范围

相对独立训练 Switch，完整方案的五槽平均驾驶效用乘 100 后高 0.08596，场景配对 95% t 区间 [0.04808, 0.12385]，17 胜 4 负，六个种子均值差均为正。近场 IoU 高 0.21390 个百分点。活跃槽 P50 从 1.869 到 2.111 ms，P95 从 4.295 到 4.632 ms。关键交付率场景差的区间跨零。此处比较部署方案整体，包含混合流专属细化及各自训练差异，不能归因于 PPO 单独贡献或外推为硬实时保证。
