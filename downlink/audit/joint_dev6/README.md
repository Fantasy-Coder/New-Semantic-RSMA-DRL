# 联合消融复现

从项目根目录运行。原始依赖为 downlink/joint_ablation_p1.py、joint_ablation_p1_fix.py、audit/joint_ablation_p1 下三份 demo 与三份 seed 0 末轮权重、audit/joint_ablation_p1_fix 下的摘要和第一轮轨迹、dev6 清单及原始缓存和权重。保留这些路径。运行环境与阶段一相同。

    python -B -m downlink.joint_dev6 switch
    python -B -m downlink.joint_dev6 sdma
    python -B -m downlink.joint_dev6 full_lvl4
    python -B -m downlink.joint_dev6 eval
    python -B -m downlink.joint_dev6_report

训练按已完成种子断点跳过，评估按已完成轮次及种子跳过，统计文件独占写入。全新复现实验请在独立副本保留 PLAN.md 和 README.md，使用空的结果目录。勿覆盖现有结果。

三组训练本次并发执行，全部退出后才启动串行计时。原始 round 文件每个包含 4 组各 105 帧，metrics 为快照指标，slots 为逐槽轨迹。第 0 轮计算感知与交付，后两轮检查一致性。对账时将每个种子对应的 dev6 记录重映射至阶段一接口的种子键 0，权重按实际种子加载。完整方案和 Switch 的差异包含 M 模式及其专有的两点功率细化、匹配训练差异。该比较不隔离 PPO 本身。
