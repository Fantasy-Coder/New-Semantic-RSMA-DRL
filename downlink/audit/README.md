# 两轮训练集诊断（独立于正式评测）

在项目根目录依次运行 python -B -m downlink.audit_motion、python -B -m downlink.audit_radio、python -B -m downlink.audit_packets、python -B -m downlink.audit_summary。依赖现有 tmp_ppo_train、原始元数据和标注。仅选择 train 数据，归档读取器统计整个标注文件的实例条数以排除断链，仅提取所选训练帧。15/26/39 拟合，剩余 21 个训练场景各 5 帧。无 PPO 更新。旧缓存 26/10/4 无目标且坐标沿用前车，本次在内存纠正，仅涉及拟合集。

requests.json 每车 records 各列为帧内目标号、表示等级、含一次 48 bit 头的比特、相关性、观测桶、预测加权增益。理想关联和跟踪，历史相邻帧标注中心差分，2 s 匀速最近距离 d，权重 max(0,1-d/30)，30 m 对齐评价范围。非实测驾驶需求。车端点数边界 1/3/5/10/20/50，按 ID 16+分桶 4 bit 估计反馈，假设已有目标目录，不含目录或上行链路。无预算取最高正加权预测增益，相同 ID 同一表示去重。权重非零时不改变单目标最优等级，仅改变跨目标顺序。最终感知评价仍为全环 IoU。

physical.json 首槽饱和独立业务，good/expected 顺序 Common、SDMA、Switch、RSMA。公共消息只计一次并要求全员成功，私有流逐车检查 SIC。不含包头。沿用原 Rician 单槽边缘分布，估计误差参数 e 下复高斯条件均值及每元素条件方差 g²e/(1+4e)，24 次条件抽样，按每流经验低十分位（lower）定速，公共取最小，按样本期望成功比特选择动作。稳健 RZF 在原正则项上加所选用户条件方差之和，属于近似方案。普通 RZF 使用原始估计，两者共用条件抽样速率预测。每个子集连续功率单纯形局部搜索，有限步长收缩，非全局最优。

packets.jsonl 第二轮每隙增加沿混合功率方向的对数私有比例连续区间搜索（14 次收缩，保留原候选）。先用独立吞吐精化每个起点，再用原有贪心装包在这些候选中选感知动作，未直接连续优化 IoU。公共消息可复用，逐车 SIC，按实际使用大小判定成功。noFeedback 为同一 RSMA 去掉点数。按车、槽、帧、场景逐层平均，配对 t 区间仅作探索性描述，未作多重比较校正。每快照仅一条实际信道轨迹，不能将 5 槽当成 5 次独立试验。

## 链路预算复核

运行 python -B -m downlink.audit_budget。输出 budget.json 和控制台摘要 budget.txt。首槽独立饱和消息，err=0.02，105 个快照，未训练 PPO。bits 依次为 Common、SDMA、Switch、RSMA。以 21 个场景的帧均配对差构造探索性 t 区间。每个快照一次实际信道实现，三种残余功率系数分别重优化。Switch、SDMA 本批均值一致。联合成功指同槽公私均有实际成功比特。

参考 [TR 37.885 表 6.1.1-1](https://atisorg.s3.amazonaws.com/archive/3gpp-documents/Rel15/ATIS.3GPP.37.885.V1530.pdf) 与 [TR 38.901 表 7.4.1-1、7.4.2-1](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.02.00_60/tr_138901v190200p.pdf)。统一 NF 9 dB。按标称带宽均匀 PSD 分摊 180 kHz，未扣保护带。scaledLOS 为 5.9 GHz、126 mW/10 MHz、原 LOS 不变；scaledMix 同预算加 UMi 概率遮挡和阴影；microMix 为 4 GHz、24 dBm/20 MHz 的微站参考，20 MHz 作为功率分摊分母是本研究假设。非完整 3GPP 系统级仿真。混合场景采用 10/1.5 m 天线高度，路径损耗距离下限 10 m，6 条短距链路触及下限；LOS/NLOS 阴影标准差 4/7.82 dB。LOS 莱斯 K=4、NLOS 瑞利、已知大尺度增益、独立快照遮挡与阴影、无邻区干扰和理想同步均为简化。未采用实际建筑遮挡。不得按优胜幅度选择主场景。
