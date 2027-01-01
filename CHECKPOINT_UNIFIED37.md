# RSMA 下行协同感知实验快照 · rsma-unified37-qos-v1

**恢复锚点为附注标签 `rsma-unified37-qos-v1`。** 分支 `explore/urllc-qos` 可继续演进。主线 `main` 的 `solver-dev6-v1`（`0ee977a`）仅冻结开发集求解器。统一复核提交为 `a2c88ac`，开发集审计为 `b2f3b9d`。本次归档补入运行日志和索引，未改算法、训练或重新评分。

## 如何找回

在仓库根目录查看标签、读取原始报告，或按需另建一个只读用途的独立工作树。最后一行要求目标路径尚不存在。

```powershell
git show --no-patch rsma-unified37-qos-v1
git show rsma-unified37-qos-v1:downlink/audit/unified_final37/report.txt
git worktree add --detach ../rsma-unified37-review rsma-unified37-qos-v1
```

同机离线备份路径为 `backups/rsma-unified37-qos-v1.bundle`，独立于 Git 跟踪的文件。若原仓库不可用，在备份目录执行以下两行恢复到新目录。

```powershell
git clone --branch explore/urllc-qos ./rsma-unified37-qos-v1.bundle ../rsma-recovered
git -C ../rsma-recovered rev-parse 'rsma-unified37-qos-v1^{commit}'
```

仓库及 bundle 包含代码、已跟踪历史、12 份本轮权重和结果。二者均不含外部数据、环境、私人对话和交接压缩包。同盘备份不能防硬盘故障。归档时未配置远程地址。

## 证据索引

| 内容 | 应读取的文件 |
|---|---|
| 统一结果、配对差、分种子结果 | [主报告](downlink/audit/unified_final37/report.txt) · [运行日志（UTF-16）](downlink/audit/unified_final37/run.log) · [汇总](downlink/audit/unified_final37/summary.json) |
| 37 场景原始数据 | [接入与语义逐快照记录](downlink/audit/unified_final37/part_ab_records.json) · [求解器及 QoS 逐快照、逐种子记录](downlink/audit/unified_final37/part_c_records.json) |
| 评估和训练边界 | [统一入口](downlink/03_experiments/unified_final37.py) · [场景顺序](downlink/audit/watch04/plan.json) · [开发冻结说明](downlink/audit/dev6/FREEZE.md) · [模型与输入 SHA-256](downlink/audit/dev6/manifest.json) |
| 目标及调度逻辑 | [效用实现](downlink/01_model/driving_objective.py) · [关键需求](downlink/04_reliability/qos_screen.py) · [末槽选择与执行](downlink/04_reliability/qos_lexico_dev.py) · [功率细化](downlink/02_learning/alpha_local.py) |
| 开发集专审 | [代码](downlink/06_checks/math_and_latency_audit_dev.py) · [报告](downlink/audit/math_and_latency_audit_dev/report.txt) · [原始统计](downlink/audit/math_and_latency_audit_dev/summary.json) |

仅查结果无须恢复运行环境。归档时已逐一校验 manifest 中 12 份权重的工作区和 Git 内容，以及 2 份本地输入缓存。完整重放还需要 `external/v2x-sim/` 下的 V2X-Sim 原始数据、索引、分片、帧表、标注与缓存，以及匹配依赖。入口为 `python -B -m downlink.unified_final37`，已有报告时会拒绝覆盖。若需重放，请在独立副本中改用空输出目录，保存原报告。不得把早期含 legacy8 的补表、旧版 slack1_override 与此表拼接。

## 研究设置与主要结果

采用 V2X-Sim 已关联目标，单站四天线，2–5 车，microMix、4 GHz、20 MHz 系统带宽，180 kHz 资源块约 2.261 mW，NF 9 dB，信道估计误差参数 0.02，SIC 残余比例 10⁻⁴。每个快照五个 1 ms 时隙，真实信道块内固定。NoFB-Rel 使用原六维预测特征和驾驶相关性，无额外点数反馈。框净载荷 96 bit，每片头部 48 bit。数学搜索使用有限候选，legacy8=False。K5 含 Common，混合候选初选胜出时额外试探公私功率赔率 ×0.5 和 ×2。

37 个场景取自 order[15:]，每场景用第 10、30、50、70、90 帧，共 185 个快照。此前已查看这些场景，统一运行属于确认性复核。场景为配对推断单位，六个训练种子重复评估同一批快照。A、B 用数学搜索，C 单独比较求解器与截止期保护，不将三项差值相加。

- A 组中 RSMA 相对 Switch 全环 IoU 提升 0.1774 个百分点，95% 区间 [0.0705, 0.2844]。近场提升 0.1868 个百分点。相对 SDMA 的 2.5032 个百分点还包含公共复用收益。
- B 组中分级方案相对量化二维点集差分压缩基线的全环、近场 IoU 分别提高 4.3198、2.2116 个百分点。加入驾驶相关性相对 NoFB-NoRel 使全环下降 0.5139 个百分点、近场提高 0.5075 个百分点。
- C 组 orig 下，pair_v2_K5r 的驾驶效用乘 100 为 4.9923。相对强启发式为 +0.0423 [0.0108, 0.0739]，相对数学搜索为 +0.0111 [−0.0126, 0.0347]，相对纯 BC 为 +0.0123 [−0.0001, 0.0248]。均为场景配对均差及 95% 区间。末两项未证实优越性，亦未做等效检验。活跃决策 P50 由 21.48 降至 3.15 ms，五车由 224.42 降至 3.41 ms。加速按各自 P50 之比计算，强启发式 P50 更低，为 1.52 ms。
- C 组 pair_v2_K5r 加 lexico_s5 后，驾驶效用乘 100 为 4.9914，全环与近场 IoU 为 56.197% 与 59.008%。5,550 槽中有 2,330 槽双发、2,274 槽双收，私有有效交付占 22.78%。双收仅要求各流有接收。活跃计算 P50/P95 为 3.18/5.93 ms。
- 关键需求定义为车距 3–30 m、未来 2 秒匀速外推最近距离不超过 15 m 的车–目标对。末槽保护下，五槽内完成 13,420/13,452（99.76%），orig 为 13,045/13,452（96.97%）。有需求的车次全收 3,362/3,390（99.17%），orig 为 3,022/3,390（89.14%）。场景等权配对提升分别为 2.5597、9.0106 个百分点。32 次未完成含未排期 3、丢失 24、框未完 1、凸包未完 4。六次复用同一场景不构成独立可靠性试验。

## 后续研究的分界

1. 学习求解器使用 BC 预热和配对 PPO 微调，最终由确定性物理及装包内核择优。加速归于整体框架。纯 PPO 独立优势和从零训练成功均未确立。
2. 末槽先按预计完成的关键框数选候选，局部细化按效用和进度提案，再检查关键框数不减少。开发集 202 次比较仅核对三项评分。凸包检查在细化前，专项计时包含两次细化的审计开销。正文应按实际执行逻辑描述，性能数字引用统一评估。
3. 五槽交付率未含完整计算和协议时延。现有容量中断模型未标定短包误块率。不能宣称达到 URLLC。若要求新增 DRL 与可靠低时延验证，另开分支，先在开发集查实际截止期可行性和在线决策余量。保留当前协议，不用这 37 场景选参。
