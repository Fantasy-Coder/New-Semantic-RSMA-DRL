# 固定配置 PPO 核验

在项目根目录按顺序执行以下命令。训练命令会覆盖已有权重。仅加载自己生成的本地缓存。

```powershell
python -B -m downlink.ppo_data
python -B -m downlink.fast
python -B -m downlink.tiny_ppo 0
python -B -m downlink.tiny_ppo 1
python -B -m downlink.tiny_ppo 2
python -B -m downlink.compare_ppo
```

沿用 ../evaluation.md 的数据处理。缓存存入 external/v2x-sim/tmp_ppo_*。A 和 F 与原 CSV 共 1000 行非计时数值误差低于 1e-12。共享已冻结的 ExtraTrees 和装包器。训练 24 个 train 场景，每场景 5 帧，随机信道，两种误差交替。全部 val 场景每 4 轮确定性验证。选中轮次依次 24、32、28。test 只作比较。Common 是发现广播占比高后追加的诊断，未重训。最终统一串行重测，单线程，按快照轮换运行顺序。

Actor 和 Critic 各两层 64 单元 Tanh。425 个动作联合编码用户子集、公共功率与私有倾斜。不可用用户掩码，若装包失败尝试一次纯公共流，fallback 计入耗时。奖励是逐隙车辆平均 IoU，五步无折扣回报。每种子 32×64 回合，Adam 0.001，裁剪 0.2，熵系数 0.01，每批 4 次更新遍历。未改奖励或按测试成绩选种子。

test.csv 的 A/F/Common/P0–P2 分别为向量化 RSMA、Switch、纯公共流、三次训练。summary.json 的 iou 单位为百分数，CSV 为小数。active_ms、all_ms、first_ms 为活跃、全部、首时隙 P50/P95。common 按私有发送量为零的发射时隙计。统计包含首隙编码及预测、策略、波束、容量、装包，不含检测与物理传播。首隙及高分位超过 1 ms，结果没有把计算时间扣入空口预算。
