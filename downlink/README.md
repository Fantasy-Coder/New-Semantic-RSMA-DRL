> 此页记录早期 D1。当前代码版本、统一实验与恢复说明见 [37 场景快照](../CHECKPOINT_UNIFIED37.md)。

# D1　单路侧下行的任务导向语义通信

**阶段为数据准备、数学建模与接口定义。** 暂无新实验结果、训练好的权重或可直接启动的训练流水线。旧版 DeepSC 的任何数字均不能作为 D1 的证据。旧工作目录和论文的独立副本在 [final1](../../final1) 中，实际位置为 `E:\Graduation_project\final1`。

建议先读[方案评估与复刻边界](REVIEW.md)，再读[数学模型与动作定义](MODEL.md)。前者列出了三个足以否定方案的强对照、文献与本地硬件预算。后者定义传输内容、接收者、目标函数、信道与各智能体能看到的信息。

## 一句话说明

同一十字路口内，2–5 辆接收车各自观察周围环境。单台路侧单元（RSU）对普通激光雷达观测编码，结合车辆报告的缺失区域、信道估计和已收信息，用一个公共流与若干私有流下发量化特征。评价车辆在一帧内各时刻还剩多少占用判断误差。**只有路侧发送下行业务数据。**

## 目录与边界

| 文件 | 定义的内容 |
|---|---|
| [data_access.py](data_access.py) | 固定数据版本、按区间下载、按 ZIP 成员校验与读取普通雷达原始字节 |
| [index_sources.py](index_sources.py)、[verify_data.py](verify_data.py) | 官方场景分割，按 sample、主体和时间对齐，复核文件完整性 |
| [geometry.py](geometry.py) | 传感器外参、量化位姿、局部网格及唯一来源块映射 |
| [semantic.py](semantic.py) | 轻量二维编码、本地概率与融合、车端请求、路侧价值预测和可选图层 |
| [packets.py](packets.py) | 请求和数据的位字段、4 bit 量化、编码解码与长度 |
| [radio.py](radio.py) | 几何参考信道、老化、估计侧选波束、实际侧解码和本车串行干扰消除 |
| [decision.py](decision.py)、[actors.py](actors.py) | 接入模式、分组、条件动作头、按估计收益装包及空流功率退还 |
| [objective.py](objective.py) | **仅限离线监督和评价**。车辆标签、固定有效域、可缓存的单块收益与逐隙团队奖励 |

这些定义没有在数据上执行。尚缺原始样本的投影目视核验、完整环境步进、请求与调度的轨迹采集、集中训练、对照算法和测试入口。输入输出接口相符不能代替实证。切勿将 `offline_labels` 或 `block_ledger` 产生的真值收益送入实际决策。

## 数据与代码的复建

[数据集版本](https://huggingface.co/datasets/ai4ce-drive/V2X-Sim-2.0/tree/a4e10459c1820ab21ee12d45fcfc7b169cd1c040)固定为 `a4e10459c1820ab21ee12d45fcfc7b169cd1c040`。存放位置为 [external/v2x-sim](../external/v2x-sim)。只拉取普通雷达、BEV 标签、元数据和地图。未下载 RGB、深度图、语义雷达等无关模态。读取部分 ZIP 区间保留原始压缩数据，不能把单个 `.range` 作为 ZIP 文件直接解压。元数据里还会出现未下载模态的文件名。

在仓库根目录执行以下命令可在**空白外部目录**复建依赖源码。现有机器已备好，无需重复克隆。仅 CoPerception 的分割表是当前数据目录的必需输入。Where2comm 仅供阅读，遵守原仓库使用条款。

```powershell
git clone --filter=blob:none --sparse https://github.com/coperception/coperception.git external/coperception
git -C external/coperception sparse-checkout set coperception tools/seg tools/det
git -C external/coperception checkout --detach 7513a795bbf96ce60dd3fd4048122dbd7dda98bf
git clone --filter=blob:none --sparse https://github.com/MediaBrain-SJTU/Where2comm.git external/Where2comm
git -C external/Where2comm sparse-checkout set opencood
git -C external/Where2comm checkout --detach d3432523973b8c11df71e8e85750b2cb6fbe9dbb
```

数据准备需要 Python 3.10 以上和支持 HTTP Range 的 curl。大约预留 22 GB 磁盘空间。下面三条只下载或检查数据，既不训练模型，也不运行无线仿真。下载中断可重发第一条。已保存的完整区间会重新做成员 CRC 校验。若报告文件损坏，应先隔离报错的单个文件，再恢复下载。

```powershell
python -B downlink/data_access.py --workers 2
python -B downlink/index_sources.py
python -B downlink/verify_data.py
```

- `v2.0.zip`、`bev.zip`、`maps.zip` 分别按固定 SHA-256 校验。三个雷达归档仅取中央目录和普通雷达成员，保存 57 段。检查原始名称、解压长度、逐成员 CRC。没有声称验证未下载的整包 SHA-256。
- `lidar-index.json` 将元数据里的相对文件名映射到区间与偏移。按 [nuScenes 点记录格式](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/data_classes.py)约定每个点五个 float32 字段。目录校验只验证长度对齐，不证明几何方向。
- `frames.jsonl` 每行一帧，`sensors` 保存普通雷达文件名、主体位姿和安装外参，`offline_labels` 只含 BEV 标签路径。按场景序号与场景内帧号定位，不把原始时间字段当微秒。训练、验证、测试分别占 80、10、10 个场景。相邻帧不拆到不同集合。
- `catalog.json` 是元数据对齐结果。[本次完整性记录](integrity.json)是数据校验结果，两者不含推理或性能统计。`external/` 沿用项目忽略规则，第三方代码和大文件不随仓库提交。

本地建模依赖 NumPy、SciPy、CPU PyTorch。数据准备只依赖 Python 标准库与 curl，不要求安装完整三维检测工具链。
