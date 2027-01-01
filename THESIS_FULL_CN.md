# 面向 RSMA-V2X 网络的语义通信策略研究

> **说明**：本稿为本科毕业论文完整内容初稿（Markdown 格式），所有数学公式、参数取值与实验结果均严格锚定项目冻结版本 `thesis-freeze-v2`（提交 `5261b4b`）及总记录 `THESIS_MODEL_RESULTS_CN.md`。章节组织参照通信工程领域学位论文常见脉络（前置摘要与符号表—绪论—核心理论/建模/实验分章—总结与展望—参考文献），各核心章节遵循“背景与动机—系统建模与数学推导—方法/基线设计—仿真结果与分析—本章小结”的递进结构。

---

## 基本信息（占位）

- **论文题目**：面向 RSMA-V2X 网络的语义通信策略研究
- **英文题目**：Semantic Communication Strategies for RSMA-V2X Networks
- **学院 / 专业**：[学院名称] / 通信工程
- **学号 / 姓名**：[学号] / [姓名]
- **指导教师**：[导师姓名]
- **完成时间**：2026 年 12 月
- **实验冻结基线**：`thesis-freeze-v2`（`5261b4b`）

---

## 摘 要

车路协同（Vehicle-to-Everything, V2X）下行感知广播面临带宽受限、多车信道空间相关性强、不完美信道状态信息（Channel State Information, CSI）以及低时延高可靠传输等多重约束。传统的“全量比特重建”范式在有限无线资源下难以兼顾多车覆盖与关键障碍物交付，而空分多址（SDMA）在用户高度共线或负载较高时易受多用户干扰限制，非正交多址（NOMA）在多天线场景下对串行干扰消除（SIC）配对与功率分配较为敏感。针对上述问题，本文围绕面向速率分拆多址（Rate-Splitting Multiple Access, RSMA）V2X 网络的任务导向语义通信策略展开研究，将分级语义编解码、物理层稳健传输、有限码长（Finite Blocklength, FBL）等效信道编解码边界与学习型快速求解纳入统一框架。

本文主要工作包括以下三个方面：

1. **任务导向分级语义表示与 RSMA-V2X 传输建模**：基于 V2X-Sim 2.0 数据集构建路侧单元（RSU）下行点云目标感知重建流水线，建立无反馈分级语义编码（Level 0 本地先验、Level 1 旋转包围盒、Level 2 凸包多边形及 Level 4 全量压缩对照）与字节级分片装包模型，结合最近接近点（CPA）驾驶相关性加权与 ExtraTrees 在线收益预测器。在含莱斯衰落与估计误差的 `microMix` 信道模型下，完整推导条件后验均值、误差方差、稳健正则化迫零（RZF）私有预编码、公共波束筛选、残余 SIC 干扰下的公共/私有流信干噪比（SINR）及香农块容量表达式，并对照 OMA-TDMA、SDMA、NOMA-2U、Common 与 Switch 五类多址机制。在 37 个算法留出集补充验证场景（185 个快照）上，`RSMA (NoFB-Rel)` 取得全环 56.154%、近环 59.023% 的重建指标，较 `Full-2D-zlib` 提升 4.3198 pp（95% CI `[+3.6169, +5.0228]`，36/0/1），较 `OMA-TDMA`、`SDMA` 和 `NOMA-2U` 分别提升 2.7315、2.5032 和 2.0524 pp；在统一 `NoFB-Rel + BC+PPO K5r` 框架的多址确认实验中，RSMA 取得 100J 效用 4.9923 和 96.97% 的关键目标交付率，且在高负载（$M=5$）与少天线（$M_t=2$）条件下优势进一步扩大。
2. **基于 BC+PPO 的学习型快速求解器与末槽 QoS 保护**：针对组合搜索型数学优化参考算法随车辆数急剧增长的求解时延瓶颈，设计接收 5 车填充 12 维特征与归一化信道相关性矩阵的条件自回归策略网络，建立行为克隆（BC）交叉熵与掩码 SmoothL1 联合损失、无价值头配对近端策略优化（PPO）裁剪代理目标、功率赔率缩放细化及末槽字典序保护机制 `lexico_s5`。在 37 场景 6 种子评估（原始未加速口径）中，`pair_v2_K5r` 取得 100J 效用 4.9923、中位/95 分位求解耗时 3.15/5.93 ms，相对数学搜索算法 `RSMA math`（21.48/234.32 ms）整体提速 6.82 倍、5 车场景提速 65.8 倍；引入 `lexico_s5` 后关键目标交付率由 96.97% 提升至 99.76%（整车全交付率由 89.14% 升至 99.17%），效用变化仅 $-0.0010$。同时严格界定归因边界：`pair_v2_K5r` 相对纯 BC 基线 `bc_K5r` 的独立增量（$+0.0123$，95% CI `[-0.0001, +0.0248]`）跨零，主要增益来自联合流程、分级语义与末槽保护。
3. **短包有限码长信道编解码边界与 10 ms 条件可行域**：采用 Polyanskiy–Poor–Verdú 复 AWGN 正态近似二阶短包容量与反解误块率（BLER）模型刻画信道编解码约束（明确区分理论近似容量边界与实体码字级 LDPC/Polar 编解码仿真），推导公共/私有流联合错误概率上界、事件预算分摊规则、互斥交付账本及包含计算、空口、ACK 反馈与切换开销的串行截止时间充分条件。在 37 场景确认实验 `urllc_joint_confirm37` 中，全有限码长（FF）对齐配置 `K5r/FF` 维持 99.74% 纯空口关键交付率（13,417/13,452，违约率 0.26%），单事件最大 BLER 处于 $10^{-5}$ 量级以内；串行 10 ms 截止时间下平均交付率为 45.98%，表明当前 CPU 实现尚未达到端到端 10 ms / 99% 标准。进一步通过开发集条件可行域与五轮 ACK 敏感性回放量化了达成该目标的处理时间预算（2–3 槽下 2.0–4.0 ms/槽，加速持续保护原型在 ACK=0/0.2/0.5 ms 下分别为 96.93%/95.69%/95.01%，理想重叠上界 98.88%）。

**关键词**：车联网；速率分拆多址；语义通信；协同感知；有限码长；强化学习；超可靠低时延通信

---

## Abstract

Downlink cooperative perception broadcasting in Vehicle-to-Everything (V2X) networks operates under tight bandwidth, strong inter-vehicle spatial channel correlation, imperfect Channel State Information (CSI), and low-latency high-reliability constraints. Conventional bit-reconstruction-oriented transmission struggles to balance multi-vehicle coverage with critical object delivery under scarce radio resources, while Space-Division Multiple Access (SDMA) suffers from severe inter-user interference under correlated or overloaded channels, and Non-Orthogonal Multiple Access (NOMA) is sensitive to pairing and power allocation in multi-antenna settings. This thesis studies task-oriented semantic communication strategies for Rate-Splitting Multiple Access (RSMA)-enabled V2X networks, unifying hierarchical semantic encoding/decoding, robust physical-layer transmission, finite blocklength (FBL) equivalent channel coding/decoding bounds, and learning-based fast scheduling.

First, using the V2X-Sim 2.0 dataset, a feedback-free hierarchical semantic encoding and byte-level fragmentation/packing model (Level 0 local prior, Level 1 rotated bounding box, Level 2 convex hull polygon, and Level 4 full-compression baseline) is established together with Closest-Point-of-Approach (CPA) driving-relevance weighting and an online ExtraTrees predictor. Under the `microMix` Rician block-fading channel with imperfect CSIT, the exact posterior mean, posterior error variance, robust regularized zero-forcing (RZF) precoding, common-beam selection, residual-SIC SINR expressions, and Shannon block capacity are formulated and compared against OMA-TDMA, SDMA, NOMA-2U, Common, and Switch baselines. On 37 held-out scenes (supplementary algorithm holdout validation, 185 snapshots), `RSMA (NoFB-Rel)` achieves 56.154% full-ring and 59.023% near-ring reconstruction quality—4.3198 pp above `Full-2D-zlib` (95% CI `[+3.6169, +5.0228]`, 36/0/1) and 2.7315, 2.5032, and 2.0524 pp above `OMA-TDMA`, `SDMA`, and `NOMA-2U`, respectively. Under unified `NoFB-Rel + BC+PPO K5r` confirmation, RSMA attains 4.9923 in 100J utility and 96.97% critical delivery, with advantages widening under heavy load ($M=5$) and fewer antennas ($M_t=2$).

Second, to alleviate the exponential complexity of combinatorial search, a conditional autoregressive policy network taking 5-vehicle padded 12-D features and channel correlation matrices is trained via Behavioral Cloning (BC) followed by critic-free paired Proximal Policy Optimization (PPO), coupled with power odds refinement and final-slot lexicographic protection (`lexico_s5`). On 37 scenes across 6 seeds (unaccelerated timing), `pair_v2_K5r` achieves 4.9923 in 100J utility at 3.15/5.93 ms (P50/P95), offering a 6.82× overall and 65.8× five-vehicle speedup over `RSMA math` (21.48/234.32 ms). Applying `lexico_s5` raises critical delivery from 96.97% to 99.76% (full-vehicle completion from 89.14% to 99.17%) with $-0.0010$ utility change. Attribution boundaries are explicitly disclosed: the standalone gain of `pair_v2_K5r` over pure BC (`bc_K5r`, $+0.0123$, 95% CI `[-0.0001, +0.0248]`) crosses zero.

Third, using the Polyanskiy–Poor–Verdú second-order normal approximation and inverted BLER formula (explicitly distinguished from bit-level LDPC/Polar codec simulation), the joint common/private error bound, event-budget allocation, mutually exclusive delivery ledger, and serial deadline budget condition are derived. In `urllc_joint_confirm37`, full-FBL alignment (`K5r/FF`) retains 99.74% air-only critical delivery (13,417/13,452, 0.26% violation) with maximum single-event BLER below $10^{-5}$, whereas serial 10 ms delivery averages 45.98%. A development-set conditional feasibility analysis and five-round ACK sensitivity replay further specify the per-slot compute budgets (2.0–4.0 ms/slot for 2–3 slots) required to approach 10 ms / 99% operation.

**Keywords**: V2X; Rate-Splitting Multiple Access (RSMA); Semantic Communication; Cooperative Perception; Finite Blocklength (FBL); Reinforcement Learning; URLLC

---

## 主要符号对照表

| 符号 | 物理含义 |
| :--- | :--- |
| $M_t$ | RSU 均匀线性阵列（ULA）发射天线数（默认 $M_t=4$） |
| $N_u$（或 $M$） | 当前快照参与下行广播的服务车辆数（$N_u\in\{2,3,4,5\}$） |
| $B_{\mathrm{RB}}$ | 单个资源块带宽（$180\text{ kHz}$） |
| $P_T$ | 单资源块总发射功率（$10^{-0.6}\times 0.009 \approx 2.261\text{ mW/RB}$） |
| $N_0$ | 接收机噪声功率（噪声系数 9 dB 下 $5.6921\times 10^{-15}\text{ W}$） |
| $n$ | 单时隙有效复信道使用次数（$n=144$） |
| $e$ | 不完美 CSI 估计误差方差参数（$e=0.02$） |
| $g_u, K_u$ | 车辆 $u$ 的大尺度幅度增益与线性莱斯因子（LOS 取 4，NLOS 取 0） |
| $\boldsymbol{\mu}_u, v_u$ | 四天线信道先验均值向量与单分量方差 |
| $\mathbf{G}, \widehat{\mathbf{G}}$ | 快照内真实信道矩阵与观测估计信道矩阵 |
| $\bar{\mathbf{h}}_u, \sigma_u^2$ | 车辆 $u$ 的后验信道均值向量与后验估计误差方差 |
| $\rho$ | 残余串行干扰消除（SIC）系数（$\rho=10^{-4}$，即 $-40\text{ dB}$） |
| $\mathcal{S}$ | 当前时隙激活私有流的用户集合 |
| $\alpha, \beta_i$ | 公共流功率占比与私有流用户在剩余功率中的分配份额 |
| $\mathbf{w}_c, \mathbf{w}_i$ | 公共流与用户 $i$ 私有流波束成形向量 |
| $\gamma_{u,c}, \gamma_{u,p}$ | 车辆 $u$ 解码公共流与私有流的信干噪比（SINR） |
| $B(\gamma), B_{\mathrm{FBL}}(\gamma,\varepsilon)$ | 香农近似块容量与有限码长二阶正态近似块容量 |
| $V(\gamma), Q(x), Q^{-1}(\varepsilon)$ | 信道色散、标准高斯尾概率函数及其反函数 |
| $H, b_f$ | 固定分片头开销（$48\text{ bit}$）与第 $f$ 片载荷字节数 |
| $c_k(j)$ | 目标 $k$ 在语义等级 $j\in\{0,1,2,4\}$ 下的载荷比特数 |
| $\tau_{uk}^*, b_{uk}, r_{uk}$ | 最近接近点时刻、最小预测距离与驾驶相关性权重 |
| $I_{uk}(j), y_{uk}(j), \hat{y}_{uk}(j)$ | BEV 局部 IoU、真实边际增量与 ExtraTrees 预测边际增量 |
| $U_t, J, J_D, \bar{U}_D$ | 单槽效用、五槽平均效用、截止时刻效用与时间平均积分效用 |
| $\Omega_{30}, \Omega_{15}$ | 全环（$3\text{–}30\text{ m}$）与近场环（$3\text{–}15\text{ m}$）BEV 评估区域 |
| $m_{\mathrm{plan}}, m_{\mathrm{rx}}, \varepsilon_i$ | 规划/接收解码事件数与单事件目标误块率预算 |
| $p_{u,\mathrm{joint}}, b_t, \widehat{\varepsilon}_i$ | 联合错误概率、整槽残余误块上界与反解单事件 BLER |
| $T_m, B_m, a, h$ | 第 $m$ 槽端到端总时延、允许计算预算、ACK 等待与未建模开销 |

---

## 英文缩略词表

| 缩写 | 英文全称 | 中文名称 |
| :--- | :--- | :--- |
| 3GPP | 3rd Generation Partnership Project | 第三代合作伙伴计划 |
| ACK | Acknowledgement | 确认应答信号 |
| AWGN | Additive White Gaussian Noise | 加性高斯白噪声 |
| BC | Behavioral Cloning | 行为克隆 |
| BEV | Bird's-Eye View | 鸟瞰图 |
| BLER | Block Error Rate | 误块率 |
| CPA | Closest Point of Approach | 最近接近点 |
| CSI / CSIT | Channel State Information (at the Transmitter) | （发射端）信道状态信息 |
| FBL | Finite Blocklength | 有限码长 |
| IoU | Intersection over Union | 交并比 |
| LOS / NLOS | Line-of-Sight / Non-Line-of-Sight | 视距 / 非视距 |
| MISO | Multiple-Input Single-Output | 多输入单输出 |
| MRT | Maximum Ratio Transmission | 最大比传输 |
| NOMA | Non-Orthogonal Multiple Access | 非正交多址 |
| OMA | Orthogonal Multiple Access | 正交多址 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| QoS | Quality of Service | 服务质量 |
| RB | Resource Block | 资源块 |
| RSMA | Rate-Splitting Multiple Access | 速率分拆多址 |
| RSU | Roadside Unit | 路侧单元 |
| RZF | Regularized Zero-Forcing | 正则化迫零 |
| SDMA | Space-Division Multiple Access | 空分多址 |
| SIC | Successive Interference Cancellation | 串行干扰消除 |
| SINR | Signal-to-Interference-plus-Noise Ratio | 信干噪比 |
| TDMA | Time-Division Multiple Access | 时分多址 |
| ULA | Uniform Linear Array | 均匀线性阵列 |
| URLLC | Ultra-Reliable Low-Latency Communication | 超可靠低时延通信 |
| V2X | Vehicle-to-Everything | 车联网 |

---

## 目 录

- **基本信息（占位）**
- **摘 要 / Abstract**
- **主要符号对照表**
- **英文缩略词表**
- **第一章 绪 论**
  - 1.1 研究背景与意义
  - 1.2 相关技术理论概述
  - 1.3 国内外研究现状
  - 1.4 本文主要工作与贡献
  - 1.5 论文组织结构
- **第二章 任务导向分级语义表示与 RSMA-V2X 传输建模**
  - 2.1 背景与动机
  - 2.2 数据集划分与统计检验规范
  - 2.3 感知重建、语义编码与语义解码模型（含 BEV 光栅化、分片装包与 CPA 相关性）
  - 2.4 无线信道建模与不完美 CSI 条件后验（3GPP UMi、莱斯块衰落与贝叶斯后验）
  - 2.5 RSMA 信号模型、波束成形、SINR 与信道编解码近似
  - 2.6 五类对比多址接入的信号与速率差异（含功率网格搜索与 `NOMA-2U` 实现）
  - 2.7 仿真结果与分析
  - 2.8 本章小结
- **第三章 基于 BC+PPO 的学习型快速求解器与末槽 QoS 保护**
  - 3.1 背景与动机
  - 3.2 条件自回归策略网络与 12 维特征建模
  - 3.3 BC 预热、无价值头配对 PPO 与末槽保护（含算法 3-1）
  - 3.4 求解器对比、时延扩展与联合消融分析
  - 3.5 本章小结
- **第四章 有限码长可靠性与 10 ms 关键语义交付条件可行域**
  - 4.1 背景与动机
  - 4.2 事件预算、联合错误概率与残余误块公式
  - 4.3 串行时延、反馈开销与 10 ms 处理预算充分条件
  - 4.4 仿真结果与分析
  - 4.5 本章小结
- **第五章 总结与展望**
  - 5.1 工作总结
  - 5.2 局限性与工作展望
- **参考文献（[1]–[36]）**
- **附录 A 关键源码模块与冻结证据索引**

---

## 第一章 绪 论

### 1.1 研究背景与意义

随着自动驾驶与智能交通系统的发展，单车传感受限于视距遮挡与探测距离，难以在交叉路口、急弯或拥堵路段提供完备的环境感知。车联网（V2X）协同感知通过路侧单元（RSU）向周边车辆广播目标感知信息，可有效拓展感知视野并辅助安全预警 [10], [28]。ITU-R M.2410-0 与 3GPP TS 22.186 等国际标准对协同感知及超可靠低时延业务（URLLC）提出了极高的时延与可靠性目标 [14], [15]。

然而，在真实车联网下行广播中，系统同时受到三方面约束：一是**受限带宽与高维感知数据间的矛盾**——点云与稠密特征图数据量庞大，难以在单资源块（180 kHz）等紧张无线资源下无损全量放送；二是**强空间相关性与多用户干扰的矛盾**——交叉口多车空间角度接近、信道相关度高，传统正交多址（OMA）资源切分效率低，空分多址（SDMA）在强相关信道与不完美 CSIT 下干扰骤增，多天线非正交多址（NOMA）则对用户配对、排序及 SIC 误差敏感 [1], [5], [16]；三是**求解计算时延与端到端截止时间的矛盾**——传统组合枚举式优化耗时随车辆数快速膨胀，容易挤占短包空口传输与重传窗口。

速率分拆多址（RSMA）将下行信息显式拆分为由多车共享解码的**公共流**与面向单车独立解码的**私有流**，通过连续可调的公共/私有功率占比，在“全干扰解码”与“全干扰当噪声”之间实现灵活干扰管理 [1], [2]。任务导向语义通信则聚焦下游驾驶任务，优先编码和传输最具安全价值的几何目标语义 [8], [9]。将两者结合，并进一步引入学习型快速求解与短包有限码长（FBL）等效编解码边界分析，具有明确的理论意义与工程参考价值。

### 1.2 相关技术理论概述

无线多址接入经历了从时分/频分/码分正交多址（OMA）向空域/功率域非正交多址（SDMA、NOMA）及统一框架（RSMA）的演进 [3], [16], [17]：

- **OMA（如 TDMA）**：不同车辆占用正交时频资源，无多用户干扰，但每车可用资源随 $N_u$ 线性稀释 [19]。
- **SDMA**：同槽线性预编码并发私有流，将他车干扰完全视为噪声（TIN）。在低负载（$N_u \le M_t$）、低相关与准确 CSIT 下效率较高，但在强相关、过载（$N_u > M_t$）及不完美 CSIT 下性能显著退化 [5]。
- **NOMA**：通过功率域叠加与接收端按信道强弱排序执行 SIC 区分用户 [18], [20], [21]。在单天线场景增益显著，但在多天线 MISO 广播下强制完全解码强干扰会带来额外自由度开销与配对复杂度 [5]。
- **RSMA（单层公共流 1-layer RS）**：发射端将用户消息分为公共部分与私有部分，联合编码为公共流 $s_c$ 与私有流 $\{s_i\}_{i\in\mathcal{S}}$。接收端先将所有私有流视作噪声解码公共流并执行 SIC 消除，再解码各自私有流 [1], [2], [4]，在理论上统一并涵盖 SDMA、NOMA 与多播特例。

在信息论层面，经典香农公式假设无穷码长与零错误概率；而短包 V2X（如单时隙 $n=144$ 次复信道使用）必须依赖 Polyanskiy–Poor–Verdú 的有限码长正态近似理论 [7]，显式计入信道色散与目标误块率约束。

### 1.3 国内外研究现状

协同感知方面，V2X-Sim 2.0 [10] 为车路协同提供了标准化多智能体基准；Where2comm [9] 基于空间置信度图筛选高价值感知区域以削减通信带宽；DeepSC [8] 探索了深度学习驱动的端到端语义编解码。但既有研究较少将**分级几何语义编解码、无反馈多车效用预测、真实物理层 RSMA 干扰管理与短包有限码长错误边界**统一建模与验证。

多址与 RSMA-V2X 方面，NOMA 在车联网广播、协作中继与资源分配上的研究已较为丰富 [22]–[26], [30]–[36]。针对部分 CSIT 多天线 MISO 系统，Joudeh 与 Clerckx [4] 证明了 RSMA 的公共流能够有效抑制 CSIT 误差引发的残余干扰；Clerckx 等 [1]–[3], [5] 系统梳理了 RSMA 在 6G 多功能网络中的干扰管理优势；Xu 等 [6] 将 RSMA 推广至有限码长短包低时延下行通信场景。但在实际语义对象分片装包、多槽残片续传及软件求解时延核算方面仍有较大空白。

学习型资源优化方面，深度强化学习（DRL）被广泛应用于无线卸载与调度 [11]。Schulman 等提出的 PPO [12] 通过裁剪目标提升了策略优化稳定性；结合行为克隆预热与配对优势微调的“预训练+微调”范式有助于缓解高维离散动作空间探索困难 [13]。在严谨的工程评估中，必须将**算法联合收益**与**各子模块独立归因**清晰分开。

### 1.4 本文主要工作与贡献

在项目冻结基线 `thesis-freeze-v2`（`5261b4b`）上，本文完成以下核心工作：

1. **构建完整的任务导向语义—RSMA 端到端数学模型**：完整定义目标关联、BEV 栅格与 IoU 指标、四级语义编码（含 `>HhhHHh` / `>HB`+`>i2` / `zlib(9)` 比特公式）、固定头整字节分片装包、CPA 驾驶相关性与 ExtraTrees 预测、`microMix` 莱斯块衰落与不完美 CSI 条件后验、稳健 RZF 预编码、公共流波束筛选、残余 SIC 下的 RSMA/OMA/SDMA/NOMA-2U SINR 模型与统计检验公式。
2. **提出 BC+PPO 学习型快速求解器与 `lexico_s5` 末槽保护**：设计 5 车填充 12 维特征与信道相关性矩阵输入的条件自回归策略网络，给出 BC 交叉熵 + 掩码 SmoothL1 损失、无价值头配对 PPO 裁剪目标、功率赔率细化与末槽字典序保护机制。在 37 场景上实现相对数学搜索整体 6.82 倍、5 车 65.8 倍加速，关键交付率升至 99.76%。
3. **刻画短包有限码长编解码边界与 10 ms 条件可行域**：以复 AWGN 二阶正态近似与反解 BLER 公式刻画短包信道编解码约束（明确标注未做码字级实体编解码器仿真），推导联合错误概率上界、互斥交付账本、ACK 反馈串行时延及处理时间预算充分条件，量化开发集五轮原型回放与理想重叠上界。
4. **严格遵守可复现性与归因边界**：明确区分开发集（21 场景）与算法留出集补充验证（37 场景）、原始与加速计时批次、PPO 相对纯 BC 跨零的统计事实、多址求解器计算预算差异以及公共流显式位图未计入协议头的边界。

### 1.5 论文组织结构

全文共五章：**第一章**阐述研究背景、理论基础、现状与主要工作；**第二章**建立完整的语义编解码、信道建模、RSMA 物理层传输及对比多址数学模型，并给出 37 场景语义/多址对照与阵列规模敏感性结果；**第三章**阐述 BC+PPO 快速求解器与末槽 `lexico_s5` 保护的数学形式、网络特征与联合消融分析；**第四章**推导短包有限码长信道编解码近似、联合错误上界与 10 ms 条件可行域并分析仿真结果；**第五章**总结全文结论并讨论局限性与后续展望。

---

## 第二章 任务导向分级语义表示与 RSMA-V2X 传输建模

### 2.1 背景与动机

RSU 在单个快照内向 $N_u \in \{2,3,4,5\}$ 辆车广播固定目标集，每个快照包含 $T=5$ 个时长 1 ms 的空口时隙。完整语义记录与分片残片在时隙间保留，进入下一快照后清空重置（不含跨帧到达队列、检测跟踪时延或信息年龄 AoI 建模）。决策变量在每个时隙 $t\in\{1,\dots,5\}$ 表示为：

$$a_t = (m_t,\, \mathcal{S}_t,\, \alpha_t,\, \mathbf{p}_t,\, \mathcal{B}_t),$$

其中 $m_t\in\{C, P, M\}$ 为发送模式（纯公共流、纯私有流、混合双流），$\mathcal{S}_t$ 为私有流接收车辆集合，$\alpha_t\in[0,1]$ 为公共流功率占比，$\mathbf{p}_t$ 为私有流功率分配向量，$\mathcal{B}_t$ 为语义分片装包集合。

### 2.2 数据集划分与统计检验规范

基于 V2X-Sim 2.0 [10] 数据集，各阶段严格按场景隔离划分：

- **ExtraTrees 收益预测拟合集**：场景 $\{15, 26, 39\}$（共 3 场景）；
- **BC+PPO 策略训练集**：场景 $\{15, 26, 39, 49, 59, 72, 86\}$ × 帧 $\{10, 30, 50, 70, 90\}$（共 35 快照）；
- **开发集（DEV）**：21 场景 × 5 帧 = 105 快照（`watch01/split.json`）；
- **算法留出集补充验证**：`watch04/plan.json` 中 `order[15:]`，共 37 场景 × 5 帧 = 185 快照（历史上已查看，故称补充验证而非全新盲测）。

配对统计检验以**场景为独立单元**（先在每个场景内聚合帧和 6 个随机种子 `seed 0..5`）。对配对差 $d_i = x_i - y_i$（$i=1,\dots,n$），报告均值、样本标准差与 95% $t$ 置信区间：

$$\bar{d} = \frac{1}{n}\sum_{i=1}^{n} d_i,\qquad s_d = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(d_i - \bar{d})^2},\qquad \mathrm{CI}_{95\%} = \bar{d} \pm t_{0.975,\,n-1}\frac{s_d}{\sqrt{n}}.$$

辅以胜/平/负（W/T/L）和双侧符号检验（Sign test）或 Wilcoxon 符号秩检验。6 个种子、重复计时轮次与重复需求均**不增加独立样本数 $n$**。

### 2.3 感知重建、语义编码与语义解码模型

#### 2.3.1 目标关联与 BEV 语义解码重建

采用标注进行理想目标关联，仅保留路侧激光雷达点数 $\ge 3$ 且车辆到目标中心距离满足 $2.5 < d_{uk} < 36\text{ m}$ 的目标。记路侧二维点集为 $R_k$，车辆 $u$ 本地观测点集为 $P_{uk}$。

在**接收端语义解码与重建**阶段，车辆将本地点集 $P_{uk}$ 与成功完整接收的新几何记录（旋转框顶点或凸包顶点）融合，调用 `cv2.minAreaRect` 在自车坐标系下拟合最小外接矩形参数 $((a,b), (w,v), \theta)$，随后光栅化渲染到 $[-32, 32]^2\text{ m}$、像素分辨率 $\Delta = 0.25\text{ m}$（半像元容差 $\Delta/2 = 0.125\text{ m}$）的 $256\times 256$ BEV 网格上。像元中心 $(x,y)$ 被判为目标占据的旋转框投影不等式为：

$$\begin{cases} \left|\cos\theta\,(x-a) + \sin\theta\,(y-b)\right| \le \dfrac{w}{2} + 0.125,\\[6pt] \left|-\sin\theta\,(x-a) + \cos\theta\,(y-b)\right| \le \dfrac{v}{2} + 0.125. \end{cases}$$

融合所有有效目标后得到重建占据区域 $A$。由于矩形是凸集，量化前用凸包 $\operatorname{conv}(R_k)$ 代替 $R_k$ 不改变包含 $P_{uk}\cup R_k$ 的最小外接矩形集合。

与真值掩码 $G$ 比较，定义全环（$R=30\text{ m}$）与近场环（$R=15\text{ m}$）交并比（IoU）：

$$\mathrm{IoU}_{\mathrm{glob}} = \frac{|A \cap G \cap \Omega_{30}|}{|(A \cup G) \cap \Omega_{30}|},\qquad \mathrm{IoU}_{\mathrm{near}} = \frac{|A \cap G \cap \Omega_{15}|}{|(A \cup G) \cap \Omega_{15}|},$$

其中评估区域定义为：

$$\Omega_R = \left\{(x,y)\in\mathbb{R}^2 : 3^2 \le x^2 + y^2 \le R^2\right\},\qquad R\in\{15, 30\}.$$

#### 2.3.2 分级语义编码比特公式与字节封装

所有语义记录按整字节封装，**每个非空分片均附加固定分片协议头 $H = 48\text{ bit}$（6 字节，由目标与等级键、字节偏移、分片长度三个 16 bit 字段组成）**。四个语义等级 $j\in\{0,1,2,4\}$ 的编码规则与完整发射比特数如下表（表 2-1）所示：

| 等级 $j$ | 语义表示 | 编码格式与量化精度 | 载荷比特数 $c_k(j)$ | 单包完整发射开销 |
| :---: | :--- | :--- | :--- | :--- |
| $0$ | 未接收（本地先验） | 仅使用车辆本地点集 $P_{uk}$ | $0$ | $0$ |
| $1$ | 旋转框（Box） | `>HhhHHh`（12 B：长度 1 cm、角度 0.01° 量化） | $96\text{ bit}$ | $48 + 96 = 144\text{ bit}$ |
| $2$ | 凸包（Hull） | `>HB` 头 + $v$ 个 5 cm 量化 `>i2` 顶点 | $24 + 32v\text{ bit}$ | $48 + 24 + 32v = 72 + 32v\text{ bit}$ |
| $4$ | 完整二维点集（Full-2D-zlib） | 5 cm 量化、字典序、差分编码 + `zlib(9)` | $8\cdot|\mathrm{payload}|\text{ bit}$ | $48 + 8\cdot|\mathrm{payload}|\text{ bit}$ |

*表 2-1 四级语义编码结构与比特开销公式*

在物理层字节流封装（`wire` 接口）中，每个分片头部打包为 3 个大端无符号 16 位整型字段 `>HHH`，即 `(k*8+j, off, b_f)`，总计 $H = 48\text{ bit}$，随后紧接字节偏移 `off` 起的 $b_f$ 字节载荷。对于任意一条激活流（公共流 $s=c$ 或私有流 $s=u$），其分片装载必须满足整字节载荷与规划容量约束：

$$\sum_{f\in\mathcal{B}_s} (48 + 8 b_f) \le \widehat{B}_s,\qquad b_f \in \mathbb{Z}_{>0},$$

其中空包不计头部。候选语义记录按预测单位比特收益降序排序：

$$\eta_{uk}(l\to j) = \frac{\Delta \widehat{U}_{uk}(l\to j)}{\mathrm{rem}_{uk}(j)},$$

公共包先汇总多车共享收益并按 `(k, j)` 去重。按“先公共、后私有”顺序装包；同一车–目标跨流续传时必须保持同一表示等级 $j$ 且仍有剩余比特。**只有当目标某等级的全部字节分片均被成功解码接收后，语义等级 $l_{uk,t}$ 才会更新**；未收齐的残片仅保留在缓存中，不计入即时效用。

> **公共流接收协议边界**：冻结实验通过 `items` 映射将公共包内分片对应至调度器指定接收车辆，**每片 48 bit 协议头不包含车辆接收名单（bitmap）**。控制面名单、共享目标编号建立与 ACK 的额外开销及其差错均未纳入主模型。附加审计（`common_bitmap_audit`）表明，若在 186 个公共活跃槽中直接追加 5 bit 或 8 bit/分片显式位图，将平均增加 31.2 bit 或 49.8 bit 载荷，导致 52 或 74 个时隙出现新增失败车次（另有 3 或 7 槽新增私流 SIC 阻断）。

#### 2.3.3 运动相关性、关键需求与效用目标函数

利用前后两帧（帧间隔 $0.2\text{ s}$）标注估计相对速度 $\mathbf{v}_{uk}\in\mathbb{R}^2$，结合当前相对位置 $\mathbf{d}_{uk}\in\mathbb{R}^2$，定义未来 $2\text{ s}$ 内的最近接近时刻 $\tau_{uk}^*$、最小预测距离 $b_{uk}$ 与驾驶相关性权重 $r_{uk}$：

$$\tau_{uk}^* = \operatorname{clip}\!\left(-\frac{\mathbf{d}_{uk}^\top \mathbf{v}_{uk}}{\max(\|\mathbf{v}_{uk}\|_2^2,\, 10^{-9})},\, 0,\, 2\right),$$

$$b_{uk} = \|\mathbf{d}_{uk} + \tau_{uk}^* \mathbf{v}_{uk}\|_2,\qquad r_{uk} = \max\!\left(0,\, 1 - \frac{b_{uk}}{30}\right).$$

满足 $3 \le \|\mathbf{d}_{uk}\|_2 \le 30\text{ m}$ 且 $b_{uk} \le 15\text{ m}$ 的车–目标对 $(u, k)$ 定义为**关键需求（critical demand）**。

固定其他目标均为等级 1（Box）作为参考上下文，记目标 $k$ 切换至等级 $j$ 时车辆 $u$ 的全环 IoU 为 $I_{uk}(j)$，边际贡献为 $y_{uk}(j) = I_{uk}(j) - I_{uk}(0)$。令 $l_{uk,t}\in\{0,1,2,4\}$ 为第 $t$ 槽结束时已完整接收的最新等级，则单槽效用与五槽平均优化目标为：

$$U_t = \frac{1}{N_u}\sum_{u=1}^{N_u}\sum_{k} r_{uk}\, y_{uk}(l_{uk,t}),\qquad J = \frac{1}{5}\sum_{t=1}^{5} U_t,\qquad \max_{\pi\ \mathrm{causal}}\ \mathbb{E}_{\pi}[J].$$

#### 2.3.4 在线语义收益预测器（ExtraTrees）

在线决策阶段禁止访问真值 $y_{uk}(j)$，而是使用在场景 $\{15,26,39\}$ 上拟合的 `ExtraTreesRegressor`（`n_estimators=40, min_samples_leaf=8, random_state=0`）输出预测边际增益 $\hat{y}_{uk}(j)$，从而计算升级预期收益：

$$\Delta \widehat{U}_{uk}(l\to j) = r_{uk}\left[\hat{y}_{uk}(j) - \hat{y}_{uk}(l)\right].$$

主方案采用 **NoFB 6 维特征**（无需车端反馈）：路侧点数、框宽 $w$、框高 $v$、凸包顶点数、目标质心到车辆距离、目标质心到 RSU 距离。对照方案 FB 特征在此基础上增加车端本地点数分桶（7 维）。

### 2.4 无线信道建模与不完美 CSI 条件后验

#### 2.4.1 `microMix` 物理层参数

所有正式实验脚本均通过 `dv.single()` 强制覆写并断言以下冻结物理层参数（表 2-2），避免历史脚本 `audit_radio.py` 默认 7 dB 噪声系数混入：

| 参数 | 冻结取值 | 公式 / 说明 |
| :--- | :--- | :--- |
| 载频 / 系统参考带宽 | 4 GHz / 20 MHz | `microMix`（UMi LOS/NLOS 混合 + 阴影衰落） |
| 单资源块带宽 $B_{\mathrm{RB}}$ | 180 kHz | 单 RB 建模，严禁将 20 MHz 重复计入 |
| RSU 发射天线数 $M_t$ | 4 | 均匀线性阵列（ULA），导向矢量 $\mathbf{a}(\theta_u)$ |
| 单 RB 发射功率 $P_T$ | `0.0022606978 W`（$\approx 2.261\text{ mW}$） | $P_T = 10^{-0.6}\times 0.009\text{ W}$ |
| 噪声系数 / 噪声功率 $N_0$ | `9 dB` / `5.6920997883e-15 W` | $N_0 = B_{\mathrm{RB}}\cdot 10^{(-174+9-30)/10}$ |
| CSI 估计误差系数 $e$ | `0.02` | 快照内真实信道矩阵 $\mathbf{G}$ 保持不变，每槽重采样扰动 |
| 非理想 SIC 残余系数 $\rho$ | `1e-4`（$-40\text{ dB}$） | 混合流私有解码时的残余公共流干扰比例 |
| 有效复信道使用次数 $n$ | `144` | 带宽时长积 180 × 等效有效比例 0.8（未逐项仿真导频/控制） |

*表 2-2 `microMix` 冻结物理层参数表*

#### 2.4.2 3GPP UMi 大尺度衰落、莱斯块衰落与不完美 CSI 条件后验

依据项目信道实现（`stage2_joint_eval.py`），设车辆 $u$ 相对 RSU 的水平距离为 $d_u = \|\mathbf{x}_u\|_2$，有效水平距离与三维距离分别为 $d_{s,u} = \max(10, d_u)$、$r_u = \sqrt{d_{s,u}^2 + 8.5^2}$（对应天线高度差 $8.5\text{ m}$），载频 $f_c = 4\text{ GHz}$。

1. **LOS 概率与阴影衰落**：
$$P_{\mathrm{LOS}}(d_u) = \min\!\left(1,\; \frac{18}{d_u} + \left(1 - \frac{18}{d_u}\right)\exp\!\left(-\frac{d_u}{36}\right)\right),$$
$$\xi_{\mathrm{SF},u} \sim \mathcal{N}(0, \sigma_{\mathrm{SF},u}^2),\qquad \sigma_{\mathrm{SF},u} = \begin{cases} 4\text{ dB}, & \text{LOS},\\ 7.82\text{ dB}, & \text{NLOS}. \end{cases}$$

2. **断点距离与双斜率路径损耗**：断点距离取 $d_{\mathrm{BP}} = \frac{4 \times 9 \times 0.5 \times f_c \times 10^9}{3 \times 10^8}$，LOS 与 NLOS 路径损耗（dB）分别为：
$$\mathrm{PL}_{\mathrm{LOS},u} = 32.4 + 21\log_{10}(r_u) + 20\log_{10}(f_c) + \mathbf{1}[d_{s,u} > d_{\mathrm{BP}}]\cdot 19\log_{10}\!\left(\frac{r_u}{\sqrt{d_{\mathrm{BP}}^2 + 8.5^2}}\right),$$
$$\mathrm{PL}_{\mathrm{NLOS},u} = \max\!\left(\mathrm{PL}_{\mathrm{LOS},u},\; 35.3\log_{10}(r_u) + 22.4 + 21.3\log_{10}(f_c)\right).$$
总大尺度损耗与幅度增益为：
$$L_u = \mathrm{PL}_u + \xi_{\mathrm{SF},u},\qquad g_u = 10^{-L_u/20}.$$

3. **四天线莱斯小尺度块衰落与真实信道生成**：线性莱斯因子在 LOS 取 $K_u = 4$、NLOS 取 $K_u = 0$。记单位范数四天线 ULA 导向矢量为 $\mathbf{a}(\theta_u)$（$\theta_u = \operatorname{atan2}(y_u, x_u)$），先验均值向量与单分量方差分别为：
$$\boldsymbol{\mu}_u = 2g_u\sqrt{\frac{K_u}{1+K_u}}\,\mathbf{a}(\theta_u),\qquad v_u = \frac{g_u^2}{1+K_u}.$$
真实信道矩阵 $\mathbf{G}$ 在单个快照的 5 个时隙内保持恒定，由两个独立复高斯分量线性叠加生成（相关系数 $0.98$）：
$$\mathbf{G} = \boldsymbol{\mu} + \sqrt{\mathbf{v}}\odot\left(0.98\,\mathbf{Z}_1 + \sqrt{1 - 0.98^2}\,\mathbf{Z}_2\right).$$

4. **不完美 CSI 观测与贝叶斯条件后验分布**：每时隙重新生成估计误差矩阵 $\mathbf{Z}$：
$$\widehat{\mathbf{G}} = \sqrt{1 - e}\,\mathbf{G} + \sqrt{e}\,\mathbf{D}\mathbf{Z}.$$
令 $\mathrm{den}_u = (1-e)v_u + e g_u^2$，由复高斯条件分布可得发射端后验均值与后验误差方差（代入 $v_u = g_u^2/(1+K_u)$ 即得右端化简形式）：
$$\bar{\mathbf{h}}_u = \boldsymbol{\mu}_u + \frac{\sqrt{1-e}\,v_u}{\mathrm{den}_u}\left(\widehat{\mathbf{h}}_u - \sqrt{1-e}\,\boldsymbol{\mu}_u\right) = \boldsymbol{\mu}_u + \frac{\sqrt{1-e}}{1 + K_u e}\left(\widehat{\mathbf{h}}_u - \sqrt{1-e}\,\boldsymbol{\mu}_u\right),$$
$$\sigma_u^2 = \frac{v_u e g_u^2}{\mathrm{den}_u} = \frac{g_u^2 e}{1 + K_u e}.$$
在线规划抽取 24 个后验信道样本：
$$\tilde{\mathbf{h}}_u^{(s)} = \bar{\mathbf{h}}_u + \sqrt{\frac{\sigma_u^2}{2}}\left(\mathbf{z}_1^{(s)} + \mathrm{j}\mathbf{z}_2^{(s)}\right),\qquad s=1,\dots,24,$$
并取后验样本速率的 **10% 下分位（`method='lower'`，索引 $j=\lfloor(24-1)/10\rfloor=2$，即第 3 小值）**作为稳健规划容量 $\widehat{B}$：
$$\widehat{B} = \mathcal{Q}_{0.1}^{\mathrm{lower}}\!\left(\{B(\gamma^{(s)})\}_{s=1}^{24}\right).$$

### 2.5 RSMA 信号模型、波束成形、SINR 与信道编解码近似

#### 2.5.1 发射信号、功率约束与稳健 RZF 预编码

令激活私有流的用户子集为 $\mathcal{S} \subseteq \{1,\dots,N_u\}$，未激活用户的私有波束置零。发射信号与总发射功率约束表示为：

$$\mathbf{x} = \mathbf{w}_c s_c + \sum_{i\in\mathcal{S}} \mathbf{w}_i s_i,\qquad \|\mathbf{w}_c\|_2^2 + \sum_{i\in\mathcal{S}} \|\mathbf{w}_i\|_2^2 \le P_T,$$

其中 $s_c$ 与 $s_i$ 分别为归一化单位功率的公共流与私有流编码符号。令公共功率占比 $\alpha\in[0,1]$，私有份额满足 $\beta_i \ge 0$、$\sum_{i\in\mathcal{S}}\beta_i = 1$（$\mathcal{S}\ne\emptyset$），则各流功率分配为：

$$p_0 = \alpha P_T,\qquad p_i = (1 - \alpha)\beta_i P_T,\qquad \tilde{p}_i = \frac{p_i}{P_T}.$$

1. **私有流稳健正则化迫零（Robust RZF）预编码**：取激活用户后验均值行矩阵 $\mathbf{A} = \bar{\mathbf{H}}_{\mathcal{S}}$，正则化项同时融合噪声与不完美 CSI 后验误差方差：
$$\lambda = \frac{|\mathcal{S}|\,N_0}{P_T \sum_{i\in\mathcal{S}} \tilde{p}_i} + \sum_{i\in\mathcal{S}} \sigma_i^2,\qquad \mathbf{V} = \mathbf{A}^H\left(\mathbf{A}\mathbf{A}^H + \lambda \mathbf{I}\right)^{-1},\qquad \mathbf{w}_i = \sqrt{p_i}\,\frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2},$$
其中 $\mathbf{v}_i$ 为 $\mathbf{V}$ 的对应列向量。
2. **公共流波束成形筛选**：候选单位波束集合 $\mathcal{C}$ 由各用户归一化 MRT 矢量、等权和归一化矢量，以及归一化 MRT 矩阵与共轭转置乘积的主特征向量共同组成。记 $\tilde{\mathbf{v}}_i = \mathbf{w}_i/\sqrt{P_T}$，选择最大化最弱用户等效公共流 SINR 的方向：
$$\mathbf{c}^* = \arg\max_{\mathbf{c}\in\mathcal{C}} \min_{u\in\{1,\dots,N_u\}} \frac{|\bar{\mathbf{h}}_u^H \mathbf{c}|^2}{N_0/P_T + \sum_{i\in\mathcal{S}} |\bar{\mathbf{h}}_u^H \tilde{\mathbf{v}}_i|^2},\qquad \mathbf{w}_c = \sqrt{p_0}\,\mathbf{c}^*.$$

#### 2.5.2 接收信号、SIC 解码、RSMA SINR 与信道容量

在真实信道 $\mathbf{g}_u$（下文统一为列向量内积约定）下，车辆 $u$ 的基带接收信号为：

$$y_u = \mathbf{g}_u^H \mathbf{w}_c s_c + \mathbf{g}_u^H \mathbf{w}_u s_u + \sum_{i\in\mathcal{S},\,i\ne u} \mathbf{g}_u^H \mathbf{w}_i s_i + n_u,\qquad n_u \sim \mathcal{CN}(0, N_0).$$

记接收功率增益 $a_{uc} = |\mathbf{g}_u^H \mathbf{w}_c|^2$、$a_{ui} = |\mathbf{g}_u^H \mathbf{w}_i|^2$。接收端按两步执行解码：

1. **先解码公共流 $s_c$**（将所有私有流视为干扰噪声）：
$$\gamma_{u,c} = \frac{a_{uc}}{N_0 + \sum_{i\in\mathcal{S}} a_{ui}}.$$
2. **执行 SIC 消除公共流后解码自身私有流 $s_u$**（残余 SIC 系数 $\rho = 10^{-4}$）：
$$\gamma_{u,p} = \frac{a_{uu}}{N_0 + \sum_{i\in\mathcal{S},\,i\ne u} a_{ui} + \rho a_{uc}}.$$

公共流规划容量受限于所有目标接收车辆的最小值 $\widehat{B}_c = \min_u \widehat{B}_{u,c}$；私有流规划容量为对应车辆 $\widehat{B}_{u,p}$。在香农渐近容量口径下（第二、三章主实验），单时隙 $n=144$ 次复信道使用对应的可支持比特数为：

$$B(\gamma) = n \log_2(1 + \gamma).$$

#### 2.5.3 信道编码与信道解码建模（边界说明）

在**物理层信道编解码**层面，本课题**并未逐比特仿真 LDPC、Polar 或 Turbo 等实体信道编译码器**，而是依据信息论短包可达速率理论 [7] 在第四章采用二阶复 AWGN 正态近似进行等价信道编解码容量与误块率校验：

- **等效信道编码速率上限（规划侧）**：给定码长 $n=144$ 与单事件目标误块率 $\varepsilon_i$，
$$B_{\mathrm{FBL}}(\gamma, \varepsilon_i) = \left[n\log_2(1+\gamma) - \sqrt{n\left(1 - (1+\gamma)^{-2}\right)}\,\log_2(e)\,Q^{-1}(\varepsilon_i)\right]_+.$$
- **等效信道解码成功判据与 BLER 反解（接收侧）**：实际包长 $B_c, B_u$（含 48 bit 头部）需满足公共流先成功、私有流方可通过 SIC 前提：
$$A_{uc} = \mathbf{1}\!\left[B_c = 0 \lor B_c \le B_{\mathrm{FBL}}(\gamma_{u,c}, \varepsilon_c)\right],\qquad A_{up} = A_{uc}\,\mathbf{1}\!\left[B_u \le B_{\mathrm{FBL}}(\gamma_{u,p}, \varepsilon_p)\right].$$
并通过对通过门限事件反解正态近似得到单事件估计误块率：
$$\widehat{\varepsilon}_i = Q\!\left(\frac{n\log_2(1+\gamma_i) - B_i}{\sqrt{n\left(1 - (1+\gamma_i)^{-2}\right)}\,\log_2 e}\right),\qquad Q(x) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{x}{\sqrt{2}}\right).$$

### 2.6 五类对比多址接入的信号与速率差异

为清晰区分各类多址机制，表 2-3 汇总了本项目实现的全部接入基线在发送模式、波束与 SINR 约束上的数学定义：

| 多址方案 | 模式限制 | 波束 / 功率约束 | SINR / 速率特点 |
| :--- | :--- | :--- | :--- |
| `OMA-TDMA` | 仅单车私有流 $|\mathcal{S}|=1, \alpha=0$ | 全部功率 $P_T$ 分配给单车 MRT 波束 | 无多用户干扰：$\gamma_u = |\mathbf{g}_u^H \mathbf{w}_u|^2 / N_0$ |
| `Common` | 纯公共流 $\alpha=1, \mathcal{S}=\emptyset$ | 全部功率 $P_T$ 分配给公共波束 $\mathbf{c}^*$ | 受限于最差接收车：$\min_u \gamma_{u,c} = \min_u a_{uc}/N_0$ |
| `SDMA` | 仅私有流 $\alpha=0, \mathcal{S}\ne\emptyset$ | 稳健 RZF，所有干扰视为噪声 | $\gamma_{u,p} = a_{uu} / (N_0 + \sum_{i\ne u} a_{ui})$ |
| `NOMA-2U` | 最多双用户功率域叠加（允许单车 MRT 回退） | 有序双用户与六档功率分配，按信道强弱执行 SIC | 弱用户将强用户视作干扰；强用户经 SIC 消除弱用户后解码（受 $\rho$ 约束） |
| `Switch` | 每槽二选一 `C` 或 `P`，**禁止同槽 `M`** | 纯公共或纯私有，无公私功率分拆 | 单独衡量“动态切换”相对“同槽叠加”的边际差距 |
| **`RSMA`** | **允许 `C`、`P`、`M` 全模式** | $\alpha\in[0,1]$，$\|\mathbf{w}_c\|^2+\sum_{i\in\mathcal{S}}\|\mathbf{w}_i\|^2 \le P_T$ | 公共流 $\gamma_{u,c}$ 与含残余 SIC 的私有流 $\gamma_{u,p}$ 同槽协同 |

*表 2-3 各对比多址接入方案的数学约束与干扰管理机制*

#### 2.6.1 数学参考求解器功率网格搜索与 `NOMA-2U` 精确实现（`step2a_kernels.py`）

1. **RSMA 模板初始化与坐标迁移功率搜索**：初始功率模板覆盖纯公共流 $\alpha=1$ 与所有非空私有用户子集 $\mathcal{S}$ 上的均匀分配 $\alpha\in\{0, 0.25, 0.5, 0.75\}$、$\beta_i = 1/|\mathcal{S}|$。随后沿递减步长 $\delta \in \{0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125\}$ 迭代执行成对功率迁移 $q_a = p_a - \delta,\ q_b = p_b + \delta$（仅在 $p_a > \delta$ 时激活），并以 24 个后验样本的期望有效速率作为搜索目标函数：
$$\mathcal{J}_{\mathrm{search}}(\mathbf{p}) = \frac{1}{24}\sum_{s=1}^{24}\left[c\,\mathbf{1}\!\left(\forall u,\, R_{u,0}^{(s)} \ge c\right) + \sum_{u=1}^{N_u} b_u\,\mathbf{1}\!\left(R_{u,0}^{(s)} \ge c \land R_{u,1}^{(s)} \ge b_u\right)\right],$$
其中 $c = \min_u \mathcal{Q}_{0.1}^{\mathrm{lower}}(R_{u,0})$，$b_u = \mathcal{Q}_{0.1}^{\mathrm{lower}}(R_{u,1})$。
2. **混合流公共功率对数三分细化**：对混合模式（$0 < \alpha < 1$），固定私有份额 $\boldsymbol{\beta}$，令 $t = 1 - \alpha = \exp(\eta)$ 在区间 $\eta\in[-14, 0]$ 上执行 14 次三分搜索（取三等分点 $a = \mathrm{lo} + (\mathrm{hi}-\mathrm{lo})/3$、$b = \mathrm{hi} - (\mathrm{hi}-\mathrm{lo})/3$），生成候选功率向量 $\mathbf{q} = (1-t,\; t\boldsymbol{\beta})$ 并择优更新。
3. **`NOMA-2U` 双用户波束、六档功率与 SIC 速率公式**：对有序用户对 $(w, s)$（弱用户 $w$、强用户 $s$），在 4 个候选波束方向——$\mathbf{b}_i$、$\mathbf{b}_j$、$\frac{\mathbf{b}_i+\mathbf{b}_j}{\|\mathbf{b}_i+\mathbf{b}_j\|_2}$ 以及 $\mathbf{H}^H\mathbf{H}$ 的主特征向量——和 6 档功率分配 $\alpha\in\{0.55, 0.65, 0.75, 0.85, 0.90, 0.95\}$ 上计算后验接收增益 $g_w, g_s$ 与瞬时速率：
$$R_{w\to w} = 144\log_2\!\left(1 + \frac{\alpha g_w}{N_0 + (1-\alpha)g_w}\right),\qquad R_{s\to w} = 144\log_2\!\left(1 + \frac{\alpha g_s}{N_0 + (1-\alpha)g_s}\right),$$
$$R_{s\to s} = 144\log_2\!\left(1 + \frac{(1-\alpha)g_s}{N_0 + \rho\,\alpha g_s}\right),$$
规划容量取 $c_w = \mathcal{Q}_{0.1}^{\mathrm{lower}}(\min(R_{w\to w}, R_{s\to w}))$ 与 $c_s = \mathcal{Q}_{0.1}^{\mathrm{lower}}(R_{s\to s})$。

### 2.7 仿真结果与分析

#### 2.7.1 统一 37 场景语义表示与多址基线对比（Part A/B）

图 2-1 与图 2-2 展示语义表示和多址对比结果（数据取自 `unified_final37/report.txt`，`legacy8=False`）。

![语义表示对比](paper/figures/cn/fig01_semantic.png)

*图 2-1 不同语义表示方案在全环与近环上的重建指标对比（来源：`paper/figures/cn/fig01_semantic.png`）*

![多址接入对比](paper/figures/cn/fig02_access.png)

*图 2-2 不同多址接入方案在统一语义框架下的性能对比（来源：`paper/figures/cn/fig02_access.png`）*

| 分组 | 方案名称 | 全环 IoU (%) | 近环 IoU (%) | 参考差值 (全环 pp, 95% CI) | 胜/平/负 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 参考方案 | **RSMA (`NoFB-Rel`)** | **56.154** | **59.023** | 基准（双发 `sm/df = 220/226`） | — |
| 多址对照 | `OMA-TDMA` | 53.422 | 55.425 | +2.7315 [+2.1874, +3.2756] | 37/0/0 |
| 多址对照 | `SDMA` | 53.650 | 57.273 | +2.5032 [+1.9367, +3.0698] | 37/0/0 |
| 多址对照 | `NOMA-2U` | 54.101 | 57.697 | +2.0524 [+1.4852, +2.6195] | 36/0/1 |
| 多址对照 | `Common` | 55.658 | 58.523 | +0.4951 [+0.3067, +0.6835] | 31/0/6 |
| 多址对照 | `Switch` | 55.976 | 58.836 | +0.1774 [+0.0705, +0.2844]（近场 +0.1868） | 25/1/11 |
| 语义对照 | `Full-2D-zlib` | 51.834 | 56.811 | **+4.3198 [+3.6169, +5.0228]** | 36/0/1 |
| 语义对照 | `Box-Only` | 55.036 | 57.158 | +1.1179 [+0.7472, +1.4887] | 33/0/4 |
| 语义对照 | `Hull-Only` | 54.531 | 58.227 | +1.6226 [+1.1815, +2.0638] | 34/0/3 |
| 语义对照 | `Dist-Only` | 55.710 | 58.623 | +0.4431 [+0.2032, +0.6831] | 26/0/11 |
| 语义对照 | `NoFB-NoRel` | 56.667 | 58.515 | −0.5139 [−0.6762, −0.3517]（近场 **+0.5075**） | 3/0/34 |

*表 2-4 统一 37 场景 Part A/B 多址与语义表示配对结果*

分级语义相对 `Full-2D-zlib` 贡献最大单一增益（**+4.3198 pp**）；引入驾驶相关性（`NoFB-Rel` vs. `NoFB-NoRel`）将全环让渡 0.5139 pp 以换取 15 m 近环 **+0.5075 pp（32/1/4）**，符合“保关键安全、舍远端冗余”的设计目标。

#### 2.7.2 统一学习框架多址确认（`main_access`）与负载分层

图 2-3 与表 2-5 展示统一 `NoFB-Rel + BC+PPO K5r` 流程下 37 场景 6 种子的多址确认结果（需说明各多址方案动作空间与单槽计算量并不相同，不声称等计算预算）。

![统一框架多址确认](downlink/audit/main_access/access_cn.png)

*图 2-3 统一框架下四类多址性能与耗时确认（来源：`downlink/audit/main_access/access_cn.png`）*

| 多址方式 | 100J 效用 | 全局 IoU (%) | 近场 IoU (%) | 交付率 (%) | P50 / P95 ms | `RSMA − base` (95% CI, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OMA-TDMA` | 3.6932 | 53.410 | 55.376 | 95.28 | 1.55 / 4.77 | +1.2991 [+1.0493, +1.5489], 37/0/0 |
| `NOMA-2U` | 4.3307 | 54.104 | 57.675 | 93.67 | 2.75 / 6.40 | +0.6616 [+0.4715, +0.8518], 34/0/3 |
| `SDMA` | 4.1489 | 53.593 | 57.205 | 92.11 | 2.94 / 6.62 | +0.8434 [+0.6391, +1.0478], 36/0/1 |
| **`RSMA`** | **4.9923** | **56.202** | **59.015** | **96.97** | 3.44 / 7.57 | — |

*表 2-5 `main_access` 统一框架多址确认结果（37 场景 × 6 种子）*

按服务车辆数 $M$ 分层（$M_t=4$ 固定，表 2-6）可见：随着车辆数从欠载 $M=2$ 增至轻度过载 $M=5$，RSMA 对 SDMA 与 NOMA-2U 的效用优势均**严格单调放大**；在 $M=5$ 时 SDMA 交付率跌至 86.99%、NOMA-2U 跌至 90.75%，而 RSMA 保持在 96.05%。

| 负载状态 ($M_t=4$) | $M$ | 场景/快照 | `OMA` | `NOMA-2U` | `SDMA` | `RSMA` | `RSMA−SDMA` | `RSMA−NOMA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 欠载 ($M<M_t$) | 2 | 3 / 15 | 4.3626 (100.00%) | 5.2363 (100.00%) | 4.9891 (100.00%) | 5.2421 (100.00%) | +0.2530 | +0.0058 |
| 欠载 ($M<M_t$) | 3 | 17 / 85 | 4.0915 (97.87%) | 4.6290 (96.43%) | 4.4501 (96.27%) | 5.1433 (98.34%) | +0.6932 | +0.5143 |
| 满载 ($M=M_t$) | 4 | 10 / 50 | 2.9785 (92.80%) | 3.4812 (92.78%) | 3.2962 (91.61%) | 4.2007 (96.02%) | +0.9045 | +0.7195 |
| 轻度过载 ($M>M_t$) | 5 | 7 / 35 | 3.4598 (94.33%) | 4.4314 (90.75%) | 4.2755 (86.99%) | 5.6494 (96.05%) | **+1.3739** | **+1.2180** |

*表 2-6 按车辆数分层的 `main_access` 100J 效用与交付率*

#### 2.7.3 固定五车阵列规模敏感性分析

在 7 个五车场景（`[33,35,37,41,48,64,85]`，香农容量、数学搜索口径）上截取前 $M_t\in\{4,3,2\}$ 根天线（表 2-7），当过载比 $M/M_t$ 从 1.25 增至 2.50 时，`RSMA − SDMA` 由 +1.1847 扩大至 +1.8504，且在三组下均高于纯公共流 `Common`。

| $M_t$ | 过载比 $M/M_t$ | `RSMA − OMA` | `RSMA − NOMA-2U` | `RSMA − SDMA` | `RSMA − Common` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 1.25 | +2.1252 | +1.2110 | +1.1847 | +0.3078 |
| 3 | 1.67 | +2.0316 | +1.1852 | +1.5489 | +0.2832 |
| 2 | 2.50 | +2.1111 | +1.1430 | +1.8504 | +0.3311 |

*表 2-7 固定五车 7 场景阵列规模敏感性（100J 效用差）*

### 2.8 本章小结

本章完整建立了面向 V2X-Sim 2.0 协同感知的分级语义编解码、CPA 相关性加权、ExtraTrees 预测、`microMix` 不完美 CSI 条件后验、稳健 RZF 与 RSMA/OMA/SDMA/NOMA-2U 信号/SINR/速率模型，并给出了短包有限码长等效信道编解码边界。实验结果验证了无反馈分级语义相对全量压缩的显著增益，以及 RSMA 在多车高负载与少天线场景下的干扰管理优势。

---

## 第三章 基于 BC+PPO 的学习型快速求解器与末槽 QoS 保护

### 3.1 背景与动机

组合数学搜索算法 `RSMA math` 枚举模式、私有用户子集（理论数量达 $2^{N_u}-1$）与功率网格，随着车辆数增至 $M=5$，单槽求解中位耗时达 224.42 ms，远超 1 ms 空口时隙与毫秒级调度预算。本章构建融合行为克隆（BC）预热、无价值头配对近端策略优化（PPO）微调、局部功率赔率细化与末槽字典序保护 `lexico_s5` 的学习型快速求解器。

### 3.2 条件自回归策略网络与 12 维特征建模

策略网络（隐藏宽度 32，激活函数 `Tanh`）输入零填充至 $M_{\max}=5$ 辆车的节点特征矩阵 $\mathbf{X}\in\mathbb{R}^{5\times 12}$ 与对角置零的归一化信道相关性矩阵 $C_{ij} = |\tilde{\mathbf{h}}_i^H \tilde{\mathbf{h}}_j|$。完整 12 维特征定义见表 3-1：

| 维序号 | 特征含义 | 归一化 / 计算公式 |
| :---: | :--- | :--- |
| 0 | 车辆有效标志 | `1`（补齐位为 `0`） |
| 1 | 待升级目标数 | $|\mathcal{K}_u|/10$（仅计 $l_{uk}<2,\ r_{uk}>0$ 且正增益目标） |
| 2 | 待升级总预测收益 | $8\sum_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, \Delta\widehat{U}_{\mathrm{hull}})$ |
| 3 | 待升级框预测总收益 | $8\sum_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, 0)$ |
| 4 | 最大单目标预测收益 | $25\max_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, \Delta\widehat{U}_{\mathrm{hull}})$ |
| 5 | 最优等级剩余总比特 | $\sum \mathrm{rem}_{uk}(j^*)/4000$ |
| 6 | 已接收残片总比特 | $\sum \mathrm{parts}_{uk}(j^*)/500$ |
| 7 | 归一化估计信道 SNR | $(10\log_{10}(P_T\|\mathbf{h}_u\|^2/N_0) - 40)/20$ |
| 8 | 与他车最大信道相关性 | $\max_{j\ne u} C_{uj}$ |
| 9 | 与他车平均信道相关性 | $\operatorname{mean}_{j\ne u} C_{uj}$ |
| 10 | 跨车共享待升级目标比例 | $|\{k\in\mathcal{K}_u:\mathrm{count}(k)>1\}|/\max(|\mathcal{K}_u|, 1)$ |
| 11 | 归一化时隙进度 | $t/4,\ t\in\{0,1,2,3,4\}$ |

*表 3-1 策略网络 12 维节点特征定义*

为自然表达混合离散—连续动作空间（模式 $m\in\{C,P,M\}$、非空私有子集 $\mathcal{S}$、连续功率潜变量 $\mathbf{z}=(z_0,z_1,\dots,z_5)$），策略网络（`hppo_gae.py`）先通过共享编码器生成有效车辆嵌入 $\mathbf{f}_u = \phi_{\mathrm{enc}}(\mathbf{x}_u)\cdot x_{u,0}\in\mathbb{R}^{24}$ 与全局池化向量 $\bar{\mathbf{f}} = \frac{1}{N_u}\sum_{u=1}^{5}\mathbf{f}_u$。基于活跃掩码 $a_u = \mathbf{1}[x_{u,1} > 0]$ 与有效异车对掩码 $\mathrm{valid}_{ij} = a_i a_j \mathbf{1}[i\ne j]$，定义信道兼容性与 4 维全局上下文特征：

$$\mathrm{compat}_{ij} = (1 - C_{ij})\,\mathrm{valid}_{ij},\qquad \mathbf{c}_{\mathrm{ctx}} = \left[\frac{N_u}{5},\;\frac{1}{5}\sum_u a_u,\;\max_{i,j}\mathrm{compat}_{ij},\;\frac{\sum_{i,j}\mathrm{compat}_{ij}}{\max\!\left(\sum_{i,j}\mathrm{valid}_{ij}, 1\right)}\right].$$

记全部 31 个非空私有子集指示矩阵为 $\mathbf{U}\in\{0,1\}^{31\times 5}$，子集基数为 $c_{\mathcal{S}} = \sum_{u\in\mathcal{S}} 1$，则子集池化向量、组内平均信道相关性以及单车相对已选子集的平均相关性分别为：

$$\mathbf{g}_{\mathcal{S}} = \frac{1}{c_{\mathcal{S}}}\sum_{u\in\mathcal{S}}\mathbf{f}_u,\qquad \mathrm{pair}_{\mathcal{S}} = \frac{\sum_{i,j\in\mathcal{S},\,i\ne j} C_{ij}}{\max\!\left(c_{\mathcal{S}}(c_{\mathcal{S}}-1), 1\right)},\qquad \mathrm{link}_{u,\mathcal{S}} = \frac{1}{c_{\mathcal{S}}}\sum_{j\in\mathcal{S}} C_{uj}.$$

各条件自回归输出头按如下分解生成联合动作分布（屏蔽含无需求车辆的子集，logit 置 $-10^9$）：

$$\pi_\theta(a \mid s) = \pi_\theta(m \mid s)\cdot \pi_\theta(\mathcal{S} \mid s, m)^{\mathbf{1}[m\ne C]}\cdot \mathcal{N}\!\left(\mathbf{z};\, \boldsymbol{\mu}_\theta(s, m, \mathcal{S}),\, \operatorname{diag}(\boldsymbol{\sigma}_\theta^2)\right),$$

其中公共/私有功率均值由 $\mu_\alpha = \phi_\alpha(\bar{\mathbf{f}}, \mathbf{g}_{\mathcal{S}}, \mathbf{e}_m, c_{\mathcal{S}}/5, \mathrm{pair}_{\mathcal{S}})$ 和 $\mu_u = \phi_p(\mathbf{f}_u, \mathbf{g}_{\mathcal{S}}, \mathbf{e}_m, \mathrm{link}_{u,\mathcal{S}})$ 给出，对数标准差参数裁剪至 $[-4, 1]$。对应的带掩码联合对数概率与三项熵正则定义为：

$$\log \pi_\theta(a\mid s) = \log \pi_\theta(m\mid s) + \mathbf{1}[m\ne C]\log \pi_\theta(\mathcal{S}\mid s,m) - \sum_{d=0}^{5} M_d(a)\left[\frac{(z_d-\mu_d)^2}{2\sigma_d^2} + \log\sigma_d\right],$$

$$H_{\mathrm{mode}} = -\sum_m p_m\log p_m,\qquad H_{\mathrm{group}} = -\mathbf{1}[m\ne C]\sum_{\mathcal{S}} p_{\mathcal{S}}\log p_{\mathcal{S}},\qquad H_{\mathrm{pow}} = \sum_{d=0}^{5} M_d(a)\log\sigma_d.$$

连续潜变量 $\mathbf{z}$ 到公共/私有流归一化功率占比的映射公式为：

$$p_0 = \begin{cases} 1, & m = C,\\ 0, & m = P,\\ \sigma(z_0) = \dfrac{1}{1+e^{-z_0}}, & m = M, \end{cases}\qquad p_i = (1 - p_0)\frac{\exp(z_i)}{\sum_{u\in\mathcal{S}}\exp(z_u)}\quad (i\in\mathcal{S}).$$

### 3.3 BC 预热、无价值头配对 PPO 与末槽保护

#### 3.3.1 行为克隆（BC）损失函数

在 35 个训练快照上离线运行数学教师生成示范轨迹，使用 `Adam(lr=0.003, batch=128, epochs=50)` 最小化混合监督损失：

$$\mathcal{L}_{\mathrm{BC}} = \mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{\mathrm{mode}}, m^*) + \mathbf{1}[m^*\ne C]\,\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{\mathrm{group}}, \mathcal{S}^*) + \frac{0.35}{B}\sum_{b=1}^{B}\left\|\mathbf{M}(a_b^*)\odot \operatorname{SmoothL1}(\boldsymbol{\mu}_b, \mathbf{z}_b^*)\right\|_1,$$

其中掩码 $\mathbf{M}(a)$ 仅激活混合流的 $z_0$ 及 $|\mathcal{S}|>1$ 时被选中用户的 $z_i$。

#### 3.3.2 无价值头配对 PPO 微调目标

为规避小样本下独立价值网络（critic）估计方差过大的问题，在同一状态 $s_t$ 与信道实现下成对运行采样后缀轨迹与贪心参考后缀轨迹，构造标准化配对优势：

$$A_t^{\mathrm{raw}} = 10\sum_{\tau=t}^{5}\left(U_\tau^{\mathrm{sample}} - U_\tau^{\mathrm{ref}}\right),\qquad A_t = \frac{A_t^{\mathrm{raw}} - \bar{A}}{\operatorname{std}(A^{\mathrm{raw}}) + 10^{-6}}.$$

采用带三项熵正则的裁剪 PPO 目标 [12]（`clip=[0.8, 1.2]`，24 批 × 24 回合 × 4 步，`lr=1e-4`，梯度裁剪上限 `1.0`）：

$$\max_\theta\ \mathbb{E}\!\left[\min\!\left(q_t A_t,\; \operatorname{clip}(q_t, 0.8, 1.2) A_t\right)\right] + 0.01\,H_{\mathrm{mode}} + 0.005\,H_{\mathrm{group}} + 0.001\,H_{\mathrm{pow}},$$

其中重要性采样比为 $q_t = \pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$。图 3-1 为训练日志曲线。

![训练曲线](paper/figures/cn/fig10_training.png)

*图 3-1 BC 预热与无价值头配对 PPO 训练曲线（来源：`paper/figures/cn/fig10_training.png`）*

#### 3.3.3 在线候选评估、功率赔率细化与末槽字典序保护

在线推理强制保留纯公共候选 `C` 及至多 $K-1$ 个高概率非公共候选（`K2r` / `K5r`）。当胜出动作为混合流 `M` 时，测试赔率缩放 $s_p \in \{0.5, 2.0\}$ 并保留原比例 $s_p=1.0$ 比较：

$$\alpha'(s_p) = \frac{s_p\,\alpha}{1 - \alpha + s_p\,\alpha}.$$

开启末槽 QoS 保护（`lexico_s5`）时，仅在第 5 槽（$t=4$）允许预测非正的基础框参与装包，按三级字典序最大化候选动作：

$$\arg\max_{a}\ \bigl(\text{预期完成的关键基础框数},\ \text{预期驾驶效用增益},\ \text{残片推进进度}\bigr).$$

需注意功率细化阶段在两个备选功率间仍按常规收益与进度择优，随后由保护逻辑校验完成的关键基础框数不低于初选。

**算法 3-1　`K5r` 学习型候选评估、功率赔率细化与 `lexico_s5` 末槽保护推理流程**

```text
输入：快照车辆组 g、5 槽信道实现 {(H_t, G_t, post_t)}_{t=0..4}、语义预测器 model、
      冻结策略网络 net、候选上限 K (2 或 5)、是否启用细化 refine_flag、是否启用保护 use_lex
输出：5 槽动作轨迹 {act_t}、更新后的语义状态 st 与统计指标

1: 初始化空接收状态 st = empty(g)，分片账本 led = {}
2: for t = 0 to 4 do
3:     if t == 0 then encode(model, g)                          // 首槽执行一次 NoFB 特征预测与语义编码
4:     x <- observe(g, st, H_t, t)                              // 构造 5×12 节点特征与信道相关性矩阵 C
5:     if x is None then act <- None; continue
6:     (h, var, S) <- post_t(g, H_t, e=0.02, rng(g, t))         // 生成后验均值、方差与 24 个后验样本
7:     (c_0, w_0) <- eval_common_cand(h, var, S)                // 强制保留纯公共候选 C
8:     cs <- [c_0]; ws <- [w_0]; ps <- [None]
9:     for (j, z) in learned_topk(net, x, K) do                // 策略网络输出前 K-1 个高概率非公共候选
10:        (p, ids) <- power_map(j, z, |g|)                     // 映射为公共/私有归一化功率占比
11:        m <- 'M' if j > 31 else 'P'
12:        (c_i, w_i) <- eval_pm_cand(h, var, S, p, ids, m)     // 稳健 RZF 波束、公共波束与 10% 下分位容量
13:        cs.append(c_i); ws.append(w_i); ps.append(p)
14:    end for
15:    act <- select(g, st, 'CPM', cs, lexico=(use_lex and t==4))
16:    if act is not None and refine_flag and act.mode == 'M' then
17:        q <- tile(ps[act.idx], 2); q[:, 0] *= [0.5, 2.0]; q <- normalize(q)
18:        (act_r, w_r) <- eval_and_select_refined(g, st, h, var, S, q, act.ids)
19:        if use_lex and t == 4 then                           // 末槽保护：不降低预计完成的关键基础框数
20:            if count_crit_done(act_r, st) >= count_crit_done(act, st) then (act, w) <- (act_r, w_r)
21:        else if act_r.score > act.score then (act, w) <- (act_r, w_r)
22:    end if
23:    wire(g, act)                                             // 按 >HHH 48 bit 头封装字节流
24:    (st, led) <- apply(st, led, act, 'CPM', w, G_t, t)       // 真实信道 G_t 解码与账本更新
25: end for
```

### 3.4 求解器对比、时延扩展与联合消融分析

#### 3.4.1 37 场景 Part C 求解器对比（原始未加速计时）

![求解器性能对比](paper/figures/cn/fig04_solvers.png)

*图 3-2 不同求解器在 37 场景下的效用与关键交付率对比（来源：`paper/figures/cn/fig04_solvers.png`）*

![求解器时延扩展](paper/figures/cn/fig05_latency.png)

*图 3-3 数学搜索与学习型求解器随车辆数增加的耗时扩展曲线（来源：`paper/figures/cn/fig05_latency.png`）*

| 方案 | 模式 | 100J | 双发 % | 私有有效 % | P50 / P95 ms | `DW_s5%` | `DW_car5%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Common` | `orig / lexico_s5` | 4.7566 / 4.7557 | 0 / 0 | 0 / 0 | 0.39/2.90 · 0.41/2.91 | 95.45 / 98.88 | 85.49 / 97.17 |
| `RSMA math` | `orig / lexico_s5` | 4.9812 / 4.9778 | 40.22 / 39.68 | 25.72 / 25.67 | 21.48/234.32 · 21.73/231.98 | 97.06 / 99.87 | 89.38 / 99.47 |
| `heur95_K5r` | `orig / lexico_s5` | 4.9500 / 4.9490 | 37.62 / 37.95 | 18.03 / 18.21 | 1.52/4.17 · 1.53/4.24 | 96.74 / 99.69 | 88.50 / 98.94 |
| `bc_K5r` | `orig / lexico_s5` | 4.9800 / 4.9791 | 40.63 / 41.06 | 23.01 / 23.01 | 3.13/5.93 · 3.16/5.90 | 96.95 / 99.78 | 89.09 / 99.35 |
| `pair_v2_K2r` | `orig / lexico_s5` | 4.9579 / 4.9563 | 34.05 / 34.00 | 16.10 / 16.08 | 2.21/4.93 · 2.23/5.01 | 96.86 / 99.67 | 88.91 / 99.03 |
| **`pair_v2_K5r`** | **`orig / lexico_s5`** | **4.9923 / 4.9914** | 41.66 / 41.98 | 22.73 / 22.78 | **3.15/5.93 · 3.18/5.93** | **96.97 / 99.76** | **89.14 / 99.17** |

*表 3-2 统一 37 场景 Part C 求解器性能（`pair_v2_K5r` 全环/近环为 56.202%/59.015% 与 56.197%/59.008%，`lexico_s5` 交付 13,420/13,452）*

37 场景配对检验（`orig`, `100J`）：`pair_v2_K5r - Common` `+0.2357 [+0.1617, +0.3097]`（35/1/1）；`pair_v2_K5r - heur95_K5r` `+0.0423 [+0.0108, +0.0739]`（26/2/9）；`pair_v2_K5r - pair_v2_K2r` `+0.0344 [+0.0137, +0.0551]`（26/2/9）；`pair_v2_K5r - RSMA math` `+0.0111 [-0.0126, +0.0347]`（21/1/15，未做等效性检验）；**`pair_v2_K5r - bc_K5r` `+0.0123 [-0.0001, +0.0248]`（19/1/17，`sign_p=0.8679`, `wilc_p=0.1126`），置信区间跨零，尚不足以证实 PPO 微调相对纯 BC 具有单独统计学显著收益**。

分车数原始 P50/P95 耗时：`RSMA math` 2/3/4/5 车为 `7.53/9.34`、`17.58/20.62`、`57.15/62.38`、`224.42/248.26 ms`；`pair_v2_K5r` 为 `2.85/5.12`、`2.98/5.37`、`3.24/6.10`、`3.41/6.65 ms`（整体加速 **6.82×**，5 车加速 **65.8×**）。

#### 3.4.2 末槽保护与独立 6 种子联合消融

`pair_v2_K5r` 下 `lexico_s5 - orig` 的效用变化为 $\Delta U = -0.0010\ [-0.0039, +0.0020]$，而 `DW_s5%` 提升 **+2.5597 pp**（`[+1.1849, +3.9345]`，18/18/1），`DW_car5%` 提升 **+9.0106 pp**（`[+4.8398, +13.1815]`，18/18/1）。图 3-4 至图 3-6 展示末槽保护、联合消融与双流激活结构。

![末槽 QoS 保护](paper/figures/cn/fig06_qos.png)

*图 3-4 `lexico_s5` 末槽保护对关键目标与整车交付率的提升（来源：`paper/figures/cn/fig06_qos.png`）*

![联合消融](paper/figures/cn/fig03_joint.png)

*图 3-5 独立 6 种子联合消融对比（来源：`paper/figures/cn/fig03_joint.png`）*

![双流激活与交付](paper/figures/cn/fig11_streams.png)

*图 3-6 RSMA 双流激活与有效交付结构（来源：`paper/figures/cn/fig11_streams.png`）*

表 3-3 为独立 6 种子联合消融（加速计时批次，切勿与表 3-2 原始耗时横比）。37 场景上 `full_nofb - switch` 为 **`+0.11318 [+0.07279, +0.15358]`**（28/2/7，$p=0.00051$），全局 `+0.24854 pp`、近场 `+0.25048 pp`、交付 `+0.40761 pp`；相对 `sdma` `+0.84342`（36/0/1）；相对 `full_lvl4` `+1.43387`（36/0/1，全局 `+4.51608 pp`）。

| 数据集 | 独立训练方案 | 100J | 全局 % | 近场 % | 关键交付 % | 双发/双收 | P50/P95 ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DEV（3,150 槽） | `full_nofb` | 4.96113 | 54.0414 | 57.0772 | 96.804 | 1230/1209 | 2.111/4.632 |
| DEV（3,150 槽） | `switch` | 4.87517 | 53.8794 | 56.8633 | 96.606 | 0/0 | 1.869/4.295 |
| DEV（3,150 槽） | `sdma` | 4.07424 | 51.1418 | 54.9381 | 92.376 | 0/0 | 1.810/4.147 |
| DEV（3,150 槽） | `full_lvl4` | 3.32346 | 48.5566 | 54.2770 | 73.698 | 835/813 | 1.941/5.584 |
| 37 场景（5,550 槽） | **`full_nofb`** | **4.99231** | **56.2016** | **59.0153** | **96.974** | 2312/2257 | 2.000/3.831 |
| 37 场景（5,550 槽） | `switch` | 4.87912 | 55.9531 | 58.7648 | 96.432 | 0/0 | 1.747/3.531 |
| 37 场景（5,550 槽） | `sdma` | 4.14889 | 53.5925 | 57.2052 | 92.105 | 0/0 | 1.688/3.367 |
| 37 场景（5,550 槽） | `full_lvl4` | 3.55844 | 51.6855 | 56.6262 | 78.040 | 1529/1470 | 1.833/5.000 |

*表 3-3 独立 6 种子联合消融结果（`orig`, $K=5$, 加速计时）*

### 3.5 本章小结

本章完整给出学习型快速求解器的 12 维特征、条件自回归分解、BC/PPO 目标函数、功率赔率细化与末槽 `lexico_s5` 保护公式，并在 37 场景及独立 6 种子联合消融上验证了整体加速效果、双流分拆收益与交付率提升，同时严谨界定了 PPO 独立收益跨零的归因边界。

---

## 第四章 有限码长可靠性与 10 ms 关键语义交付条件可行域

### 4.1 背景与动机

在单时隙 $n=144$ 次复信道使用的短包区间内，香农公式会高估可达比特数并造成严重误块。此外，面向 10 ms / 99% 等级目标的评估必须将计算耗时、空口时长、ACK 反馈等待与切换开销串行计入总时延。本章在第二章短包编解码边界公式基础上，完成事件预算、联合错误概率、互斥交付账本、端到端串行预算及条件可行域推导。

### 4.2 事件预算、联合错误概率与残余误块公式

记候选私有用户集为 $\mathcal{S}$，实际公共或私有载荷涉及的用户并集为 $\mathcal{R}$，实际有私有包的用户集为 $\mathcal{P}$。规划与接收阶段将单槽总目标错误预算 $10^{-5}$ 均分给对应解码事件：

$$m_{\mathrm{plan}} = \mathbf{1}_{C,M} N_u + |\mathcal{S}|,\qquad m_{\mathrm{rx}} = \mathbf{1}[B_c > 0]|\mathcal{R}| + |\mathcal{P}|,\qquad \varepsilon_i = \frac{10^{-5}}{m}\quad (m > 0).$$

若每项事件真实差错概率满足预算，则并集界给出 $\Pr\!\left(\bigcup_i E_i\right) \le \sum_i \varepsilon_i = 10^{-5}$。对车辆 $u$ 而言，因私有解码以公共流 SIC 成功消除为前提，联合错误概率满足：

$$p_{u,\mathrm{joint}} = p_{u,c} + (1 - p_{u,c})\,p_{u,p\mid c} \le p_{u,c} + p_{u,p\mid c}.$$

对通过门限的事件集合 $\mathcal{A}$，按第 2.5.3 节反解的 $\widehat{\varepsilon}_i$ 分别统计期望残余错误数与单事件最大值：

$$S_{\mathrm{BLER}} = \sum_{i\in\mathcal{A}} \widehat{\varepsilon}_i,\qquad M_{\mathrm{BLER}} = \max_{i\in\mathcal{A}} \widehat{\varepsilon}_i.$$

此外，记需求 $k\in\mathcal{D}$ 首次完整解码收到等级 1 或 2 的时刻为 $\tau_k = \min\{T_t : L_{kt}\in\{1,2\}\}$（未完成取 $\infty$），则截止时间 $D$ 下的违约率、交付率、逐车全收率及按时条件均时定义为：

$$\widehat{p}_{\mathrm{vio}}(D) = \frac{1}{|\mathcal{D}|}\sum_{k\in\mathcal{D}} \mathbf{1}[\tau_k > D],\qquad \widehat{R}(D) = 1 - \widehat{p}_{\mathrm{vio}}(D),$$

$$R_{\mathrm{car}}(D) = \frac{1}{|\mathcal{V}_+|}\sum_{u\in\mathcal{V}_+} \mathbf{1}\!\left[\max_{k\in\mathcal{D}_u}\tau_k \le D\right],\qquad \overline{T}_{\mathrm{ok}} = \frac{\sum_{k:\tau_k\le D}\tau_k}{|\{k:\tau_k\le D\}|}.$$

所有需求互斥归入五类：

$$N_{\mathrm{req}} = N_{\mathrm{ok}} + N_{\mathrm{late}} + N_{\mathrm{dec}} + N_{\mathrm{frag}} + N_{\mathrm{unsched}}.$$

### 4.3 串行时延、反馈开销与 10 ms 处理预算充分条件

串行端到端评估累加第 $t$ 槽实测在线决策耗时 $c_t$、1 ms 空口时间、相邻槽间固定可靠 ACK 额外等待 $a$ 与未建模开销 $h$：

$$T_m = \sum_{t=1}^{m} c_t + m + (m - 1)a + h,\qquad B_m = 10 - m - (m - 1)a - h.$$

在 10 ms 截止时间下，若各槽等耗时 $c$，最多可完成的时隙数为：

$$m = \min\!\left(5,\, \left\lfloor \frac{10 + a - h}{1 + c + a} \right\rfloor\right).$$

在 `deadline3`（取 $a=0, h=0$）中，截止效用 $J_D$ 与时间平均积分效用定义为：

$$\ell(D) = \max\!\left(\{0\}\cup\{t : T_t \le D\}\right),\qquad J_D = U_{\ell(D)},\qquad \bar{U}_D = \frac{1}{D}\int_0^D U(t)\,dt.$$

以第一个额外错误为界，结合每槽通过事件 BLER 之和 $b_t$ 得到保守违约风险估计：

$$\widehat{P}_{\mathrm{vio}} \lesssim 1 - \frac{\sum_i I_i}{N} + \frac{1}{N}\sum_{i:I_i=1} \min\!\left(1,\, \sum_{t=1}^{m_i} b_{i,t}\right).$$

令截至槽 $m$ 的门限交付比例为 $F_m$，按需求加权的累计计算超预算频率为 $q_m$，残余误块项为 $\delta_m$，由并集界得到 10 ms / 99% 目标的**充分条件**：

$$(1 - F_m) + q_m + \delta_m \le 0.01.$$

若需在独立同分布伯努利假设下以零失败证明单侧 95% 置信上限低于 $10^{-5}$，则样本数需满足：

$$p_U = 1 - 0.05^{1/N} < 10^{-5} \implies N \ge \frac{\ln 0.05}{\ln(1 - 10^{-5})} \approx 299{,}572.$$

### 4.4 仿真结果与分析

#### 4.4.1 全有限码长对齐验证（`urllc_joint_dev6` 与 `urllc_joint_confirm37`）

![有限码长交付对比](paper/figures/cn/fig07_fbl.png)

*图 4-1 SS / SF / FF 三种规划—评估口径下的交付率与效用对比（来源：`paper/figures/cn/fig07_fbl.png`）*

| 数据集 | 组合 | 成功 / 总数 | 违约 % | 全收 % | 100J | 公/私通过 % | 最大 BLER (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DEV（21 场景） | `K5r/SS` | 8,601/8,604 | 0.03 | 99.84 | 4.9608 | 96.50 / 90.35 | — |
| DEV（21 场景） | `K5r/SF` | 7,537/8,604 | **12.40** | 80.23 | 3.7295 | 65.85 / 32.87 | 4.79e-06 / 7.86e-06 |
| DEV（21 场景） | **`K5r/FF`** | **8,595/8,604** | **0.10** | **99.51** | **4.9062** | **96.95 / 90.32** | 4.59e-06 / 4.26e-06 |
| 37 场景确认 | `K5r/SS` | 13,420/13,452 | 0.24 | 99.17 | 4.9912 | 97.38 / 89.92 | — |
| 37 场景确认 | `K5r/SF` | 12,452/13,452 | **7.43** | 86.55 | 3.9849 | 69.08 / 37.63 | 3.32e-06 / 8.30e-06 |
| 37 场景确认 | **`K5r/FF`** | **13,417/13,452** | **0.26** | **99.12** | **4.8900** | **97.35 / 89.68** | 4.21e-06 / 6.38e-06 |

*表 4-1 `urllc_joint_dev6` 与 `urllc_joint_confirm37` 纯空口有限码长双侧对齐结果（`lexico_s5`）*

#### 4.4.2 串行截止时间与计算盈亏平衡

在 37 场景确认集（`K5r/FF`）中，串行 10 ms 平均交付率为 **45.98%**（范围 `14.47%–74.55%`，平均违约率 **54.02%**），20 ms 为 **87.75%**，50 ms 为 **99.60%**。开发集 `deadline3`（加速计时，3 轮交错）结果见图 4-2 与表 4-2。

![截止时间交付率](paper/figures/cn/fig08_deadlines.png)

*图 4-2 开发集 `deadline3` 串行截止时间交付率（来源：`paper/figures/cn/fig08_deadlines.png`）*

| 求解器 | 5 ms (%) | 10 ms (%) | 20 ms (%) | 50 ms (%) | CPU P50 / P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Common` | 64.44 | 97.44 | 99.72 | 99.72 | 0.48 / 2.88 |
| `heur95` | 55.42 | 88.87 | 99.60 | 100.00 | 1.11 / 3.73 |
| `RSMA math` | 0.00 | 1.32 | 28.61 | 50.30 | 20.43 / 114.31 |
| `BC` | 34.96 | 79.30 | 97.91 | 99.93 | 2.36 / 5.57 |
| `K2r` | 39.18 | 81.14 | 98.49 | 99.92 | 2.17 / 5.24 |
| `K5r` | 36.11 | 79.99 | 97.78 | 99.97 | 2.38 / 5.50 |

*表 4-2 开发集 `deadline3` 串行截止时间交付率*

10 ms 预算下，仅将学习端 CPU 耗时压缩至原值的 **67.92%**（`K2r`）或 **64.88%**（`K5r`，约 1.54 ms P50）即可追平 `heur95`。

#### 4.4.3 10 ms 条件可行域与五轮 ACK 敏感性原型回放

![处理预算与可行域](paper/figures/cn/fig09_budget.png)

*图 4-3 处理预算与可行域边界（来源：`paper/figures/cn/fig09_budget.png`）*

![条件可行域详情](downlink/audit/urllc_region_dev/region.png)

*图 4-4 开发集 `urllc_region_dev` 违约率代理与累计计算预算（来源：`downlink/audit/urllc_region_dev/region.png`）*

开发集纯空口累计关键交付率（表 4-3）、ACK 反馈预算（表 4-4）及种子 0 五轮原型回放（表 4-5）表明：

| 策略 | 1 槽 (%) | 2 槽 (%) | 3 槽 (%) | 4 槽 (%) | 5 槽 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 末槽保护 | 73.09 | 89.23 | 94.06 | 95.78 | 99.90 |
| **持续保护 BC+PPO** | **84.43** | **99.14** | **100.00** | **100.00** | **100.00** |
| 公共流至收齐 | 80.61 | 96.65 | 98.95 | 99.51 | 99.65 |
| 启发式至收齐 | 83.75 | 98.26 | 99.72 | 99.72 | 99.72 |

*表 4-3 开发集不同策略 1–5 槽纯空口累计关键交付率（FF 口径）*

| ACK 时延 $a$ | 2 槽预算 $B_2$ / 单槽均值 | 3 槽预算 $B_3$ / 单槽均值 |
| :---: | :---: | :---: |
| 0 ms | 8.0 ms / 4.000 ms | 7.0 ms / 2.333 ms |
| 0.2 ms | 7.8 ms / 3.900 ms | 6.6 ms / 2.200 ms |
| 0.5 ms | 7.5 ms / 3.750 ms | 6.0 ms / 2.000 ms |

*表 4-4 10 ms 截止时间下不同 ACK 时延对应的计算预算*

| 原型方案 | 0 ms (%) | 0.2 ms (%) | 0.5 ms (%) |
| :--- | :---: | :---: | :---: |
| 持续保护原版 | 94.00 / 93.10 | 93.31 / 92.12 | 92.57 / 91.63 |
| 持续保护加速版 | **96.93 / 95.75** | **95.69 / 94.98** | **95.01 / 94.00** |
| 公共流快通道原版 | 99.50 / 99.02 | 99.44 / 99.02 | 99.21 / 98.74 |
| 公共流快通道加速版 | 99.41 / 98.54 | 99.39 / 98.54 | 99.25 / 98.54 |

*表 4-5 种子 0 五轮原型回放 10 ms 按时率（均值 / 最低值）*

加速版持续保护前两槽计算 P50/P95 为 `5.040/7.887 ms`，前三槽为 `6.606/10.027 ms`；理想计算与空口重叠上界为 `7,090/7,170 = 98.88%`。因此，本文仅界定 **10 ms / 99% 的条件可行域**，不宣称当前 CPU 软件原型已达到标准级 URLLC。

### 4.5 本章小结

本章完整推导了短包有限码长事件预算、联合错误概率上界、互斥交付账本、串行端到端时延及处理预算充分条件，并通过双侧对齐与 ACK 敏感性原型回放明确了从纯空口 99.74% 迈向端到端 10 ms / 99% 所需的计算压缩门槛。

---

## 第五章 总结与展望

### 5.1 工作总结

1. **分级语义编解码与 RSMA 协同有效**：在 V2X-Sim 2.0 的 37 场景补充验证中，`NoFB-Rel` 较 `Full-2D-zlib` 提升全环 IoU **4.3198 pp**，并在近场环较 `NoFB-NoRel` 提升 **0.5075 pp**；统一框架确认下 RSMA 在效用（4.9923）、全环/近环重建与交付率（96.97%）上全面优于 OMA-TDMA、NOMA-2U 与 SDMA，且优势随车辆数增加（$M=5$）与天线数减少（$M_t=2$）单调放大。
2. **学习型求解显著降时并保持效用**：`pair_v2_K5r` 相对数学搜索整体提速 **6.82 倍**、5 车场景提速 **65.8 倍**；`lexico_s5` 末槽保护使关键交付率升至 **99.76%**、整车全交付率升至 **99.17%**。PPO 相对纯 BC 的独立增量（`+0.0123`，95% CI `[-0.0001, +0.0248]`）跨零，总体增益归因于联合流程与保护规则。
3. **短包 FBL 对齐与条件可行域清晰界定**：双侧有限码长对齐（`FF`）避免了香农失配导致的 7.43%–12.40% 违约率，维持 99.74% 纯空口交付与 $10^{-5}$ 量级以内单事件 BLER；串行 10 ms 平均交付率受 CPU 耗时制约仍为 45.98%，通过条件可行域分析明确了 2–3 槽下 2.0–4.0 ms/槽的推理预算门槛。

### 5.2 局限性与工作展望

- **实体信道编解码与硬件加速**：后续可引入真实 LDPC/Polar 码字级 BLER 仿真，并在 C++/TensorRT/FPGA 平台上验证端到端 10 ms / 99% 达标能力。
- **协议位图与闭环感知**：在公共包头中显式计入分片级位图与 HARQ 反馈开销，并将理想标注关联替换为端到端 3D 目标检测器与实测 V2X 信道。
- **更大规模独立盲测**：针对零失败 $10^{-5}$ 错误率 95% 置信认证所需的约 30 万次独立试验门槛，后续可在完全未触碰的新数据集上开展扩大验证。

---

## 参考文献

[1] Y. Mao, O. Dizdar, B. Clerckx, R. Schober, P. Popovski, and H. V. Poor, "Rate-splitting multiple access: Fundamentals, survey, and future research trends," *IEEE Communications Surveys & Tutorials*, vol. 24, no. 4, pp. 2073–2126, 4th Quart. 2022. DOI: `10.1109/COMST.2022.3191937`. https://collaborate.princeton.edu/en/publications/rate-splitting-multiple-access-fundamentals-survey-and-future-res/

[2] B. Clerckx, Y. Mao, E. A. Jorswieck, J. Yuan, D. J. Love, E. Erkip, and D. Niyato, "A primer on rate-splitting multiple access: Tutorial, myths, and frequently asked questions," *IEEE Journal on Selected Areas in Communications*, vol. 41, no. 5, pp. 1265–1308, May 2023. DOI: `10.1109/JSAC.2023.3242718`.

[3] B. Clerckx, Y. Mao, Z. Yang, M. Chen, A. Alkhateeb, L. Liu, M. Qiu, J. Yuan, V. W. S. Wong, and J. Montojo, "Multiple access techniques for intelligent and multifunctional 6G: Tutorial, survey, and outlook," *Proceedings of the IEEE*, vol. 112, no. 7, pp. 832–879, Jul. 2024. DOI: `10.1109/JPROC.2024.3409428`.

[4] H. Joudeh and B. Clerckx, "Sum-rate maximization for linearly precoded downlink multiuser MISO systems with partial CSIT: A rate-splitting approach," *IEEE Transactions on Communications*, vol. 64, no. 11, pp. 4847–4861, Nov. 2016. DOI: `10.1109/TCOMM.2016.2603991`.

[5] B. Clerckx, Y. Mao, R. Schober, E. A. Jorswieck, D. J. Love, J. Yuan, L. Hanzo, G. Y. Li, E. G. Larsson, and G. Caire, "Is NOMA efficient in multi-antenna networks? A critical look at next generation multiple access techniques," *IEEE Open Journal of the Communications Society*, vol. 2, pp. 1310–1343, 2021. DOI: `10.1109/OJCOMS.2021.3084799`.

[6] Y. Xu, Y. Mao, O. Dizdar, and B. Clerckx, "Rate-splitting multiple access with finite blocklength for short-packet and low-latency downlink communications," *arXiv preprint arXiv:2105.06198*, 2022. DOI: `10.48550/arXiv.2105.06198`. https://arxiv.org/abs/2105.06198

[7] Y. Polyanskiy, H. V. Poor, and S. Verdú, "Channel coding rate in the finite blocklength regime," *IEEE Transactions on Information Theory*, vol. 56, no. 5, pp. 2307–2359, May 2010. DOI: `10.1109/TIT.2010.2043769`. https://collaborate.princeton.edu/en/publications/channel-coding-rate-in-the-finite-blocklength-regime/

[8] H. Xie, Z. Qin, G. Y. Li, and B.-H. Juang, "Deep learning enabled semantic communication systems," *IEEE Transactions on Signal Processing*, vol. 69, pp. 2663–2675, 2021. DOI: `10.1109/TSP.2021.3071210`.

[9] Y. Hu, S. Fang, Z. Lei, Y. Zhong, and S. Chen, "Where2comm: Communication-efficient collaborative perception via spatial confidence maps," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022. DOI: `10.48550/arXiv.2209.12836`. https://arxiv.org/abs/2209.12836

[10] Y. Li, D. Ma, Z. An, Z. Wang, Y. Zhong, S. Chen, and C. Feng, "V2X-Sim: Multi-agent collaborative perception dataset and benchmark for autonomous driving," *IEEE Robotics and Automation Letters*, vol. 7, no. 4, pp. 10914–10921, Oct. 2022. DOI: `10.48550/arXiv.2202.08449`. https://arxiv.org/abs/2202.08449

[11] L. Huang, S. Bi, and Y.-J. A. Zhang, "Deep reinforcement learning for online computation offloading in wireless powered mobile-edge computing networks," *IEEE Transactions on Mobile Computing*, 2020 (arXiv:1808.01977v6). https://arxiv.org/html/1808.01977v6

[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," *arXiv preprint arXiv:1707.06347*, 2017. DOI: `10.48550/arXiv.1707.06347`. https://arxiv.org/abs/1707.06347

[13] A. Z. Ren, J. Lidard, L. L. Ankile, A. Simeonov, P. Agrawal, A. Majumdar, B. Burchfiel, H. Dai, and M. Simchowitz, "Diffusion policy policy optimization," *arXiv preprint arXiv:2409.00588*, 2024. DOI: `10.48550/arXiv.2409.00588`. https://arxiv.org/abs/2409.00588

[14] ITU-R, "Minimum requirements related to technical performance for IMT-2020 radio interface(s)," Report ITU-R M.2410-0, Nov. 2017. https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-M.2410-2017-PDF-E.pdf

[15] 3GPP, "Service requirements for enhanced V2X scenarios (Release 18)," 3GPP TS 22.186 V18.0.1, 2024. https://www.etsi.org/deliver/etsi_ts/122100_122199/122186/18.00.01_60/ts_122186v180001p.pdf

[16] L. Dai, B. Wang, Y. Yuan, S. Han, C.-L. I, and Z. Wang, "Non-orthogonal multiple access for 5G: Solutions, challenges, opportunities, and future research trends," *IEEE Communications Magazine*, vol. 53, no. 9, pp. 74–81, Sep. 2015.

[17] L. Dai, B. Wang, Z. Ding, Z. Wang, S. Chen, and L. Hanzo, "A survey of non-orthogonal multiple access for 5G," *IEEE Communications Surveys & Tutorials*, vol. 20, no. 3, pp. 2294–2323, 3rd Quart. 2018.

[18] L. Song, Y. Li, Z. Ding, and H. V. Poor, "Resource management in non-orthogonal multiple access networks for 5G and beyond," *IEEE Network*, vol. 31, no. 4, pp. 8–14, Jul./Aug. 2017.

[19] D. Tse and P. Viswanath, *Fundamentals of Wireless Communication*. Cambridge, U.K.: Cambridge University Press, 2005.

[20] Z. Ding, Z. Yang, P. Fan, and H. V. Poor, "On the performance of non-orthogonal multiple access in 5G systems with randomly deployed users," *IEEE Signal Processing Letters*, vol. 21, no. 12, pp. 1501–1505, Dec. 2014.

[21] Z. Ding, Y. Liu, J. Choi, Q. Sun, M. Elkashlan, C.-L. I, and H. V. Poor, "Application of non-orthogonal multiple access in LTE and 5G networks," *IEEE Communications Magazine*, vol. 55, no. 2, pp. 185–191, Feb. 2017.

[22] N. Lu, N. Cheng, N. Zhang, X. Shen, and J. W. Mark, "Connected vehicles: Solutions and challenges," *IEEE Internet of Things Journal*, vol. 1, no. 4, pp. 289–299, Aug. 2014.

[23] G. Araniti, C. Campolo, M. Condoluci, A. Iera, and A. Molinaro, "LTE for vehicular networking: A survey," *IEEE Communications Magazine*, vol. 51, no. 5, pp. 148–157, May 2013.

[24] S.-H. Sun, J.-L. Hu, Y. Peng, X.-M. Pan, L. Zhao, and J.-Y. Fang, "Support for vehicle-to-everything services based on LTE," *IEEE Wireless Communications*, vol. 23, no. 3, pp. 4–8, Jun. 2016.

[25] Z. Zhang, L. Wu, C. Sun, J. Dang, and Z. Yang, "Joint power allocation and relay selection in cooperative NOMA-enabled vehicular networks," *IEEE Internet of Things Journal*, vol. 8, no. 7, pp. 6101–6113, Apr. 2021.

[26] Z. Ma, M. Xiao, Y. Xiao, Z. Pang, H. V. Poor, and B. Vucetic, "High-reliability and low-latency wireless communication for internet of things: Challenges, fundamentals, and enabling technologies," *IEEE Internet of Things Journal*, vol. 6, no. 5, pp. 7946–7970, Oct. 2019.

[27] M. Fallgren et al., "Multicast and broadcast enablers for high-performing cellular V2X systems," *IEEE Transactions on Broadcasting*, vol. 65, no. 2, pp. 454–463, Jun. 2019.

[28] S. Chen, J. Hu, Y. Shi, and L. Zhao, "LTE-V: A TD-LTE-based V2X solution for future vehicular network," *IEEE Internet of Things Journal*, vol. 3, no. 6, pp. 997–1005, Dec. 2016.

[29] C. Chen, B. Wang, and R. Zhang, "Interference hypergraph-based 3D matching resource allocation protocol for NOMA-V2X networks," *IEEE Transactions on Wireless Communications*, vol. 17, no. 9, pp. 6265–6279, Sep. 2018.

[30] E. Telatar, "Capacity of multi-antenna Gaussian channels," *European Transactions on Telecommunications*, vol. 10, no. 6, pp. 585–595, Nov./Dec. 1999.

[31] Y. Liu, Z. Qin, Y. Cai, Y. Gao, G. Y. Li, and A. Nallanathan, "UAV communications based on non-orthogonal multiple access," *IEEE Wireless Communications*, vol. 26, no. 1, pp. 52–57, Feb. 2019.

[32] B. Di, L. Song, Y. Li, and G. Y. Li, "Non-orthogonal multiple access for high-reliable and low-latency V2X communications in 5G systems," *IEEE Journal on Selected Areas in Communications*, vol. 35, no. 10, pp. 2383–2397, Oct. 2017.

[33] B. Makki, K. Chitti, A. Behravan, and M.-S. Alouini, "A survey of NOMA: Current status and open research challenges," *IEEE Open Journal of the Communications Society*, vol. 1, pp. 179–189, 2020.

[34] S. M. R. Islam, M. Zeng, O. A. Dobre, and K.-S. Kwak, "Resource allocation for downlink NOMA systems: Key techniques and open issues," *IEEE Wireless Communications*, vol. 25, no. 2, pp. 40–47, Apr. 2018.

[35] Z. Chen, Z. Ding, X. Dai, and R. Zhang, "An optimization perspective of the superiority of NOMA compared to conventional OMA," *IEEE Transactions on Signal Processing*, vol. 65, no. 19, pp. 5191–5202, Oct. 2017.

[36] X. Pei, H. Yu, Y. Wen, and F. Ji, "Cooperative non-orthogonal multiple access in V2X networks," *IEEE Transactions on Industrial Informatics*, vol. 17, no. 7, pp. 5021–5030, Jul. 2021.

---

## 附录 A　关键源码模块与冻结证据索引

为保证毕业论文中全部数学公式、参数取值与统计表格可追溯至冻结工程版本 `thesis-freeze-v2`（提交 `5261b4b`），下表汇总了本文各章节对应的核心源码模块与原始审计记录路径（相对于项目根目录 `E:/Graduation_project/project-main/`）：

| 论文章节 | 对应内容 | 核心源码 / 审计文件 |
| :--- | :--- | :--- |
| 第二章 2.3 | 目标关联、BEV 光栅化与 IoU | `downlink/01_model/joint_screen.py` |
| 第二章 2.3 | 字节封装 `>HHH` 48 bit 头与 CPA 相关性 | `downlink/01_model/step2a.py`、`downlink/01_model/audit_motion.py` |
| 第二章 2.4 | 3GPP UMi 路径损耗、阴影衰落、莱斯块衰落与贝叶斯后验 | `downlink/01_model/stage2_joint_eval.py` |
| 第二章 2.5–2.6 | 稳健 RZF 波束、功率网格坐标迁移、对数三分细化与 `NOMA-2U` | `downlink/01_model/step2a_kernels.py` |
| 第二章 2.7 | 统一 37 场景 Part A/B、多址确认与阵列规模敏感性 | `downlink/audit/unified_final37/report.txt`、`downlink/audit/main_access/`、`downlink/audit/overload_micro_dev37/summary.json` |
| 第三章 3.2–3.3 | 条件自回归策略网络、BC 损失、无价值头配对 PPO 与功率细化 | `downlink/02_learning/hppo_gae.py`、`downlink/02_learning/bc_hppo.py`、`downlink/02_learning/watch12.py`、`downlink/02_learning/alpha_local.py` |
| 第三章 3.3–3.4 | `lexico_s5` 末槽保护、Part C 与独立 6 种子联合消融 | `downlink/04_reliability/qos_lexico_dev.py`、`downlink/audit/joint_dev6/report.md`、`downlink/audit/joint37/report.md` |
| 第四章 4.2–4.4 | FBL 双侧对齐、串行截止时间与 10 ms 条件可行域 | `downlink/04_reliability/fbl_reval_dev.py`、`downlink/04_reliability/urllc_joint_dev6.py`、`downlink/04_reliability/urllc_joint_confirm37.py`、`downlink/04_reliability/urllc_region_dev.py` |
| 全文图表 | 论文插图（PNG / PDF / SVG）与总记录 | `paper/figures/cn/fig01_semantic.png`–`fig11_streams.png`、`THESIS_MODEL_RESULTS_CN.md` |

目录整理后可通过以下命令一键校验模块发现、冻结权重清单（SHA-256）及文档链接完整性：

```bash
python -B -m downlink.verify_layout --replay-dev
```
