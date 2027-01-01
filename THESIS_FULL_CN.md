# 面向 RSMA-V2X 网络的语义通信策略研究

> **说明**：本稿为本科毕业论文完整内容初稿（Markdown 格式），所有数学模型、公式、伪代码与实验数据均严格依据项目冻结基线及真实源码核对编写（相关内部代码名称、权重清单与 Git 标签统一归档于附录 A）。

---

## 基本信息（占位）

- **论文题目**：面向 RSMA-V2X 网络的语义通信策略研究
- **英文题目**：Semantic Communication Strategies for RSMA-V2X Networks
- **学院 / 专业**：[学院名称] / 通信工程
- **学号 / 姓名**：[学号] / [姓名]
- **指导教师**：[导师姓名]
- **完成时间**：2027 年 1 月

---

## 摘 要

车路协同（Vehicle-to-Everything, V2X）下行感知广播面临无线带宽受限、多车信道空间相关性强、不完美信道状态信息（Channel State Information, CSI）以及低时延高可靠交付等多重约束。传统的逐比特全量重建范式难以在有限资源下兼顾多车覆盖与关键障碍物交付，空分多址（SDMA）在强相关信道和高负载下易受多用户干扰限制，非正交多址（NOMA）在多天线场景下对用户配对与串行干扰消除（SIC）误差较为敏感。围绕上述问题，本文研究面向速率分拆多址（Rate-Splitting Multiple Access, RSMA）车联网的任务导向语义通信策略，构建了涵盖分级语义表示、物理层稳健传输、学习型快速求解与有限码长（Finite Blocklength, FBL）可靠性分析的统一框架。

首先，在多智能体协同感知场景中设计了免额外感知特征反馈的三级几何语义表示（本地先验、旋转包围盒与凸包多边形）及基于最近接近点的驾驶相关性加权效用函数，并在城市微蜂窝莱斯块衰落与不完美 CSI 条件下建立 RSMA 稳健正则化迫零预编码、公共流波束筛选与分片装包模型，将语义与无线资源分配统一表述为因果序列约束优化问题。仿真结果表明，在 37 个留出场景补充验证中，分级语义与驾驶相关性机制较全量压缩基线提升全局重建交并比 4.32 个百分点，RSMA 在效用、重建质量与关键目标交付率上均优于正交多址、两用户 NOMA 和 SDMA，且在多车高负载与少天线条件下优势更为突出。

其次，针对组合式数学搜索随车辆数急剧增长的求解时延瓶颈，构建了融合行为克隆（BC）预训练与无价值头配对近端策略优化（PPO）微调的条件自回归学习型求解器，并配套功率赔率缩放细化与末槽字典序关键需求保护机制。在 37 场景多随机种子评估中，所提求解器在保持与数学搜索相当语义效用的同时实现整体约 6.8 倍、五车场景约 65.8 倍的计算加速；末槽保护机制在效用几乎无损的前提下将关键目标交付率从 96.97% 提升至 99.76%。统计归因分析表明，当前样本下 PPO 相对纯 BC 的独立增量尚不显著，整体增益主要源自联合学习流程、分级语义表示与确定性保护规则的协同。

最后，采用复加性高斯白噪声二阶正态近似刻画短包有限码长信道容量与误块率边界，建立包含计算、空口、确认反馈（ACK）与切换开销的串行时延模型，并严格区分理论近似、条件可行域与软件原型实测三个层次。实验显示，有限码长双侧对齐规划能够避免香农失配导致的显著违约率并在纯空口口径下维持 99.74% 的关键目标交付；但在当前通用 CPU 串行实现下，37 场景 10 ms 截止交付率仅为 45.98%，表明端到端低时延达标仍依赖后续推理加速与持续保护策略的协同部署。

**关键词**：车联网；速率分拆多址；语义通信；协同感知；深度强化学习；有限码长；超可靠低时延通信

---

## Abstract

Downlink cooperative perception broadcasting in Vehicle-to-Everything (V2X) networks operates under scarce radio bandwidth, strong inter-vehicle spatial channel correlation, imperfect Channel State Information (CSI), and stringent low-latency reliability demands. Conventional bit-reconstruction-oriented transmission struggles to balance multi-vehicle coverage with critical object delivery, while Space-Division Multiple Access (SDMA) suffers from severe inter-user interference under correlated or overloaded channels, and Non-Orthogonal Multiple Access (NOMA) is sensitive to user pairing and successive interference cancellation (SIC) errors in multi-antenna systems. To address these challenges, this thesis investigates task-oriented semantic communication strategies for Rate-Splitting Multiple Access (RSMA)-enabled V2X networks, integrating hierarchical semantic representation, robust physical-layer transmission, learning-based fast scheduling, and Finite Blocklength (FBL) reliability analysis into a unified framework.

First, a three-level geometric semantic encoding scheme (local prior, rotated bounding box, and convex hull polygon) without extra perception-feature feedback is formulated alongside a driving-relevance utility metric based on the closest point of approach. Under an urban microcell Rician block-fading channel with imperfect CSI, robust regularized zero-forcing precoding, common-beam selection, and byte-level fragmentation are modeled and unified into a causal constrained semantic-and-radio optimization problem. Across 37 held-out scenes used for supplementary validation, hierarchical semantic transmission improves full-ring reconstruction IoU by 4.32 percentage points over lossless full-point compression, while RSMA consistently outperforms orthogonal multiple access, two-user NOMA, and SDMA in utility, reconstruction quality, and critical-object delivery, with widening margins under heavier loads and fewer transmit antennas.

Second, to overcome the rapidly growing runtime of combinatorial search with vehicle count, a conditional autoregressive policy network is trained via Behavioral Cloning (BC) followed by critic-free paired Proximal Policy Optimization (PPO), coupled with local power-ratio refinement and final-slot lexicographic protection. On 37 scenes across multiple seeds, the learning-based solver achieves utility comparable to mathematical search with approximately 6.8× overall and 65.8× five-vehicle speedup, while final-slot protection elevates critical-object delivery from 96.97% to 99.76% with negligible utility loss. Paired statistical analysis further clarifies that the standalone gain of PPO over pure BC is not independently significant at the current sample size, attributing the overall improvement to the integrated pipeline, semantic hierarchy, and deterministic protection rule.

Third, second-order FBL normal approximations are introduced to bound short-packet capacity and block error rates, together with a serial end-to-end latency model incorporating computation, air time, acknowledgement (ACK) feedback, and switching overhead. Theoretical approximation, conditional feasibility, and software-prototype measurements are rigorously separated. Full FBL alignment avoids Shannon-mismatch outages and preserves 99.74% air-only critical delivery on the 37-scene confirmation set; however, serial 10 ms deadline delivery remains at 45.98% on the current CPU implementation, demonstrating that approaching 10 ms / 99% end-to-end operation requires both inference acceleration and continuous early protection.

**Keywords**: V2X; Rate-Splitting Multiple Access (RSMA); Semantic Communication; Cooperative Perception; Deep Reinforcement Learning; Finite Blocklength (FBL); URLLC

---

## 主要符号对照表

| 符号 | 物理含义 |
| :--- | :--- |
| $M_t$ | RSU 均匀线性阵列（ULA）发射天线数（默认 $M_t=4$） |
| $N_u$（或 $M$） | 当前快照参与下行广播的服务车辆数（$N_u\in\{2,3,4,5\}$） |
| $B_{\mathrm{RB}}, P_T, N_0$ | 单资源块带宽（$180\text{ kHz}$）、发射功率与噪声功率 |
| $n$ | 单时隙有效复信道使用次数（$n=144$） |
| $e, g_u, K_u$ | CSI 估计误差方差参数、大尺度幅度增益与线性莱斯因子 |
| $\boldsymbol{\mu}_u, v_u, \bar{\mathbf{h}}_u, \sigma_u^2$ | 信道先验均值/方差与条件后验均值/误差方差 |
| $\rho$ | 残余串行干扰消除（SIC）系数（$\rho=10^{-4}$，即 $-40\text{ dB}$） |
| $m_t, \mathcal{S}_t, \alpha_t, \boldsymbol{\beta}_t$ | 发送模式、私有用户子集、公共功率占比与私有功率份额 |
| $\mathbf{w}_c, \mathbf{w}_i$ | 公共流与用户 $i$ 私有流波束成形向量 |
| $\gamma_{u,c}, \gamma_{u,p}$ | 车辆 $u$ 解码公共流与私有流的信干噪比（SINR） |
| $B(\gamma), B_{\mathrm{FBL}}(\gamma,\varepsilon)$ | 香农近似块容量与有限码长二阶正态近似块容量 |
| $V(\gamma), Q(x), Q^{-1}(\varepsilon)$ | 信道色散、标准高斯尾概率函数及其反函数 |
| $H, b_f, c_k(j)$ | 固定分片头开销（$48\text{ bit}$）、第 $f$ 片字节数与目标载荷比特数 |
| $\tau_{uk}^*, b_{uk}, r_{uk}$ | 最近接近点时刻、最小预测距离与驾驶相关性权重 |
| $I_{uk}(j), y_{uk}(j), \hat{y}_{uk}(j)$ | BEV 局部 IoU、真实边际增量与预测边际增量 |
| $U_t, J, J_D, \bar{U}_D$ | 单槽效用、五槽平均效用、截止时刻效用与积分效用 |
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
| DRL | Deep Reinforcement Learning | 深度强化学习 |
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

- **第一章 绪 论**
  - 1.1 研究背景与意义
  - 1.2 相关技术概述
  - 1.3 国内外研究现状（1.3.1–1.3.5）
  - 1.4 本文主要工作与贡献
  - 1.5 论文组织结构
- **第二章 任务导向分级语义与 RSMA 车联网系统建模**
  - 2.1 系统架构与场景描述
  - 2.2 数据集划分与统计检验规范
  - 2.3 分级语义编码与感知重建
  - 2.4 无线信道与多址传输模型
  - 2.5 RSMA 信号、预编码、SINR 与信道编解码近似
  - 2.6 对比多址接入模型与功率网格搜索
  - 2.7 面向协同感知的语义与无线资源联合优化问题 `(P1)`
  - 2.8 语义与多址对比实验
  - 2.9 本章小结
- **第三章 基于 BC+PPO 的 RSMA 快速联合资源分配**
  - 3.1 问题求解难点
  - 3.2 状态空间、12 维特征与混合动作空间
  - 3.3 BC 预训练与配对 PPO 微调算法（含算法 3-1）
  - 3.4 在线候选生成、功率细化与末槽保护（含算法 3-2）
  - 3.5 算法计算复杂度分析
  - 3.6 求解器与联合消融实验
  - 3.7 本章小结
- **第四章 面向 URLLC 的关键语义交付与可靠性分析**
  - 4.1 关键语义需求与三个论证层次
  - 4.2 有限码长近似与 SIC 误差传播
  - 4.3 关键语义保护机制与互斥交付账本
  - 4.4 计算与传输联合时延及条件可行域
  - 4.5 实验结果及适用边界
  - 4.6 本章小结
- **第五章 总结与展望**
- **参考文献（[1]–[35]）**
- **附录 A 关键源码模块、内部名称与冻结版本索引**

---

## 第一章 绪 论

### 1.1 研究背景与意义

随着自动驾驶与智能交通系统的发展，单车车载传感器受限于视距遮挡与探测半径，难以在交叉路口、急弯和拥堵路段获取完备环境信息。车联网（V2X）协同感知通过路侧单元（RSU）向周边车辆广播目标感知结果，可有效拓展车辆感知范围并辅助早期安全预警 [10], [27]。ITU-R M.2410-0 与 3GPP TS 22.186 等国际标准对超可靠低时延通信（URLLC）及增强型车联网传感信息共享业务提出了严格的时延与可靠性要求 [14], [15]。

然而，RSU 下行协同感知广播在实际无线环境中面临三重结构性矛盾：其一，**带宽受限与感知数据高维性矛盾**——激光雷达点云或稠密特征图数据量庞大，在单资源块（180 kHz）等紧张无线资源下难以无损全量放送；其二，**空间强相关与多用户干扰矛盾**——交叉口多车方位接近、信道相关性强，正交多址（OMA）切分效率较低，空分多址（SDMA）在强相关信道与不完美发射端 CSI（CSIT）下残余干扰迅速恶化，多天线非正交多址（NOMA）则对用户配对与串行干扰消除（SIC）误差敏感 [1], [5], [16]；其三，**求解计算时延与端到端截止时间矛盾**——枚举式组合优化耗时随车辆数急剧增长，容易挤占空口传输时间并引发截止违约。

速率分拆多址（RSMA）将下行信息显式划分为多车共享解码的**公共流**与单车独立解码的**私有流**，通过灵活调节公共/私有功率占比，在“全干扰解码”与“全干扰当噪声”之间实现连续干扰管理 [1], [2]。任务导向语义通信则围绕下游驾驶决策提取最具安全价值的几何目标信息并按等级压缩传输 [8], [9]。将二者有机结合，并引入学习型快速求解与短包有限码长（FBL）可靠性分析，具有重要的理论意义与工程参考价值。

### 1.2 相关技术概述

无线多址接入技术经历了从正交多址（OMA）向空域/功率域非正交多址（SDMA、NOMA）及新一代统一框架（RSMA）的演进 [3], [16], [17]。在多输入单输出（MISO）下行广播信道（多天线容量理论基础可参见 Telatar 的经典研究 [29]）中：

- **OMA（如 TDMA）**：不同车辆占用正交时频资源，无多用户干扰，但单车可用自由度随车辆数线性缩减 [19]。
- **SDMA**：同槽线性预编码并发私有流，将他车信号全部视为噪声（TIN）。在低负载（$N_u \le M_t$）、信道近似正交且 CSIT 准确时效率较高，但在强相关、过载（$N_u > M_t$）及不完美 CSIT 下性能大幅退化 [5]。
- **NOMA**：通过功率域叠加与接收端按信道强弱排序执行 SIC 区分用户 [18], [20], [21]。在单天线或信道差异悬殊场景下优势明显，但在多天线 MISO 下强制完全解码强干扰容易导致自由度损失 [5]。
- **RSMA（单层公共流 1-layer RS）**：发射端将用户消息拆分为公共与私有部分，联合编码为一条公共流与若干私有流；接收端先将所有私有流视为噪声解码公共流并执行 SIC 消除，再解码各自私有流 [1], [2], [4]，从理论上统一了 SDMA、NOMA 与多播特例。

在信息论层面，经典香农公式假设无穷码长与零误码率；而在短包 V2X（如单时隙 $n=144$ 次复信道使用）中，必须借助 Polyanskiy–Poor–Verdú 有限码长正态近似理论 [7]，显式计入信道色散与目标误块率约束。

### 1.3 国内外研究现状

#### 1.3.1 车联网协同感知与任务导向语义通信研究现状

早期车联网通信研究侧重于 LTE-V 与蜂窝 V2X 基础架构设计 [22]–[24], [26], [27]，解决车辆间基本安全消息的可靠广播问题。随着自动驾驶感知需求升级，多智能体协同感知数据集 V2X-Sim [10] 推动了车路协同感知基准的标准化；Where2comm [9] 利用空间置信度图筛选互补关键区域，有效降低了特征传输带宽开销；DeepSC [8] 则利用深度神经网络联合优化语义编解码与无线传输，奠定了任务导向语义通信框架。然而，现有协同感知工作多采用简化速率上限或固定比特预算，较少将**分级几何语义编解码、免额外感知特征反馈的效用预测与考虑信道估计误差、残余干扰和有限传输资源的物理层仿真**放入统一闭环评估。针对这一局限，本文在 V2X-Sim 2.0 场景下建立本地先验—旋转框—凸包三级语义表示与驾驶相关性加权效用，并直接耦合至考虑信道估计误差、残余干扰与有限传输资源的物理层仿真中。

#### 1.3.2 NOMA 与 RSMA 无线资源分配研究现状

功率域 NOMA 在 5G 及超 5G 车联网中的理论与资源分配已得到广泛研究 [16]–[18], [20], [21], [32]–[34]。针对车联网低时延高可靠广播、干扰超图资源匹配与短包非正交接入，Di 等 [31]、Wang 等 [28] 以及 Pei 等 [35] 分别提出了 NOMA-V2X 半持续调度、三维匹配资源分配与高移动短包传输方案，显著提升了频谱效率。然而，Clerckx 等 [5] 在对多天线下一代多址技术的系统评述中指出，在多天线 MISO 网络中，强制完全解码干扰的 NOMA 并不总是高效。为此，Joudeh 与 Clerckx [4] 在部分 CSIT 下验证了 RSMA 通过公共流吸收残余多用户干扰的增益；Mao 等 [1] 与 Clerckx 等 [2], [3] 进一步系统梳理了 RSMA 在 6G 多功能网络中的基础理论与优势。但现有 RSMA 资源分配多面向抽象比特速率最大化，尚缺乏与车联网实际目标分片装包、跨槽续传及驾驶安全效用紧密结合的研究。本文在统一物理层下系统比较 OMA、SDMA、NOMA-2U、Switch 与 RSMA，定量揭示 RSMA 在强相关、高负载与少天线下的干扰管理优势。

#### 1.3.3 深度强化学习与学习型优化求解研究现状

无线多址与资源分配通常涉及混合离散—连续非凸组合优化，传统数学搜索方法在高密度用户场景下计算复杂度过高。深度强化学习（DRL）被广泛用于在线无线卸载与动态调度 [11]。Schulman 等提出的近端策略优化（PPO）[12] 通过裁剪代理目标实现了较稳定的策略梯度更新。在机器人控制等跨领域研究中，Ren 等 [13] 展示了“预训练策略初始化 + 强化学习微调”能够显著提升复杂策略微调效率，但其面向扩散策略，与本文的离散—连续条件自回归网络及配对回报估计并不相同。此外，现有学习型无线调度工作往往忽略独立模块归因（如模仿学习与强化学习各自的净增益）以及在线推理耗时对真实截止时间的影响。本文采用 BC 预训练与无价值头配对 PPO 微调联合求解，并严格以同部署条件下的纯 BC 与强启发式基线检验各模块独立贡献。

#### 1.3.4 URLLC 与有限码长通信研究现状

面向物联网与车联网的高可靠低时延通信要求短包传输与严格误块率控制 [25]。Polyanskiy、Poor 与 Verdú [7] 奠定了有限码长正态近似最大编码速率理论；Xu 等 [6] 将有限码长理论引入下行 RSMA 短包低时延通信，通过数值仿真分析码长、误块率与负载的折中关系。然而，多数研究聚焦于单时隙物理层可达速率或理想化误块率约束，较少将**有限码长规划—接收失配风险、公共/私有流 SIC 错误传播、求解器 CPU 耗时与 ACK 反馈等待**共同纳入端到端截止时间评估。本文在严格区分理论近似、条件可行域与软件原型实测的前提下，系统量化了 10 ms / 99% 目标的实现边界。

#### 1.3.5 现有研究不足及本文切入点

综上所述，既有研究在面向车路协同感知的 RSMA-V2X 语义通信中仍存在四点不足：

1. **缺乏语义效用与物理层 RSMA 的统一优化建模**：语义压缩、分片装包、不完美 CSI 后验与 RSMA 波束/功率分配常被割裂讨论；
2. **组合搜索实时性不足且学习求解归因不清**：在线调度缺乏毫秒级快速求解与明确的模仿/强化学习归因对照；
3. **关键安全目标缺乏低开销交付保障**：平均语义效用最大化可能遗漏零星高风险近场目标；
4. **URLLC 评价边界模糊**：纯空口香农/短包指标与含计算和反馈的端到端截止时间常被混淆。

本文围绕以上四点不足逐一展开统一建模、快速求解、末槽关键需求保护与跨层可靠性分析。

### 1.4 本文主要工作与贡献

1. **建立统一的语义—RSMA 协同感知系统模型与优化问题 `(P1)`**：完整刻画三级几何语义编解码、48 bit 固定分片头整字节装包、驾驶相关性效用、3GPP UMi 莱斯块衰落与不完美 CSI 条件后验、稳健 RZF 预编码及公共流波束筛选，并将全部因果、功率、容量、去重与续传约束统一形式化。
2. **设计基于 BC+PPO 的学习型快速求解器与末槽保护机制**：提出条件自回归策略网络、BC 预训练与无价值头配对 PPO 离线微调算法、局部功率赔率细化及末槽字典序保护机制，给出完整计算复杂度分析与修正后的在线推理伪代码，在保持效用相当的同时实现高车数显著加速与高关键交付率。
3. **构建短包有限码长可靠性与 10 ms 条件可行域评估体系**：建立公共/私有流事件预算、SIC 联合错误概率上界、互斥交付账本及串行计算—空口—ACK 时延充分条件，严格区分有限码长理论近似、条件可行域与 CPU 软件原型实测。

### 1.5 论文组织结构

全文共五章：**第一章**阐述研究背景、技术概述、国内外研究现状与主要贡献；**第二章**建立分级语义与 RSMA 车联网系统模型，提出统一联合优化问题 `(P1)` 并分析语义与多址对比实验；**第三章**阐述 BC+PPO 快速求解器、训练/推理伪代码、计算复杂度分析及联合消融实验；**第四章**开展面向 URLLC 的有限码长可靠性、关键语义保护与跨层时延条件可行域分析；**第五章**总结全文工作并讨论局限性与后续展望。

---

## 第二章 任务导向分级语义与 RSMA 车联网系统建模

### 2.1 系统架构与场景描述

考虑单路侧单元（RSU）下行协同感知广播场景：RSU 配备 $M_t=4$ 根天线的均匀线性阵列（ULA），在每个快照内向 $N_u\in\{2,3,4,5\}$ 辆车广播固定目标集的几何语义记录。每个快照包含 $T=5$ 个空口时隙（论文记为 $t=1,\dots,5$，对应源码索引 `t_idx = t - 1 ∈ {0..4}`），每时隙空口时长 1 ms。完整语义记录与分片残片在时隙间保留，进入下一快照后清空重置（不含跨帧到达队列、检测跟踪时延或信息年龄 AoI 建模）。

图 2-1 给出了车联网协同感知 RSMA 下行系统模型。RSU 获取多车估计信道与待更新目标需求后，决定传输模式 $m_t$（纯公共流 `C`、纯私有流 `P` 或同槽叠加混合流 `M`）、私有用户子集 $\mathcal{S}_t$、功率分拆比例及分片载荷；车辆端先解公共流并执行 SIC 消除，再解自身私有流并融合本地点云完成鸟瞰图（BEV）重建。

> **[此处待插图：图 2-1 车联网协同感知 RSMA 下行系统模型图]**  
> *绘图标注建议*：包含交叉路口路侧单元（RSU，4 天线 ULA）、多辆协同感知车辆、被遮挡目标与车辆感知范围、公共流 $s_c$ 广播覆盖、私有流 $s_i$ 定向波束以及车端经 SIC 消除与融合后的 BEV 感知重建示意。

### 2.2 数据集划分与统计检验规范

基于 V2X-Sim 2.0 [10] 数据集，所有训练与评估严格按场景隔离：

- **语义收益预测器拟合集**：3 个场景 `{15, 26, 39}`；
- **策略网络训练集**：7 个场景 `{15, 26, 39, 49, 59, 72, 86}` × 5 帧 `{10, 30, 50, 70, 90}`，共 35 个快照；
- **开发验证集**：21 个场景 × 5 帧 = 105 个快照；
- **算法留出验证集**：37 个场景 × 5 帧 = 185 个快照（未参与训练，但在历史迭代中已被查看，因此严谨称为“算法留出验证集”，而非全新盲测）。

配对统计检验以**场景为独立单元**（先在各场景内聚合帧和 6 个随机种子）。对配对差 $d_i = x_i - y_i$（$i=1,\dots,n$），报告均值、样本标准差与 95% $t$ 置信区间：

$$\begin{aligned}
\bar{d} &= \frac{1}{n}\sum_{i=1}^{n} d_i,\\
s_d &= \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(d_i - \bar{d})^2},\\
\mathrm{CI}_{95\%} &= \bar{d} \pm t_{0.975,\,n-1}\frac{s_d}{\sqrt{n}}.
\end{aligned} \tag{2-1}$$

辅以胜/平/负（W/T/L）和双侧符号检验或 Wilcoxon 符号秩检验。多随机种子、重复计时轮次与重复需求均不增加独立样本数 $n$。

### 2.3 分级语义编码与感知重建

图 2-2 展示了任务导向分级语义通信的端到端流程。

> **[此处待插图：图 2-2 任务导向分级语义通信端到端流程图]**  
> *绘图标注建议*：按顺序画出 RSU 点云目标筛选 → 最小外接框/凸包/差分压缩编码 → 收益预测与 CPA 加权 → 固定 `48 bit` 分片头与整字节装包 → RSMA 空口传输 → 车端解码与分片缓存 → 本地融合与 `256×256` BEV 重建。

#### 2.3.1 感知重建与评估指标

采用标注进行理想目标关联，仅保留路侧点数 $\ge 3$ 且车辆到目标中心距离满足 $2.5 < d_{uk} < 36\text{ m}$ 的目标。记路侧二维点集为 $R_k$、车辆 $u$ 本地观测点集为 $P_{uk}$。车辆将 $P_{uk}$ 与成功完整接收的几何记录融合，拟合最小外接矩形 $((a,b),(w,v),\theta)$ 并光栅化渲染至 $[-32,32]^2\text{ m}$、分辨率 $\Delta=0.25\text{ m}$ 的 $256\times 256$ BEV 网格上。像元中心 $(x,y)$ 的占据判定不等式为：

$$\begin{cases} \left|\cos\theta\,(x-a) + \sin\theta\,(y-b)\right| \le \dfrac{w}{2} + 0.125,\\[6pt] \left|-\sin\theta\,(x-a) + \cos\theta\,(y-b)\right| \le \dfrac{v}{2} + 0.125. \end{cases} \tag{2-2}$$

融合全部目标得占据区域 $A$。与真值掩码 $G$ 对比，全环（$R=30\text{ m}$）与近场环（$R=15\text{ m}$）交并比定义为：

$$\mathrm{IoU}_{\mathrm{glob}} = \frac{|A \cap G \cap \Omega_{30}|}{|(A \cup G) \cap \Omega_{30}|},$$
$$\mathrm{IoU}_{\mathrm{near}} = \frac{|A \cap G \cap \Omega_{15}|}{|(A \cup G) \cap \Omega_{15}|}, \tag{2-3}$$

$$\Omega_R = \left\{(x,y)\in\mathbb{R}^2 : 3^2 \le x^2 + y^2 \le R^2\right\},\qquad R\in\{15, 30\}. \tag{2-4}$$

#### 2.3.2 分级语义编码比特开销与分片封装

所有语义记录按整字节封装，**每个非空分片均附加固定头 $H = 48\text{ bit}$**（由目标与等级键、字节偏移、分片长度三个 16 bit 无符号大端整型字段组成）。各语义等级 $j\in\{0,1,2,4\}$ 的编码规则见表 2-1：

| 等级 $j$ | 语义表示 | 编码格式与量化精度 | 载荷比特数 $c_k(j)$ | 单包完整发射开销 |
| :---: | :--- | :--- | :--- | :--- |
| $0$ | 未接收（本地先验） | 仅使用车辆本地点集 $P_{uk}$ | $0$ | $0$ |
| $1$ | 旋转框（Box） | 12 B（长度 1 cm、角度 0.01° 量化） | $96\text{ bit}$ | $48 + 96 = 144\text{ bit}$ |
| $2$ | 凸包（Hull） | 3 B 头 + $v$ 个 5 cm 量化顶点 | $24 + 32v\text{ bit}$ | $72 + 32v\text{ bit}$ |
| $4$ | 完整二维点集（压缩对照） | 5 cm 量化、字典序、差分编码 + 无损压缩 | $8\cdot|\mathrm{payload}|\text{ bit}$ | $48 + 8\cdot|\mathrm{payload}|\text{ bit}$ |

*表 2-1 四级语义编码结构与比特开销公式*

对任意激活流 $s\in\{c, 1,\dots,N_u\}$，分片装包满足整字节与容量约束：

$$\sum_{f\in\mathcal{B}_s} (48 + 8 b_f) \le \widehat{B}_s,\qquad b_f \in \mathbb{Z}_{>0}. \tag{2-5}$$

候选语义记录按预测单位比特收益降序排列：

$$\eta_{uk}(l\to j) = \frac{\Delta \widehat{U}_{uk}(l\to j)}{\mathrm{rem}_{uk}(j)}. \tag{2-6}$$

公共包按目标与等级 `(k,j)` 去重并汇总多车收益；按“先公共、后私有”装包，跨流续传同一目标必须保持相同等级 $j$。需说明的是，主方案取消了额外车端感知特征反馈（如本地点数分桶），但调度器仍依赖接收端回传的**交付状态/ACK 信息**以更新已收等级与残片缓存；同时 48 bit 公共分片头不含显式车辆接收位图，附录 A 记录了相应的位图压力审计边界。

#### 2.3.3 驾驶相关性、关键需求与语义效用函数

利用前后两帧（间隔 $0.2\text{ s}$）估计相对位置 $\mathbf{d}_{uk}$ 与相对速度 $\mathbf{v}_{uk}$，计算未来 $2\text{ s}$ 内最近接近时刻 $\tau_{uk}^*$、最小预测距离 $b_{uk}$ 与相关性权重 $r_{uk}$：

$$\begin{aligned}
\tau_{uk}^* &= \operatorname{clip}\!\left(-\frac{\mathbf{d}_{uk}^\top \mathbf{v}_{uk}}{\max(\|\mathbf{v}_{uk}\|_2^2,\, 10^{-9})},\, 0,\, 2\right),\\
b_{uk} &= \|\mathbf{d}_{uk} + \tau_{uk}^* \mathbf{v}_{uk}\|_2,\\
r_{uk} &= \max\!\left(0,\, 1 - \frac{b_{uk}}{30}\right).
\end{aligned} \tag{2-7}$$

满足 $3 \le \|\mathbf{d}_{uk}\|_2 \le 30\text{ m}$ 且 $b_{uk} \le 15\text{ m}$ 的车–目标对 $(u,k)$ 定义为**关键需求**。令 $I_{uk}(j)$ 为固定其他目标为旋转框时目标 $k$ 切换至等级 $j$ 后的全环 IoU，边际增益为 $y_{uk}(j) = I_{uk}(j) - I_{uk}(0)$。记 $l_{uk,t}\in\{0,1,2,4\}$ 为第 $t$ 槽结束时已完整接收的最新等级，则单槽效用与五槽平均目标为：

$$\begin{aligned}
U_t &= \frac{1}{N_u}\sum_{u=1}^{N_u}\sum_{k} r_{uk}\, y_{uk}(l_{uk,t}),\\
J &= \frac{1}{5}\sum_{t=1}^{5} U_t.
\end{aligned} \tag{2-8}$$

在线决策使用仅依赖 6 维路侧几何特征的 ExtraTrees 预测器估计 $\hat{y}_{uk}(j)$，得到预期升级收益 $\Delta\widehat{U}_{uk}(l\to j) = r_{uk}[\hat{y}_{uk}(j) - \hat{y}_{uk}(l)]$；真实标签 $y_{uk}(j)$ 仅用于离线奖励计算与事后评价。

### 2.4 无线信道与多址传输模型

物理层采用 4 GHz 载频、20 MHz 参考带宽下的城市微蜂窝混合传播（UMi LOS/NLOS）单资源块模型：$B_{\mathrm{RB}} = 180\text{ kHz}$，$M_t = 4$ 根 ULA 天线，发射功率 $P_T = 10^{-0.6}\times 0.009 \approx 2.261\text{ mW/RB}$，噪声系数 9 dB（$N_0 = 5.6921\times 10^{-15}\text{ W}$），CSI 估计误差参数 $e=0.02$，残余 SIC 系数 $\rho = 10^{-4}$（$-40\text{ dB}$），每槽有效复信道使用次数 $n=144$（带宽时长积 180 的 0.8 有效比例）。

设车辆 $u$ 水平距离为 $d_u$，有效水平距离 $d_{s,u} = \max(10, d_u)$、三维距离 $r_u = \sqrt{d_{s,u}^2 + 8.5^2}$，载频 $f_c = 4\text{ GHz}$。LOS 概率与阴影衰落标准差分别为：

$$P_{\mathrm{LOS}}(d_u) = \min\!\left(1,\; \frac{18}{d_u} + \left(1 - \frac{18}{d_u}\right)\exp\!\left(-\frac{d_u}{36}\right)\right),$$
$$\sigma_{\mathrm{SF},u} = \begin{cases} 4\text{ dB}, & \text{LOS},\\ 7.82\text{ dB}, & \text{NLOS}. \end{cases} \tag{2-9}$$

双斜率视距与非视距路径损耗及大尺度幅度增益分别为：

$$\mathrm{PL}_{\mathrm{LOS},u} = 32.4 + 21\log_{10}(r_u) + 20\log_{10}(f_c) + \mathbf{1}[d_{s,u} > d_{\mathrm{BP}}]\cdot 19\log_{10}\!\left(\frac{r_u}{\sqrt{d_{\mathrm{BP}}^2 + 8.5^2}}\right), \tag{2-10}$$

$$\begin{aligned}
\mathrm{PL}_{\mathrm{NLOS},u} &= \max\!\left(\mathrm{PL}_{\mathrm{LOS},u},\; 35.3\log_{10}(r_u) + 22.4 + 21.3\log_{10}(f_c)\right),\\
g_u &= 10^{-(\mathrm{PL}_u + \xi_{\mathrm{SF},u})/20},
\end{aligned} \tag{2-11}$$

其中断点距离 $d_{\mathrm{BP}} = \frac{4 \times 9 \times 0.5 \times f_c \times 10^9}{3 \times 10^8}$。线性莱斯因子在 LOS 取 $K_u=4$、NLOS 取 $K_u=0$，四天线先验均值与单分量方差为：

$$\boldsymbol{\mu}_u = 2g_u\sqrt{\frac{K_u}{1+K_u}}\,\mathbf{a}(\theta_u),$$
$$v_u = \frac{g_u^2}{1+K_u}. \tag{2-12}$$

真实信道矩阵 $\mathbf{G}$ 在单个快照的 5 槽内保持不变：

$$\mathbf{G} = \boldsymbol{\mu} + \sqrt{\mathbf{v}}\odot\left(0.98\,\mathbf{Z}_1 + \sqrt{1 - 0.98^2}\,\mathbf{Z}_2\right), \tag{2-13}$$

每槽观测估计信道 $\widehat{\mathbf{G}} = \sqrt{1-e}\,\mathbf{G} + \sqrt{e}\,\mathbf{D}\mathbf{Z}$。由复高斯条件分布得后验均值、误差方差与 24 个后验信道样本：

$$\begin{aligned}
\bar{\mathbf{h}}_u &= \boldsymbol{\mu}_u + \frac{\sqrt{1-e}}{1 + K_u e}\left(\widehat{\mathbf{h}}_u - \sqrt{1-e}\,\boldsymbol{\mu}_u\right),\\
\sigma_u^2 &= \frac{g_u^2 e}{1 + K_u e},
\end{aligned} \tag{2-14}$$

$$\tilde{\mathbf{h}}_u^{(s)} = \bar{\mathbf{h}}_u + \sqrt{\frac{\sigma_u^2}{2}}\left(\mathbf{z}_1^{(s)} + \mathrm{j}\mathbf{z}_2^{(s)}\right),\qquad s=1,\dots,24. \tag{2-15}$$

在线规划容量取 24 个后验样本速率的 10% 下分位（第 3 小值）：$\widehat{B} = \mathcal{Q}_{0.1}^{\mathrm{lower}}(\{B(\gamma^{(s)})\}_{s=1}^{24})$。

### 2.5 RSMA 信号、预编码、SINR 与信道编解码近似

令激活私有流用户子集为 $\mathcal{S}_t \subseteq \{1,\dots,N_u\}$，公共功率占比为 $\alpha_t \in [0,1]$，私有份额满足 $\beta_{i,t}\ge 0$、$\sum_{i\in\mathcal{S}_t}\beta_{i,t}=1$（$\mathcal{S}_t\ne\emptyset$），则发射信号与各流功率为：

$$\begin{aligned}
\mathbf{x}_t &= \mathbf{w}_{c,t} s_{c,t} + \sum_{i\in\mathcal{S}_t} \mathbf{w}_{i,t} s_{i,t},\\
p_{0,t} &= \alpha_t P_T,\qquad p_{i,t} = (1-\alpha_t)\beta_{i,t} P_T.
\end{aligned} \tag{2-16}$$

私有流采用稳健正则化迫零（RZF）预编码（$\mathbf{A} = \bar{\mathbf{H}}_{\mathcal{S}_t}$，$\tilde{p}_i = p_i / P_T$）：

$$\begin{aligned}
\lambda &= \frac{|\mathcal{S}_t|\,N_0}{P_T \sum_{i\in\mathcal{S}_t} \tilde{p}_i} + \sum_{i\in\mathcal{S}_t} \sigma_i^2,\\
\mathbf{V} &= \mathbf{A}^H\left(\mathbf{A}\mathbf{A}^H + \lambda\mathbf{I}\right)^{-1},\\
\mathbf{w}_i &= \sqrt{p_i}\,\frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}.
\end{aligned} \tag{2-17}$$

公共流波束 $\mathbf{c}^*$ 从候选集 $\mathcal{C}$（各用户归一化 MRT 矢量、等权和归一化矢量及 MRT 矩阵主特征向量）中按最大化最弱用户等效 SINR 准则选取（$\tilde{\mathbf{v}}_i = \mathbf{w}_i/\sqrt{P_T}$）：

$$\begin{aligned}
\mathbf{c}^* &= \arg\max_{\mathbf{c}\in\mathcal{C}} \min_{u\in\{1,\dots,N_u\}} \frac{|\bar{\mathbf{h}}_u^H \mathbf{c}|^2}{N_0/P_T + \sum_{i\in\mathcal{S}_t} |\bar{\mathbf{h}}_u^H \tilde{\mathbf{v}}_i|^2},\\
\mathbf{w}_c &= \sqrt{p_0}\,\mathbf{c}^*.
\end{aligned} \tag{2-18}$$

记真实信道下接收功率 $a_{uc} = |\mathbf{g}_u^H \mathbf{w}_c|^2$、$a_{ui} = |\mathbf{g}_u^H \mathbf{w}_i|^2$。车辆 $u$ 解码公共流与经 SIC 消除后的私有流 SINR 分别为：

$$\gamma_{u,c} = \frac{a_{uc}}{N_0 + \sum_{i\in\mathcal{S}_t} a_{ui}},$$
$$\gamma_{u,p} = \frac{a_{uu}}{N_0 + \sum_{i\in\mathcal{S}_t,\,i\ne u} a_{ui} + \rho a_{uc}}. \tag{2-19}$$

香农块容量近似为 $B(\gamma) = n\log_2(1+\gamma)$（$n=144$）。第四章引入的短包有限码长近似公式为（**注**：模型仅采用二阶复 AWGN 正态近似数值界，未逐比特仿真 LDPC/Polar/Turbo 实体信道编译码器）：

$$B_{\mathrm{FBL}}(\gamma, \varepsilon_i) = \left[n\log_2(1+\gamma) - \sqrt{n\left(1-(1+\gamma)^{-2}\right)}\,\log_2(e)\,Q^{-1}(\varepsilon_i)\right]_+. \tag{2-20}$$

### 2.6 对比多址接入模型与功率网格搜索

表 2-2 汇总了全部对比多址方案的数学约束：

| 多址方案 | 模式限制 | 波束 / 功率约束 | SINR 特点 |
| :--- | :--- | :--- | :--- |
| `OMA-TDMA` | 仅单车私有流 $|\mathcal{S}|=1, \alpha=0$ | 全功率 $P_T$ 赋给单车 MRT | $\gamma_u = a_{uu}/N_0$，无多用户干扰 |
| `Common` | 纯公共流 $\alpha=1, \mathcal{S}=\emptyset$ | 全功率 $P_T$ 赋给 $\mathbf{c}^*$ | 受限于最弱车：$\min_u a_{uc}/N_0$ |
| `SDMA` | 仅私有流 $\alpha=0, \mathcal{S}\ne\emptyset$ | 稳健 RZF | $\gamma_{u,p} = a_{uu}/(N_0+\sum_{i\ne u}a_{ui})$ |
| `NOMA-2U` | 双用户功率域叠加（允许单车回退） | 4 个候选波束、6 档 $\alpha$ | 弱车抗干扰，强车 SIC 后解码 |
| `Switch` | 每槽二选一 `C` 或 `P`，**禁同槽 `M`** | 纯公共或纯私有 | 检验同槽叠加相对切换的边际增益 |
| **`RSMA`** | **允许 `C`、`P`、`M` 全模式** | $\alpha\in[0,1]$，总功率 $\le P_T$ | 公共与含残余 SIC 私有流同槽协同 |

*表 2-2 各对比多址接入方案的数学约束与干扰管理机制*

数学参考求解器初始模板覆盖纯公共流及非空子集上 $\alpha\in\{0,0.25,0.5,0.75\}$ 均分，随后以递减步长 $\delta\in\{0.2,0.1,0.05,0.025,0.0125,0.00625,0.003125\}$ 执行成对功率迁移，并对混合模式在 $t=1-\alpha=\exp(\eta),\ \eta\in[-14,0]$ 上执行 14 次对数三分细化；搜索评分函数为：

$$\mathcal{J}_{\mathrm{search}}(\mathbf{p}) = \frac{1}{24}\sum_{s=1}^{24}\left[c\,\mathbf{1}\!\left(\forall u,\, R_{u,0}^{(s)}\ge c\right) + \sum_{u=1}^{N_u} b_u\,\mathbf{1}\!\left(R_{u,0}^{(s)}\ge c \land R_{u,1}^{(s)}\ge b_u\right)\right]. \tag{2-21}$$

`NOMA-2U` 在有序双用户对 $(w,s)$、4 个波束方向（$\mathbf{b}_i, \mathbf{b}_j, \frac{\mathbf{b}_i+\mathbf{b}_j}{\|\mathbf{b}_i+\mathbf{b}_j\|_2}$ 及 $\mathbf{H}^H\mathbf{H}$ 主特征向量）与 6 档功率 $\alpha\in\{0.55,0.65,0.75,0.85,0.90,0.95\}$ 上评估速率：

$$\begin{aligned}
R_{w\to w} &= n\log_2\!\left(1+\frac{\alpha g_w}{N_0+(1-\alpha)g_w}\right),\\
R_{s\to w} &= n\log_2\!\left(1+\frac{\alpha g_s}{N_0+(1-\alpha)g_s}\right),\\
R_{s\to s} &= n\log_2\!\left(1+\frac{(1-\alpha)g_s}{N_0+\rho\alpha g_s}\right).
\end{aligned} \tag{2-22}$$

### 2.7 面向协同感知的语义与无线资源联合优化问题

综合第 2.3–2.6 节的全部模型，为在优化问题 `(P1)` 中保持纯数学符号表达，先定义以下集合与信息元组：

- $\mathcal{F}_{\mathrm{frag},t}$：第 $t$ 槽满足公共包按目标—等级键 $(k,j)$ 去重、同车—目标跨流续传保持等级 $j$ 一致且剩余字节为正的可行分片包集合；
- $\mathcal{J}_{\mathrm{comp},t}(u,k) \subseteq \mathcal{L}$：截至第 $t$ 槽全部字节分片已在时隙 $1,\dots,t$ 内成功收齐的目标 $(u,k)$ 等级集合；
- $\mathcal{I}_t = \bigl(\widehat{\mathbf{G}}_t, \boldsymbol{\sigma}_t^2, \hat{\mathbf{y}}, \mathbf{l}_{t-1}, \mathcal{H}_{\mathrm{frag},t-1}, \mathcal{H}_{\mathrm{ACK},t-1}\bigr)$：第 $t$ 槽因果可用在线信息集（分别对应估计信道、后验误差方差、路侧预测收益、已完整交付等级状态、残片缓存与历史 ACK 记录）。

由此，单个快照（$T=5$ 时隙）内的因果序贯语义与无线资源联合优化可统一表述为问题 **`(P1)`**（将**优化可行性约束 `C1–C5`** 与**环境解码及状态转移规则 `D1–D3`** 分类列出）：

$$\begin{aligned}
(\mathrm{P1})\quad \max_{\pi\in\Pi_{\mathrm{causal}}} \quad & \mathbb{E}_{\pi}\!\left[\frac{1}{T}\sum_{t=1}^{T} U_t\right] = \mathbb{E}_{\pi}\!\left[\frac{1}{T N_u}\sum_{t=1}^{T}\sum_{u=1}^{N_u}\sum_{k} r_{uk}\,y_{uk}(l_{uk,t})\right] \\
\mathrm{s.t.}\quad
&\mathrm{C1:}\quad m_t \in \{\mathrm{C}, \mathrm{P}, \mathrm{M}, \mathrm{idle}\},\quad \mathcal{S}_t \subseteq \{1,\dots,N_u\}, \\
&\mathrm{C2:}\quad \|\mathbf{w}_{c,t}\|_2^2 + \sum_{i\in\mathcal{S}_t} \|\mathbf{w}_{i,t}\|_2^2 \le P_T,\quad p_{0,t} \ge 0,\quad p_{i,t} \ge 0, \\
&\mathrm{C3:}\quad \begin{cases}
m_t=\mathrm{idle}\Rightarrow \mathcal{S}_t=\emptyset,\ \mathbf{w}_{c,t}=\mathbf{0},\ \mathbf{w}_{i,t}=\mathbf{0},\\
m_t=\mathrm{C}\Rightarrow \alpha_t=1,\ \mathcal{S}_t=\emptyset,\\
m_t=\mathrm{P}\Rightarrow \alpha_t=0,\ \mathcal{S}_t\ne\emptyset,\\
m_t=\mathrm{M}\Rightarrow 0<\alpha_t<1,\ \mathcal{S}_t\ne\emptyset,
\end{cases} \\
&\mathrm{C4:}\quad \mathcal{S}_t\ne\emptyset \Rightarrow \left(\beta_{i,t}\ge 0,\ \forall i\in\mathcal{S}_t,\quad \sum_{i\in\mathcal{S}_t}\beta_{i,t}=1\right), \\
&\mathrm{C5:}\quad \begin{cases}
\mathcal{R}_{c,t}\ne\emptyset \Rightarrow \displaystyle\sum_{f\in\mathcal{B}_{c,t}}(48 + 8b_f) \le \min_{u\in\mathcal{R}_{c,t}} \widehat{B}_{u,c,t},\\
\mathcal{R}_{c,t}=\emptyset \Rightarrow \mathcal{B}_{c,t}=\emptyset,\\
\displaystyle\sum_{f\in\mathcal{B}_{u,t}}(48 + 8b_f) \le \widehat{B}_{u,p,t},\quad \forall u\in\mathcal{S}_t,\\
(\mathcal{B}_{c,t}, \{\mathcal{B}_{u,t}\})\in\mathcal{F}_{\mathrm{frag},t},\quad b_f\in\mathbb{Z}_{>0},
\end{cases} \\
&\mathrm{D1:}\quad A_{uc,t} = \mathbf{1}\!\left[B_{c,t}=0 \lor B_{c,t}\le B_{u,c,t}^{\mathrm{real}}\right],\quad A_{up,t} = A_{uc,t}\,\mathbf{1}\!\left[B_{u,t}\le B_{u,p,t}^{\mathrm{real}}\right], \\
&\mathrm{D2:}\quad l_{uk,t} = \max\!\left(\{l_{uk,t-1}\} \cup \mathcal{J}_{\mathrm{comp},t}(u,k)\right),\quad l_{uk,0}=0, \\
&\mathrm{D3:}\quad (m_t, \mathcal{S}_t, \alpha_t, \boldsymbol{\beta}_t) = \pi(\mathcal{I}_t).
\end{aligned} \tag{2-23}$$

关于约束 `C3`、`C5` 与转移 `D2` 的边界说明如下：

- **空动作处理**：当当前时隙不存在未完成且具有正预测收益的语义目标（且未触发末时隙关键保护）时，系统选取空动作 $m_t=\mathrm{idle}$，不发射功率，状态保持 $l_{uk,t}=l_{uk,t-1}$；
- **空公共接收集合**：纯私有模式或空动作下无公共载荷发射，此时 $\mathcal{R}_{c,t}=\emptyset$，不再对空集合取最小值；
- **主方案与全点集对照等级分离**：`D2` 中主分级语义方案取等级集合 $\mathcal{L}=\{1,2\}$（旋转框与凸包）；等级 $j=4$（完整二维点集无损压缩）仅作为第 2.8 节与第 3.6 节的独立对照基线，不混入主方案动作空间。

在求解职责划分上，由策略网络或联合搜索决定的**决策变量**为发送模式 $m_t$、私有流用户子集 $\mathcal{S}_t$、公共流功率占比 $\alpha_t$ 及私有流功率分配份额 $\boldsymbol{\beta}_t$；稳健 RZF 私有波束 $\mathbf{w}_{i,t}$（式 2-17）、公共流波束 $\mathbf{c}_t^*$（式 2-18）、24 样本后验 10% 下分位容量 $\widehat{B}$、按单位比特预测收益排序的字节分片装包 $\mathcal{B}_{c,t}, \mathcal{B}_{u,t}$（式 2-5、2-6）以及解码账本更新（`D1`、`D2`）均由确定性算法子模块执行。此外，**`10 ms / 99%` 并非原始深度强化学习训练中的硬约束**，而是第四章中在固定策略上开展的后验可靠性与跨层时延条件可行域评价目标。

### 2.8 语义与多址对比实验

在算法留出验证集（37 个场景、185 个快照）上固定物理层开展语义与多址对比（图 2-3、图 2-4 及表 2-3；对应源码与汇总文件索引见附录 A）。

![语义表示对比](paper/figures/cn/fig01_semantic.png)

*图 2-3 不同语义表示方案在全环与近环上的重建指标对比*

![多址接入对比](paper/figures/cn/fig02_access.png)

*图 2-4 不同多址接入方案在统一语义框架下的性能对比*

| 分组 | 方案名称 | 全环 IoU (%) | 近环 IoU (%) | 参考差值 (全环 pp, 95% CI) | 胜/平/负 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 参考方案 | **RSMA (分级语义+相关性)** | **56.154** | **59.023** | 基准（双发 220/226） | — |
| 多址对照 | `OMA-TDMA` | 53.422 | 55.425 | +2.7315 [+2.1874, +3.2756] | 37/0/0 |
| 多址对照 | `SDMA` | 53.650 | 57.273 | +2.5032 [+1.9367, +3.0698] | 37/0/0 |
| 多址对照 | `NOMA-2U` | 54.101 | 57.697 | +2.0524 [+1.4852, +2.6195] | 36/0/1 |
| 多址对照 | `Common` | 55.658 | 58.523 | +0.4951 [+0.3067, +0.6835] | 31/0/6 |
| 多址对照 | `Switch` | 55.976 | 58.836 | +0.1774 [+0.0705, +0.2844]（近场 +0.1868） | 25/1/11 |
| 语义对照 | 全量二维无损压缩 | 51.834 | 56.811 | **+4.3198 [+3.6169, +5.0228]** | 36/0/1 |
| 语义对照 | 仅旋转框 | 55.036 | 57.158 | +1.1179 [+0.7472, +1.4887] | 33/0/4 |
| 语义对照 | 仅凸包 | 54.531 | 58.227 | +1.6226 [+1.1815, +2.0638] | 34/0/3 |
| 语义对照 | 仅按距离排序 | 55.710 | 58.623 | +0.4431 [+0.2032, +0.6831] | 26/0/11 |
| 语义对照 | 无相关性加权 | 56.667 | 58.515 | −0.5139 [−0.6762, −0.3517]（近场 **+0.5075**） | 3/0/34 |

*表 2-3 统一 37 场景语义表示与多址基线配对结果*

分级语义相对全量压缩提升 **4.3198 pp**；引入驾驶相关性以全环让渡 0.5139 pp 换取近环 **+0.5075 pp（32/1/4）**。在统一学习求解流程的多址确认实验（图 2-5）中，RSMA 取得 100J 效用 **4.9923** 与关键交付率 **96.97%**（较 `OMA` +1.2991、`NOMA-2U` +0.6616、`SDMA` +0.8434；需注各多址动作空间与单槽计算量不同）。按车辆数分层（表 2-4）可见，随车辆从欠载 $M=2$ 增至过载 $M=5$，RSMA 对 SDMA 与 NOMA-2U 的优势单调扩大；在固定五车 7 场景缩减天线数 $M_t\in\{4,3,2\}$ 时（表 2-5），`RSMA − SDMA` 由 +1.1847 扩大至 +1.8504。

![统一框架多址确认](downlink/audit/main_access/access_cn.png)

*图 2-5 统一学习框架下四类多址性能与耗时确认*

| 负载 ($M_t=4$) | $M$ | 场景/快照 | `OMA` | `NOMA-2U` | `SDMA` | `RSMA` | `RSMA−SDMA` | `RSMA−NOMA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 欠载 | 2 | 3 / 15 | 4.3626 (100.00%) | 5.2363 (100.00%) | 4.9891 (100.00%) | 5.2421 (100.00%) | +0.2530 | +0.0058 |
| 欠载 | 3 | 17 / 85 | 4.0915 (97.87%) | 4.6290 (96.43%) | 4.4501 (96.27%) | 5.1433 (98.34%) | +0.6932 | +0.5143 |
| 满载 | 4 | 10 / 50 | 2.9785 (92.80%) | 3.4812 (92.78%) | 3.2962 (91.61%) | 4.2007 (96.02%) | +0.9045 | +0.7195 |
| 轻度过载 | 5 | 7 / 35 | 3.4598 (94.33%) | 4.4314 (90.75%) | 4.2755 (86.99%) | 5.6494 (96.05%) | **+1.3739** | **+1.2180** |

*表 2-4 按车辆数分层的 100J 效用与交付率*

| 天线数 $M_t$ | 过载比 $M/M_t$ | `RSMA − OMA` | `RSMA − NOMA-2U` | `RSMA − SDMA` | `RSMA − Common` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 1.25 | +2.1252 | +1.2110 | +1.1847 | +0.3078 |
| 3 | 1.67 | +2.0316 | +1.1852 | +1.5489 | +0.2832 |
| 2 | 2.50 | +2.1111 | +1.1430 | +1.8504 | +0.3311 |

*表 2-5 固定五车 7 场景阵列规模敏感性（100J 效用差）*

### 2.9 本章小结

本章完整建立了面向协同感知的语义—RSMA 端到端模型，给出统一联合约束优化问题 `(P1)` 并明确决策变量与确定性计算模块的分工。实验验证了分级语义与驾驶相关性机制的显著收益，以及 RSMA 在强相关、高负载与少天线条件下的干扰管理优势。

---

## 第三章 基于 BC+PPO 的 RSMA 快速联合资源分配

### 3.1 问题求解难点

问题 `(P1)` 同时包含离散模式选择、指数级用户子集（$2^{N_u}-1$）、连续功率分配、后验分位采样与不可微的分片装包操作，属于典型的混合离散—连续非凸序列优化问题。数学参考求解器在 5 车场景下的中位耗时高达 **224.42 ms**，难以满足实时车联网调度需求。图 3-1 展示了本章提出的“离线 BC 预训练 + 配对 PPO 微调 → 在线 Top-$K$ 候选评估 + 功率细化 + 末槽保护”整体框架。

> **[此处待插图：图 3-1 BC+PPO 学习型求解器训练与在线部署框架图]**  
> *绘图标注建议*：明确分区画出**离线训练阶段**（数学近似联合搜索教师 → BC 行为克隆预训练 → 无价值头配对 PPO 微调）与**在线推理阶段**（12 维特征与相关性矩阵 → 冻结条件自回归策略网络 → 强制保留公共候选 + Top-$(K-1)$ 非公共候选 → 稳健 RZF 与后验容量装包评估 → 混合流功率赔率细化与末槽关键框保护 → 分片封装与解码更新）。

### 3.2 状态空间、12 维特征与混合动作空间

策略网络（隐藏宽度 32，激活函数 `Tanh`）输入零填充至 $M_{\max}=5$ 辆车的节点特征 $\mathbf{X}\in\mathbb{R}^{5\times 12}$（见表 3-1）与对角置零的归一化信道相关性矩阵 $C_{ij}=|\tilde{\mathbf{h}}_i^H \tilde{\mathbf{h}}_j|$。

| 维序号 | 特征含义 | 归一化 / 计算公式 |
| :---: | :--- | :--- |
| 0 | 车辆有效标志 | `1`（补齐位为 `0`） |
| 1 | 待升级目标数 | $|\mathcal{K}_u|/10$ |
| 2 | 待升级总预测收益 | $8\sum_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, \Delta\widehat{U}_{\mathrm{hull}})$ |
| 3 | 待升级框预测总收益 | $8\sum_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, 0)$ |
| 4 | 最大单目标预测收益 | $25\max_{k\in\mathcal{K}_u}\max(\Delta\widehat{U}_{\mathrm{box}}, \Delta\widehat{U}_{\mathrm{hull}})$ |
| 5 | 最优等级剩余总比特 | $\sum \mathrm{rem}_{uk}(j^*)/4000$ |
| 6 | 已接收残片总比特 | $\sum \mathrm{parts}_{uk}(j^*)/500$ |
| 7 | 归一化估计信道 SNR | $(10\log_{10}(P_T\|\mathbf{h}_u\|^2/N_0) - 40)/20$ |
| 8 / 9 | 与他车最大 / 平均相关性 | $\max_{j\ne u} C_{uj}$ / $\operatorname{mean}_{j\ne u} C_{uj}$ |
| 10 | 跨车共享待升级目标比例 | $|\{k\in\mathcal{K}_u:\mathrm{count}(k)>1\}|/\max(|\mathcal{K}_u|, 1)$ |
| 11 | 归一化时隙进度 | $(t-1)/4,\ t\in\{1,\dots,5\}$ |

*表 3-1 策略网络 12 维节点特征定义*

定义有效车辆嵌入 $\mathbf{f}_u = \phi_{\mathrm{enc}}(\mathbf{x}_u)x_{u,0}$、全局池化 $\bar{\mathbf{f}}=\frac{1}{N_u}\sum_u \mathbf{f}_u$、信道兼容性 $\mathrm{compat}_{ij}=(1-C_{ij})\,\mathrm{valid}_{ij}$ 及上下文向量 $\mathbf{c}_{\mathrm{ctx}}$：

$$\mathbf{c}_{\mathrm{ctx}} = \left[\frac{N_u}{5},\;\frac{1}{5}\sum_u a_u,\;\max_{i,j}\mathrm{compat}_{ij},\;\frac{\sum_{i,j}\mathrm{compat}_{ij}}{\max\!\left(\sum_{i,j}\mathrm{valid}_{ij}, 1\right)}\right]. \tag{3-1}$$

对全部 $2^5-1=31$ 个非空私有子集 $\mathcal{S}$，定义子集池化向量、组内平均相关性与单车—子集平均相关性：

$$\begin{aligned}
\mathbf{g}_{\mathcal{S}} &= \frac{1}{|\mathcal{S}|}\sum_{u\in\mathcal{S}}\mathbf{f}_u,\\
\mathrm{pair}_{\mathcal{S}} &= \frac{\sum_{i,j\in\mathcal{S},\,i\ne j} C_{ij}}{\max(|\mathcal{S}|(|\mathcal{S}|-1),1)},\\
\mathrm{link}_{u,\mathcal{S}} &= \frac{1}{|\mathcal{S}|}\sum_{j\in\mathcal{S}} C_{uj}.
\end{aligned} \tag{3-2}$$

条件自回归策略将联合动作 $a_t = (m_t, \mathcal{S}_t, \mathbf{z}_t)$ 分解为模式、私有用户子集与 6 维连续功率对数几率三个条件分布之积：

$$\pi_\theta(a_t\mid s_t) = \pi_\theta(m_t\mid s_t)\cdot \bigl[\pi_\theta(\mathcal{S}_t\mid s_t,m_t)\bigr]^{\mathbf{1}[m_t\ne \mathrm{C}]}\cdot \prod_{d=0}^{5}\mathcal{N}\!\left(z_{t,d};\,\mu_{\theta,d}(s_t,m_t,\mathcal{S}_t),\,\sigma_d^2\right)^{M_d(j_t)}, \tag{3-3}$$

其中动作索引 $j_t\in\{0,1,\dots,62\}$ 编码离散动作（$j_t=0$ 表示纯公共流 $\mathrm{C}$；$1\le j_t\le 31$ 表示纯私有流 $\mathrm{P}$；$32\le j_t\le 62$ 表示混合流 $\mathrm{M}$，对应非空子集下标 $q_t=(j_t-1)\bmod 31$）。**动作维度掩码**机制包含两层：

1. **子集可行性掩码**：在子集分布 $\pi_\theta(\mathcal{S}\mid s,m)$ 的归一化前，凡包含无待升级目标车辆（$x_{u,1}\le 0$）的子集，其对数几率置为 $-10^9$，确保采样与概率仅落在有效子集上；
2. **连续功率维度掩码** $\mathbf{M}(j)\in\{0,1\}^6$：$M_0(j)=\mathbf{1}[m(j)=\mathrm{M}]$ 控制公共/私有分拆对数几率 $z_0$；$M_i(j)=\mathbf{1}[i\in\mathcal{S}(j)]$（$i=1,\dots,5$）控制各私有流相对功率对数几率 $z_i$。非激活维度不计入式 (3-3) 的高斯对数概率、式 (3-5) 的回归损失及连续熵正则项。

连续高斯分布采用两个可学习的共享对数标准差（$\sigma_0$ 对应 $z_0$，$\sigma_1$ 对应 $z_{1\dots 5}$，训练时裁剪至 $[-4,1]$），经以下映射得到公共流与私有流功率份额：

$$\begin{aligned}
p_0 &= \begin{cases} 1, & m=\mathrm{C},\\ 0, & m=\mathrm{P},\\ \sigma(z_0), & m=\mathrm{M}, \end{cases}\\
p_i &= (1-p_0)\frac{\exp(z_i)}{\sum_{u\in\mathcal{S}}\exp(z_u)},\qquad i\in\mathcal{S}.
\end{aligned} \tag{3-4}$$

### 3.3 BC 预训练与配对 PPO 微调算法

1. **行为克隆（BC）预训练目标**：在 35 个训练快照上收集数学近似联合搜索算法生成的教师示范，最小化交叉熵与掩码 `SmoothL1` 混合损失（`Adam`，学习率 `0.003`，批大小 $B=128$，训练 `50` 轮）。各分项均**按完整批大小 $B$ 取平均**（即便纯公共流样本在子集项中被掩蔽，分母仍为 $B$）：
$$\begin{aligned}
\mathcal{L}_{\mathrm{BC}} &= \frac{1}{B}\sum_{b=1}^{B}\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{\mathrm{mode},b}, m_b^*) \\
&\quad + \frac{1}{B}\sum_{b=1}^{B}\mathbf{1}[j_b^*\ne 0]\,\mathcal{L}_{\mathrm{CE}}(\tilde{\boldsymbol{\ell}}_{\mathrm{group},b}, q_b^*) \\
&\quad + \frac{0.35}{B}\sum_{b=1}^{B}\sum_{d=0}^{5} M_d(j_b^*)\,\operatorname{SmoothL1}(\mu_{b,d}, z_{b,d}^*),
\end{aligned} \tag{3-5}$$
其中 $\tilde{\boldsymbol{\ell}}_{\mathrm{group},b}$ 表示施加子集可行性掩码后的对数几率。
2. **无价值头配对 PPO 微调**：为避免小样本训练中独立价值头估计的高方差，对每个采样状态复制一份环境执行贪心参考后缀轨迹，并在原环境中继续执行**单条采样轨迹**。整条轨迹结束后，逆序累计真实采样回报并减去对应状态的参考后缀回报，得到配对优势：
$$\begin{aligned}
A_t^{\mathrm{raw}} &= 10\sum_{\tau=t}^{5}\bigl(U_\tau^{\mathrm{sample}} - U_\tau^{\mathrm{ref}}(s_t)\bigr),\\
A_t &= \frac{A_t^{\mathrm{raw}} - \bar{A}}{\operatorname{std}(A^{\mathrm{raw}}) + 10^{-6}}.
\end{aligned} \tag{3-6}$$
定义新旧策略的**联合动作概率比**为：
$$q_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)} = \exp\!\bigl(\log\pi_\theta(a_t\mid s_t) - \log\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)\bigr).$$
对于给定的采样动作，联合对数概率由模式选择对数概率、有效用户子集选择对数概率及激活连续功率维度的对数概率密度之和构成；新旧策略在相同动作及相同掩码下计算概率比。带熵正则化的裁剪 PPO 目标为：
$$\max_\theta\ \mathbb{E}\!\left[\min\!\bigl(q_t(\theta) A_t,\;\operatorname{clip}(q_t(\theta), 0.8, 1.2) A_t\bigr)\right] + 0.01 H_{\mathrm{mode}} + 0.005 H_{\mathrm{group}} + 0.001 H_{\mathrm{pow}}, \tag{3-7}$$
其中 $H_{\mathrm{mode}}$ 为批平均模式熵，$H_{\mathrm{group}}$ 为经 $\mathbf{1}[m\ne\mathrm{C}]$ 掩码后按全批平均的子集熵，$H_{\mathrm{pow}} = \frac{1}{B}\sum_b\sum_d M_d(j_b)\log\sigma_d$ 为激活连续维度的对数标准差均值。

与“每个时隙均从头重新采样一条完整后缀”相比，实际采用的**单条采样轨迹 + 逐状态贪心参考后缀**（见**算法 3-1**）使同一轨迹各时隙共享采样状态序列，而每个参考分支从深拷贝快照出发按确定性贪心策略运行至末时隙，显著降低了方差与采样计算开销。

**算法 3-1　BC 预训练与无价值头配对 PPO 离线微调算法**

```text
输入：训练集 35 个快照 D_train、数学近似联合搜索教师、随机种子 seed
输出：冻结策略网络参数 θ*

// 阶段 1：行为克隆 (BC) 预训练（仅用数学教师示范）
1: 在 D_train 上以 6 组信道抽样运行数学教师，收集示范 {(x, j*, z*)}
2: 初始化策略网络 θ；用 Adam(lr=0.003, batch=128) 训练 50 轮，最小化式 (3-5)
   （子集与回归项均按掩码后除以完整批大小 B 平均）

// 阶段 2：无价值头配对 PPO 微调（单条采样轨迹 + 逐状态贪心参考后缀）
3: 仅优化演员参数（剔除 critic 分支参数），优化器为 Adam(lr=1e-4)
4: for epoch = 1 to 24 do
5:     buf <- []
6:     随机抽取 24 个快照；对每个快照 g 及其 5 槽信道 {(H_t, G_t, post_t)}_{t=1..5}：
7:         pair <- (empty(g), {}); samples <- []; r <- []; ref <- []
8:         for t = 1 to 5 do                               // 代码索引 t_idx = t - 1
9:             // (a) 隔离随机数状态，深拷贝当前环境，运行贪心参考后缀至末槽
10:            q <- deepcopy(pair); s <- []
11:            for u = t to 5 do
12:                q, v_ref <- step(q, u, greedy=True); s.append(v_ref)
13:            end for
14:            ref[t] <- sum(s)                            // 状态 pair 下贪心后缀累计回报
15:            // (b) 在原始环境中采样当前槽动作并推进唯一一条采样轨迹
16:            pair, v_smp <- step(pair, t, greedy=False)
17:            if 当前槽活跃且 x_t is not None then
18:                samples.append((x_t, j_t, z_t, log π_old(a_t|s_t), t))
19:            end if
20:            r[t] <- v_smp                               // v_smp = 10 * U_t
21:        end for
22:        // (c) 整条轨迹完成后逆序累计真实回报，减去对应参考后缀回报
23:        for t = 5 down to 1 do ret[t] <- sum_{τ=t}^5 r[τ]
24:        for (x_t, j_t, z_t, lp_old, t) in samples do
25:            buf.append((x_t, j_t, z_t, lp_old, ret[t] - ref[t]))
26:        end for
27:    end for
28:    在 buf 上执行批内优势标准化：A_t <- (A_t^raw - mean) / (std + 1e-6)
29:    for k = 1 to 4 do
30:        重算掩码后联合对数概率 log π_θ(a_t|s_t) 与概率比 q_t(θ) = exp(lp - lp_old)
31:        按式 (3-7) 计算负裁剪目标与熵正则损失，反向传播，梯度范数裁剪 ≤ 1.0，更新 θ
32:    end for
33: end for
34: 保存并冻结 θ*（在线部署阶段不再调用数学教师）
```

![训练曲线](paper/figures/cn/fig10_training.png)

*图 3-2 BC 预训练与无价值头配对 PPO 训练曲线*

### 3.4 在线候选生成、功率细化与末槽保护

在线推理每槽强制保留纯公共候选 `C` 及前 $K-1$ 个高概率非公共候选（`K2r` / `K5r`）。若胜出动作为混合流 `M`，则测试赔率缩放 $s_p\in\{0.5, 2.0\}$：

$$\alpha'(s_p) = \frac{s_p\,\alpha}{1 - \alpha + s_p\,\alpha}. \tag{3-8}$$

在第 5 时隙（$t=5$，代码索引 `t_idx=4`）启用末时隙词典序关键语义保护策略时，记动作 $a$ 对应的预期完成关键基础框数为 $N_{\mathrm{crit}}(a)$、预期驾驶效用增益为 $\Delta\widehat{U}(a)$、残片推进进度为 $\Phi_{\mathrm{frag}}(a)$，则按三级字典序初选动作：

$$\arg\max_{a}\ \bigl(N_{\mathrm{crit}}(a),\ \Delta\widehat{U}(a),\ \Phi_{\mathrm{frag}}(a)\bigr). \tag{3-9}$$

修正后的完整在线推理伪代码见**算法 3-2**（已与实际代码对齐，修正了 `x is None` 直接跳过、波束变量赋值、功率细化原收益比较及统一时隙编号问题）：

**算法 3-2　在线 `K5r` 候选评估、功率细化与末槽保护推理算法**

```text
输入：快照车辆组 g、5 槽信道 {(H_t, G_t, post_t)}_{t=1..5}、预测器 model、冻结策略 net、
      候选上限 K ∈ {2,5}、细化开关 refine_flag、保护开关 use_lex、关键需求集 crit_set
输出：5 槽动作轨迹 {act_t} 与语义状态 st

1: st <- empty(g); led <- {}
2: for t = 1 to 5 do                                         // 对应代码索引 t_idx = t - 1
3:     if t == 1 then encode(model, g)                       // 首槽执行一次语义特征预测与编码
4:     base_active <- 存在未完成且预测正增益的目标
5:     crit_undeliv <- (t == 5) and 存在尚未完整交付的关键需求 crit_set
6:     active <- base_active or (use_lex and crit_undeliv)   // 末槽关键门控
7:     act <- None; w <- None
8:     if active then
9:         (h, var, S) <- post_t(g, H_t, e=0.02, rng(g, t-1))
10:        (c_0, w_0) <- eval_common_cand(h, var, S)         // 即使 x is None 仍保留公共候选 C
11:        cs <- [c_0]; ws <- [w_0]; ps <- [None]
12:        x <- observe(g, st, H_t, t-1)
13:        props <- learned_topk(net, x, K) if x is not None else []
14:        for (j, z) in props do
15:            (p, ids) <- power_map(j, z, |g|)
16:            (c_i, w_i) <- eval_pm_cand(h, var, S, p, ids, 'M' if j>31 else 'P')
17:            cs.append(c_i); ws.append(w_i); ps.append(p)
18:        end for
19:        act <- select(g, st, 'CPM', cs, lexico=(use_lex and t==5))
20:        if act is not None then
21:            ix <- act.idx; w <- ws[ix]                    // 显式绑定所选候选对应的波束
22:            if refine_flag and act.mode == 'M' then
23:                c0 <- count_crit_done(act, st)
24:                (act_r, w_r) <- refine(g, st, h, var, S, ps[ix], act.ids, act, w)
25:                                                          // refine 内部先按原收益判 alt[0] > act[0]
26:                if (not (use_lex and t==5)) or (count_crit_done(act_r, st) >= c0) then
27:                    act <- act_r; w <- w_r                // 末槽额外校验关键基础框完成数不下降
28:                end if
29:            end if
30:        end if
31:    end if
32:    wire(g, act)                                          // 按 >HHH 48 bit 头封装字节流
33:    (st, led) <- apply(st, led, act, 'CPM', w, G_t, t-1)  // 真实信道 G_t 解码与账本更新
34: end for
```

### 3.5 算法计算复杂度分析

记单快照服务车辆数为 $N_u$、发射天线数为 $M_t$、后验信道样本数为 $N_s = 24$、待装包语义记录总数为 $L$。

- **数学近似联合搜索**：需枚举全部 $2^{N_u}-1$ 个非空私有用户子集及多档初始功率模板，并在递减步长 $\delta$ 与 14 次三分搜索中反复调用稳健 RZF 矩阵求逆（单次 $O(|\mathcal{S}|^3 + |\mathcal{S}|^2 M_t)$）、公共波束选择与 $N_s$ 样本速率计算，其主要搜索开销随用户数呈**指数级增长 $O(2^{N_u} \cdot G_p \cdot N_s M_t^3)$**（其中 $G_p$ 为功率搜索评估次数）。
- **学习型候选求解器**：策略网络虽然仅挑选 $K$ 个最终候选（$K\in\{2,5\}$）执行波束计算、后验容量与贪心装包（装包排序为 $O(L\log L)$），但在前向传播中**仍需对全部 $2^{N_u}-1$ 个子集掩码执行特征池化与打分**（当 $N_u \le M_{\max}=5$ 时上界为 31）。因此，**不能简单宣称该学习型求解器的渐近整体复杂度为 $O(1)$**；其实际大幅加速源于将昂贵的“全子集波束求逆 + 后验速率 + 功率迭代搜索”压缩为“轻量网络前向打分 + 至多 $K$ 次候选验证 + 1 次可选功率细化”。

### 3.6 求解器与联合消融实验

图 3-3 与图 3-4 展示 37 场景 Part C 求解器性能及分车数耗时扩展（原始未加速计时口径）。

![求解器性能对比](paper/figures/cn/fig04_solvers.png)

*图 3-3 不同求解器在 37 场景下的效用与关键交付率对比*

![求解器时延扩展](paper/figures/cn/fig05_latency.png)

*图 3-4 数学搜索与学习型求解器随车辆数增加的耗时扩展曲线*

| 方案 | 模式 | 100J | 双发 % | 私有有效 % | P50 / P95 ms | 关键交付 % | 整车全收 % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Common` | 无保护 / 末槽保护 | 4.7566 / 4.7557 | 0 / 0 | 0 / 0 | 0.39/2.90 · 0.41/2.91 | 95.45 / 98.88 | 85.49 / 97.17 |
| 数学搜索 | 无保护 / 末槽保护 | 4.9812 / 4.9778 | 40.22 / 39.68 | 25.72 / 25.67 | 21.48/234.32 · 21.73/231.98 | 97.06 / 99.87 | 89.38 / 99.47 |
| 强启发式 | 无保护 / 末槽保护 | 4.9500 / 4.9490 | 37.62 / 37.95 | 18.03 / 18.21 | 1.52/4.17 · 1.53/4.24 | 96.74 / 99.69 | 88.50 / 98.94 |
| 纯 BC (`K5r`) | 无保护 / 末槽保护 | 4.9800 / 4.9791 | 40.63 / 41.06 | 23.01 / 23.01 | 3.13/5.93 · 3.16/5.90 | 96.95 / 99.78 | 89.09 / 99.35 |
| **BC+PPO (`K5r`)** | **无保护 / 末槽保护** | **4.9923 / 4.9914** | 41.66 / 41.98 | 22.73 / 22.78 | **3.15/5.93 · 3.18/5.93** | **96.97 / 99.76** | **89.14 / 99.17** |

*表 3-2 统一 37 场景求解器性能与原始未加速耗时（BC+PPO `K2r` 无保护/末槽保护效用为 4.9579/4.9563，耗时 2.21/4.93 与 2.23/5.01 ms）*

配对检验表明：`BC+PPO K5r` 相对 `Common`（+0.2357）、强启发式（+0.0423）和 `K2r`（+0.0344）均显著提升；与数学搜索差值区间跨零（`+0.0111 [-0.0126, +0.0347]`），而原始中位耗时整体缩短为 **1/6.82**（5 车 `224.42 ms → 3.41 ms`，加速 **65.8×**）；**相对纯 BC 差值区间跨零（`+0.0123 [-0.0001, +0.0248]`, `sign_p=0.8679`, `wilc_p=0.1126`），不能据此将整体增益单独归因于 PPO 微调**。末槽保护使效用变化仅 `-0.0010`，关键交付提升 `+2.5597 pp`（13,420/13,452），整车全交付提升 `+9.0106 pp`（图 3-5）。独立 6 种子联合消融（图 3-6、表 3-3，加速计时批次）进一步确认完整方案较禁止同槽叠加的 `Switch` 提升 **+0.11318（28/2/7, $p=0.00051$）**，双发/双收结构见图 3-7。

![末槽保护](paper/figures/cn/fig06_qos.png)

*图 3-5 末槽字典序保护对关键目标与整车交付率的提升*

![联合消融](paper/figures/cn/fig03_joint.png)

*图 3-6 独立 6 种子联合消融对比*

![双流激活](paper/figures/cn/fig11_streams.png)

*图 3-7 RSMA 双流激活与有效交付结构*

| 独立训练方案（37 场景，5,550 槽） | 100J | 全局 % | 近场 % | 关键交付 % | 双发/双收 | 加速耗时 P50/P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **完整方案（RSMA+分级无反馈）** | **4.99231** | **56.2016** | **59.0153** | **96.974** | 2312/2257 | 2.000 / 3.831 |
| `Switch`（禁同槽叠加） | 4.87912 | 55.9531 | 58.7648 | 96.432 | 0/0 | 1.747 / 3.531 |
| `SDMA`（仅私有流） | 4.14889 | 53.5925 | 57.2052 | 92.105 | 0/0 | 1.688 / 3.367 |
| 全量二维点集（RSMA） | 3.55844 | 51.6855 | 56.6262 | 78.040 | 1529/1470 | 1.833 / 5.000 |

*表 3-3 独立 6 种子联合消融结果（37 场景加速计时批次）*

### 3.7 本章小结

本章完整给出学习型快速求解器的网络结构、训练算法（算法 3-1）、修正后的在线推理流程（算法 3-2）与复杂度分析，通过实验验证了高车数显著加速、同槽双流叠加收益和末槽关键交付保护效果，并严谨界定了 PPO 独立归因边界。

---

## 第四章 面向 URLLC 的关键语义交付与可靠性分析

### 4.1 关键语义需求与三个论证层次

针对驾驶安全敏感的关键语义需求（$3\le\|\mathbf{d}_{uk}\|_2\le 30\text{ m}$ 且 $b_{uk}\le 15\text{ m}$），本章探讨 **10 ms 内交付 99%** 这一**本文自设的研究目标**（不等同于 ITU-R M.2410-0 的 32 B / 1 ms / 99.999% 或 3GPP TS 22.186 中特定业务的标准认证 [14], [15]）。分析严格区分以下三个层次：

1. **有限码长理论近似层**：给定 SINR、码长 $n=144$ 与目标误块率下的数值近似载荷界（**未实现实体 LDPC/Polar/Turbo 码字级编译码器**）；
2. **条件可行域层**：在明确的计算、空口、ACK 反馈与切换预算假设下，关键需求在 10 ms 内完成的充分条件；
3. **CPU 软件原型实测层**：当前通用单线程 Python/CPU 实现下的实际串行截止交付表现。

图 4-1 展示了跨层计算—空口—ACK 联合时延与可靠性模型。

> **[此处待插图：图 4-1 URLLC 跨层计算—空口—ACK 联合时延与可靠性模型图]**  
> *绘图标注建议*：按时间轴画出时隙 1 计算 $c_1$、空口传输 `1 ms`（FBL 门限校验）、ACK 反馈等待 $a$、时隙 2 计算 $c_2$、空口传输 `1 ms` 及与截止时间 $10\text{ ms}$ 的判定分支（按时完成 / 超时违约）。

### 4.2 有限码长近似与 SIC 误差传播

规划与接收按单槽事件数均分 $10^{-5}$ 总目标错误预算：

$$\begin{aligned}
m_{\mathrm{plan}} &= \mathbf{1}_{\mathrm{C,M}} N_u + |\mathcal{S}|,\\
m_{\mathrm{rx}} &= \mathbf{1}[B_c > 0]|\mathcal{R}| + |\mathcal{P}|,\\
\varepsilon_i &= \frac{10^{-5}}{m},\qquad m > 0.
\end{aligned} \tag{4-1}$$

由于车辆 $u$ 私有解码以公共流 SIC 成功消除为前提，联合错误概率满足：

$$p_{u,\mathrm{joint}} = p_{u,c} + (1 - p_{u,c})\,p_{u,p\mid c} \le p_{u,c} + p_{u,p\mid c}. \tag{4-2}$$

对通过门限的事件集合 $\mathcal{A}$ 反解二阶正态近似误块率：

$$\begin{aligned}
\widehat{\varepsilon}_i &= Q\!\left(\frac{n\log_2(1+\gamma_i) - B_i}{\sqrt{n\left(1-(1+\gamma_i)^{-2}\right)}\,\log_2 e}\right),\\
S_{\mathrm{BLER}} &= \sum_{i\in\mathcal{A}}\widehat{\varepsilon}_i,\\
M_{\mathrm{BLER}} &= \max_{i\in\mathcal{A}}\widehat{\varepsilon}_i.
\end{aligned} \tag{4-3}$$

### 4.3 关键语义保护机制与互斥交付账本

将需求首次完整解码收到旋转框或凸包的时刻记为 $\tau_k = \min\{T_t : L_{kt}\in\{1,2\}\}$（未完成取 $\infty$），则违约率、交付率与逐车全收率为：

$$\begin{aligned}
\widehat{p}_{\mathrm{vio}}(D) &= \frac{1}{|\mathcal{D}|}\sum_{k\in\mathcal{D}}\mathbf{1}[\tau_k > D],\\
\widehat{R}(D) &= 1 - \widehat{p}_{\mathrm{vio}}(D),\\
R_{\mathrm{car}}(D) &= \frac{1}{|\mathcal{V}_+|}\sum_{u\in\mathcal{V}_+}\mathbf{1}\!\left[\max_{k\in\mathcal{D}_u}\tau_k \le D\right].
\end{aligned} \tag{4-4}$$

所有需求互斥归入按时完成、超时完成、解码失败、仅有残片与未排期五类：

$$N_{\mathrm{req}} = N_{\mathrm{ok}} + N_{\mathrm{late}} + N_{\mathrm{dec}} + N_{\mathrm{frag}} + N_{\mathrm{unsched}}. \tag{4-5}$$

### 4.4 计算与传输联合时延及条件可行域

含实测在线计算时长 $c_t$、单槽 $1\text{ ms}$ 空口传输、相邻时隙间 ACK 反馈等待 $a$ 与未建模系统开销 $h$ 的串行总时延与 $10\text{ ms}$ 允许计算预算为：

$$\begin{aligned}
T_m &= \sum_{t=1}^{m} c_t + m + (m-1)a + h,\\
B_m &= 10 - m - (m-1)a - h.
\end{aligned} \tag{4-6}$$

为区分纯空口可靠性评价与计入计算时延后的截止时间可靠性评价，对第 $i$ 条关键语义需求（$i=1,\dots,N$），记 $\mathcal{E}_i^{\mathrm{air}}$ 为该需求在前 $m_i$ 个时隙内通过有限码长门限并完整交付的事件，定义两个二元指示变量：

$$\begin{aligned}
I_i^{\mathrm{air}} &= \mathbf{1}\{\mathcal{E}_i^{\mathrm{air}}\},\\
I_i^{D} &= I_i^{\mathrm{air}}\,\mathbf{1}\{T_{m_i} \le D\}.
\end{aligned}$$

其中 $I_i^{\mathrm{air}}$ 用于纯空口交付率统计，$I_i^{D}$ 用于截止时间 $D$ 内的按时交付率统计。记第 $t$ 槽所有通过门限校验事件的二阶正态近似误块率之和为 $b_{i,t}=\sum_{e\in\mathcal{A}_{i,t}}\widehat{\varepsilon}_e$，则计入残余误块后的保守违约风险工程估计为：

$$\widehat{P}_{\mathrm{vio}}^{D} \lesssim 1 - \frac{1}{N}\sum_{i=1}^{N} I_i^{D} + \frac{1}{N}\sum_{i:\,I_i^{D}=1}\min\!\left(1,\sum_{t=1}^{m_i} b_{i,t}\right). \tag{4-7}$$

（将式中的 $I_i^{D}$ 替换为 $I_i^{\mathrm{air}}$ 即得纯空口口径下的风险估计 $\widehat{P}_{\mathrm{vio}}^{\mathrm{air}}$。）

为分析满足自设 $10\text{ ms}/99\%$ 研究目标的充分条件，在与评价口径相同的关键需求抽样分布及等权口径下，定义总违约事件 $\mathcal{V}_D$（所抽需求未能在 $10\text{ ms}$ 内无误完成交付）以及三个分项失败事件：

- **$E_1$**：未能在前 $m$ 个时隙内通过有限码长门限完成关键语义交付，$\Pr(E_1) = 1 - F_m$（其中 $F_m$ 为截至第 $m$ 槽的纯空口门限交付率）；
- **$E_2$**：截至第 $m$ 槽的累计计算与通信总时延超过 $10\text{ ms}$ 截止期限（$\sum_{t=1}^m c_t > B_m$），$\Pr(E_2) = q_m$；
- **$E_3$**：在前 $m$ 槽通过门限且未超时后，空口短包传输仍发生残余解码错误。

因 $\mathcal{V}_D \subseteq E_1 \cup E_2 \cup E_3$，以下严格区分**严格事件联合界**与**有限码长近似下的工程风险估计**两个层次：

1. **严格事件联合界**（不依赖任何正态近似误差假设）：
$$\begin{aligned}
P_{\mathrm{vio}} &= \Pr(\mathcal{V}_D) \\
&\le \Pr(E_1 \cup E_2 \cup E_3) \\
&\le \Pr(E_1) + \Pr(E_2) + \Pr(E_3) \\
&= (1 - F_m) + q_m + \Pr(E_3).
\end{aligned}$$
2. **有限码长二阶正态近似下的工程风险估计**：以开发验证集样本估计 $\widehat{F}_m, \widehat{q}_m$ 替代总体概率，并以二阶正态近似误块项 $\widehat{\delta}_m$ 近似刻画 $\Pr(E_3)$（注意近似误块率本身**不能**自动视为严格概率上界），可得工程风险估计与参考判据：
$$\widehat{P}_{\mathrm{vio}} \lesssim (1 - \widehat{F}_m) + \widehat{q}_m + \widehat{\delta}_m \le 0.01. \tag{4-8}$$

需进一步区分**可用风险预算**（$0.01 - (1 - \widehat{F}_m)$）、**有限样本估计**（$\widehat{F}_m, \widehat{q}_m, \widehat{\delta}_m$）与**总体概率保证**：若要在独立同分布伯努利假设下以零失败证明总体错误率的单侧 95% 置信上限低于 $10^{-5}$，则至少需要 $N \ge \frac{\ln 0.05}{\ln(1-10^{-5})} \approx 299{,}572$ 次独立试验。当前数据集规模远低于该门槛，因此式 (4-8) 仅用于现有仿真模型与样本条件下的可行域分析。

### 4.5 实验结果及适用边界

![有限码长交付对比](paper/figures/cn/fig07_fbl.png)

*图 4-2 不同规划—评估组合（Sh–Sh / Sh–FBL / FBL–FBL）下的交付率与效用对比*

1. **有限码长双侧对齐（表 4-1，末时隙词典序保护，纯空口口径）**：若仍采用香农近似规划而以短包有限码长门限验收（Sh–FBL），算法留出验证集违约率升至 **7.43%**（开发验证集达 **12.40%**）；采用有限码长双侧一致方案（FBL–FBL）后，算法留出验证集纯空口关键交付率保持在 **99.74%**（13,417/13,452，违约率 0.26%），单事件最大反解 BLER 均低于 $10^{-5}$ 量级。

| 数据集 | 方案组合 | 成功 / 总数 | 违约 % | 全收 % | 100J | 公/私通过 % | 最大 BLER (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 开发验证集（21 场景） | 五候选求解器 / Sh–Sh | 8,601/8,604 | 0.03 | 99.84 | 4.9608 | 96.50 / 90.35 | — |
| 开发验证集（21 场景） | 五候选求解器 / Sh–FBL | 7,537/8,604 | **12.40** | 80.23 | 3.7295 | 65.85 / 32.87 | 4.79e-06 / 7.86e-06 |
| 开发验证集（21 场景） | **五候选求解器 / FBL–FBL** | **8,595/8,604** | **0.10** | **99.51** | **4.9062** | **96.95 / 90.32** | 4.59e-06 / 4.26e-06 |
| 算法留出验证集（37 场景） | 五候选求解器 / Sh–Sh | 13,420/13,452 | 0.24 | 99.17 | 4.9912 | 97.38 / 89.92 | — |
| 算法留出验证集（37 场景） | 五候选求解器 / Sh–FBL | 12,452/13,452 | **7.43** | 86.55 | 3.9849 | 69.08 / 37.63 | 3.32e-06 / 8.30e-06 |
| 算法留出验证集（37 场景） | **五候选求解器 / FBL–FBL** | **13,417/13,452** | **0.26** | **99.12** | **4.8900** | **97.35 / 89.68** | 4.21e-06 / 6.38e-06 |

*表 4-1 开发验证集与算法留出验证集的有限码长双侧对齐结果（末时隙保护，纯空口口径）*

2. **CPU 软件原型实测（串行截止时间）**：将单线程 Python/CPU 决策时间串行计入总时延后，算法留出验证集上五候选学习型求解器（FBL–FBL、末时隙保护）在 **10 ms** 下平均交付率仅 **45.98%**（范围 `14.47%–74.55%`），20 ms 为 **87.75%**，50 ms 为 **99.60%**。开发验证集加速计时结果（图 4-3）表明，10 ms 下需将双候选/五候选学习型求解器的 CPU 耗时分别压缩至原值的 **67.92% / 64.88%** 方可追平高公共功率占比启发式算法（88.87%）。

![截止时间交付率](paper/figures/cn/fig08_deadlines.png)

*图 4-3 开发验证集串行截止时间交付率对比*

3. **开发验证集条件可行域与风险预算分析（持续保护策略，与算法留出验证集上的末时隙保护评估口径加以区分）**：在开发验证集（21 场景，FBL–FBL 口径）将关键保护贯穿各时隙的持续保护策略在两槽与三槽的纯空口样本累计交付率分别达 **99.14%**（种子 4 最低 98.88%）与 **100.00%**（表 4-2、图 4-4、图 4-5）。结合式 (4-8) 可得表 4-3 所示的可用风险预算对比：一槽交付率仅 84.43%，无法满足 99% 目标；两槽虽平均达 99.14%，但留给计算超时与残余误块的总预算**仅 0.14 个百分点**，对计算时延尾部极其敏感；三槽则保留完整的 **1.00 个百分点**预算，同时在 ACK 等待为 `0 / 0.2 / 0.5 ms` 时，2 槽与 3 槽允许的单槽计算均值分别为 `4.0 / 3.9 / 3.75 ms` 与 `2.333 / 2.2 / 2.0 ms`。种子 0 五轮原型回放中，加速持续保护版在 ACK=`0/0.2/0.5 ms` 下的 10 ms 按时率分别为 **96.93% / 95.69% / 95.01%**，理想计算—空口重叠上界为 **98.88%**（7,090/7,170）。

![处理预算与可行域](paper/figures/cn/fig09_budget.png)

*图 4-4 10 ms 处理预算与可行域边界*

![条件可行域详情](downlink/audit/urllc_region_dev/region.png)

*图 4-5 开发验证集违约率代理与累计计算预算实测对比*

| 策略（开发验证集，FBL–FBL） | 1 槽 % | 2 槽 % | 3 槽 % | 4 槽 % | 5 槽 % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 末时隙词典序保护 | 73.09 | 89.23 | 94.06 | 95.78 | 99.90 |
| **持续保护 BC+PPO** | **84.43** | **99.14** | **100.00** | **100.00** | **100.00** |
| 公共流快通道 | 80.61 | 96.65 | 98.95 | 99.51 | 99.65 |
| 启发式快通道 | 83.75 | 98.26 | 99.72 | 99.72 | 99.72 |

*表 4-2 开发验证集不同保护策略在 1–5 时隙内的纯空口累计交付率*

| 保护槽数 $m$ | 纯空口样本交付率 $F_m$ | 未交付比例 $1-F_m$ | 留给超时与残余误块的风险预算 $0.01-(1-F_m)$ | 单槽均值预算（ACK=0 / 0.2 / 0.5 ms） |
| :---: | :---: | :---: | :---: | :---: |
| 1 槽 | 84.43% | 15.57% | 无法满足 99% 目标 | 9.000 / 9.000 / 9.000 ms |
| 2 槽 | 99.14% | 0.86% | **0.14 个百分点**（尾部极敏感） | 4.000 / 3.900 / 3.750 ms |
| 3 槽 | 100.00% | 0.00% | **1.00 个百分点** | 2.333 / 2.200 / 2.000 ms |

*表 4-3 持续保护策略在 1–3 槽下的可用风险预算与单槽计算均值预算对比（开发验证集样本估计）*

### 4.6 本章小结

本章在严格区分理论近似、条件可行域与 CPU 原型实测三个层次的基础上，验证了有限码长双侧对齐的必要性（避免 7%–12% 失配违约），并定量给出了逼近自设 10 ms / 99% 研究目标所需的持续保护策略与单槽推理计算预算。

---

## 第五章 总结与展望

### 5.1 工作总结

本文围绕面向 RSMA-V2X 网络的任务导向语义通信策略完成了从系统建模、快速求解到短包可靠性分析的系统研究：

1. **统一建模与协同增益验证**：建立了分级语义编解码、驾驶相关性效用与不完美 CSI 下 RSMA 稳健传输的统一约束优化问题 `(P1)`，在 37 个留出场景补充验证中验证了分级语义（+4.32 pp vs. 全量压缩）与 RSMA（高负载 $M=5$ 及少天线 $M_t=2$ 下优势显著放大）的协同有效性。
2. **学习型快速求解与关键交付保护**：构建了 BC 预训练与无价值头配对 PPO 微调的条件自回归求解器，给出修正后的在线推理伪代码与复杂度分析，在保持相当效用下实现整体 6.82 倍、五车 65.8 倍加速，配合末槽确定性保护将关键交付率提升至 99.76%。同时严格披露了 PPO 相对纯 BC 独立增量跨零的统计事实。
3. **跨层有限码长可靠性边界**：通过双侧短包近似与串行计算—空口—ACK 时延模型，清晰区分理论近似、开发集条件可行域（持续保护两槽 99.14%、三槽 100%）与 CPU 原型实测（37 场景末槽保护 10 ms 交付 45.98%），为后续硬件部署提供了明确的计算压缩目标。

### 5.2 局限性与工作展望

- **实体信道编解码与硬件加速**：当前短包模型基于二阶正态近似，且软件原型运行于通用 CPU；未来可引入真实 LDPC/Polar 码字级 BLER 仿真并在 C++/TensorRT/FPGA 平台上验证端到端 10 ms / 99% 达标能力。
- **协议位图与闭环感知**：未来应将公共包分片级接收位图与 HARQ 反馈完整纳入包头预算，并将理想标注关联替换为端到端 3D 检测器与实测车载信道。
- **独立盲测与大样本可靠性**：后续需在完全未触碰的新数据集以及满足零失败 $10^{-5}$ 错误率 95% 置信认证门槛（约 30 万次独立试验）的规模下开展进一步验证。

---

## 参考文献

[1] Y. Mao, O. Dizdar, B. Clerckx, R. Schober, P. Popovski, and H. V. Poor, "Rate-splitting multiple access: Fundamentals, survey, and future research trends," *IEEE Communications Surveys & Tutorials*, vol. 24, no. 4, pp. 2073–2126, 4th Quart. 2022. DOI: `10.1109/COMST.2022.3191937`.

[2] B. Clerckx, Y. Mao, E. A. Jorswieck, J. Yuan, D. J. Love, E. Erkip, and D. Niyato, "A primer on rate-splitting multiple access: Tutorial, myths, and frequently asked questions," *IEEE Journal on Selected Areas in Communications*, vol. 41, no. 5, pp. 1265–1308, May 2023. DOI: `10.1109/JSAC.2023.3242718`.

[3] B. Clerckx, Y. Mao, Z. Yang, M. Chen, A. Alkhateeb, L. Liu, M. Qiu, J. Yuan, V. W. S. Wong, and J. Montojo, "Multiple access techniques for intelligent and multifunctional 6G: Tutorial, survey, and outlook," *Proceedings of the IEEE*, vol. 112, no. 7, pp. 832–879, Jul. 2024. DOI: `10.1109/JPROC.2024.3409428`.

[4] H. Joudeh and B. Clerckx, "Sum-rate maximization for linearly precoded downlink multiuser MISO systems with partial CSIT: A rate-splitting approach," *IEEE Transactions on Communications*, vol. 64, no. 11, pp. 4847–4861, Nov. 2016. DOI: `10.1109/TCOMM.2016.2603991`.

[5] B. Clerckx, Y. Mao, R. Schober, E. A. Jorswieck, D. J. Love, J. Yuan, L. Hanzo, G. Y. Li, E. G. Larsson, and G. Caire, "Is NOMA efficient in multi-antenna networks? A critical look at next generation multiple access techniques," *IEEE Open Journal of the Communications Society*, vol. 2, pp. 1310–1343, 2021. DOI: `10.1109/OJCOMS.2021.3084799`.

[6] Y. Xu, Y. Mao, O. Dizdar, and B. Clerckx, "Rate-splitting multiple access with finite blocklength for short-packet and low-latency downlink communications," *IEEE Transactions on Vehicular Technology*, vol. 71, no. 11, pp. 12333–12337, Nov. 2022. (Also available as arXiv:2105.06198).

[7] Y. Polyanskiy, H. V. Poor, and S. Verdú, "Channel coding rate in the finite blocklength regime," *IEEE Transactions on Information Theory*, vol. 56, no. 5, pp. 2307–2359, May 2010. DOI: `10.1109/TIT.2010.2043769`.

[8] H. Xie, Z. Qin, G. Y. Li, and B.-H. Juang, "Deep learning enabled semantic communication systems," *IEEE Transactions on Signal Processing*, vol. 69, pp. 2663–2675, 2021. DOI: `10.1109/TSP.2021.3071210`.

[9] Y. Hu, S. Fang, Z. Lei, Y. Zhong, and S. Chen, "Where2comm: Communication-efficient collaborative perception via spatial confidence maps," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022. DOI: `10.48550/arXiv.2209.12836`.

[10] Y. Li, D. Ma, Z. An, Z. Wang, Y. Zhong, S. Chen, and C. Feng, "V2X-Sim: Multi-agent collaborative perception dataset and benchmark for autonomous driving," *IEEE Robotics and Automation Letters*, vol. 7, no. 4, pp. 10914–10921, Oct. 2022. DOI: `10.48550/arXiv.2202.08449`.

[11] L. Huang, S. Bi, and Y.-J. A. Zhang, "Deep reinforcement learning for online computation offloading in wireless powered mobile-edge computing networks," *IEEE Transactions on Mobile Computing*, vol. 19, no. 11, pp. 2581–2593, Nov. 2020. DOI: `10.1109/TMC.2019.2928811`.

[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," *arXiv preprint arXiv:1707.06347*, 2017. DOI: `10.48550/arXiv.1707.06347`.

[13] A. Z. Ren, J. Lidard, L. L. Ankile, A. Simeonov, P. Agrawal, A. Majumdar, B. Burchfiel, H. Dai, and M. Simchowitz, "Diffusion policy policy optimization," *arXiv preprint arXiv:2409.00588*, 2024. DOI: `10.48550/arXiv.2409.00588`.

[14] ITU-R, "Minimum requirements related to technical performance for IMT-2020 radio interface(s)," Report ITU-R M.2410-0, Nov. 2017.

[15] 3GPP, "Service requirements for enhanced V2X scenarios (Release 18)," 3GPP TS 22.186 V18.0.1, May 2024.

[16] L. Dai, B. Wang, Y. Yuan, S. Han, C.-L. I, and Z. Wang, "Non-orthogonal multiple access for 5G: Solutions, challenges, opportunities, and future research trends," *IEEE Communications Magazine*, vol. 53, no. 9, pp. 74–81, Sep. 2015.

[17] L. Dai, B. Wang, Z. Ding, Z. Wang, S. Chen, and L. Hanzo, "A survey of non-orthogonal multiple access for 5G," *IEEE Communications Surveys & Tutorials*, vol. 20, no. 3, pp. 2294–2323, 3rd Quart. 2018.

[18] L. Song, Y. Li, Z. Ding, and H. V. Poor, "Resource management in non-orthogonal multiple access networks for 5G and beyond," *IEEE Network*, vol. 31, no. 4, pp. 8–14, Jul./Aug. 2017.

[19] D. Tse and P. Viswanath, *Fundamentals of Wireless Communication*. Cambridge, U.K.: Cambridge University Press, 2005.

[20] Z. Ding, Z. Yang, P. Fan, and H. V. Poor, "On the performance of non-orthogonal multiple access in 5G systems with randomly deployed users," *IEEE Signal Processing Letters*, vol. 21, no. 12, pp. 1501–1505, Dec. 2014.

[21] Z. Ding, Y. Liu, J. Choi, Q. Sun, M. Elkashlan, C.-L. I, and H. V. Poor, "Application of non-orthogonal multiple access in LTE and 5G networks," *IEEE Communications Magazine*, vol. 55, no. 2, pp. 185–191, Feb. 2017.

[22] N. Lu, N. Cheng, N. Zhang, X. Shen, and J. W. Mark, "Connected vehicles: Solutions and challenges," *IEEE Internet of Things Journal*, vol. 1, no. 4, pp. 289–299, Aug. 2014.

[23] G. Araniti, C. Campolo, M. Condoluci, A. Iera, and A. Molinaro, "LTE for vehicular networking: A survey," *IEEE Communications Magazine*, vol. 51, no. 5, pp. 148–157, May 2013.

[24] S.-H. Sun, J.-L. Hu, Y. Peng, X.-M. Pan, L. Zhao, and J.-Y. Fang, "Support for vehicle-to-everything services based on LTE," *IEEE Wireless Communications*, vol. 23, no. 3, pp. 4–8, Jun. 2016.

[25] Z. Ma, M. Xiao, Y. Xiao, Z. Pang, H. V. Poor, and B. Vucetic, "High-reliability and low-latency wireless communication for internet of things: Challenges, fundamentals, and enabling technologies," *IEEE Internet of Things Journal*, vol. 6, no. 5, pp. 7946–7970, Oct. 2019.

[26] M. Fallgren et al., "Multicast and broadcast enablers for high-performing cellular V2X systems," *IEEE Transactions on Broadcasting*, vol. 65, no. 2, pp. 454–463, Jun. 2019.

[27] S. Chen, J. Hu, Y. Shi, and L. Zhao, "LTE-V: A TD-LTE-based V2X solution for future vehicular network," *IEEE Internet of Things Journal*, vol. 3, no. 6, pp. 997–1005, Dec. 2016.

[28] B. Wang, R. Zhang, C. Chen, X. Cheng, L. Yang, and Y. Jin, "Interference hypergraph-based 3D matching resource allocation protocol for NOMA-V2X networks," in *Proc. IEEE Int. Conf. Commun. (ICC)*, 2019, pp. 1–6.

[29] E. Telatar, "Capacity of multi-antenna Gaussian channels," *European Transactions on Telecommunications*, vol. 10, no. 6, pp. 585–595, Nov./Dec. 1999.

[30] Y. Liu, Z. Qin, Y. Cai, Y. Gao, G. Y. Li, and A. Nallanathan, "UAV communications based on non-orthogonal multiple access," *IEEE Wireless Communications*, vol. 26, no. 1, pp. 52–57, Feb. 2019.

[31] B. Di, L. Song, Y. Li, and G. Y. Li, "Non-orthogonal multiple access for high-reliable and low-latency V2X communications in 5G systems," *IEEE Journal on Selected Areas in Communications*, vol. 35, no. 10, pp. 2383–2397, Oct. 2017.

[32] B. Makki, K. Chitti, A. Behravan, and M.-S. Alouini, "A survey of NOMA: Current status and open research challenges," *IEEE Open Journal of the Communications Society*, vol. 1, pp. 179–189, 2020.

[33] S. M. R. Islam, M. Zeng, O. A. Dobre, and K.-S. Kwak, "Resource allocation for downlink NOMA systems: Key techniques and open issues," *IEEE Wireless Communications*, vol. 25, no. 2, pp. 40–47, Apr. 2018.

[34] Z. Chen, Z. Ding, X. Dai, and R. Zhang, "An optimization perspective of the superiority of NOMA compared to conventional OMA," *IEEE Transactions on Signal Processing*, vol. 65, no. 19, pp. 5191–5202, Oct. 2017.

[35] X. Pei, X. Wang, Y. Chen, T. Pei, and M. Wen, "AmBC-NOMA-aided short-packet communication for high mobility V2X transmissions," *arXiv preprint arXiv:2405.16502*, May 2024.

---

## 附录 A　关键源码模块、内部名称与冻结版本索引

为保持正文学术表达简洁，所有内部实验名称、脚本路径与 Git 冻结标识集中索引于本附录。项目实验冻结标签为 `thesis-freeze-v1`、`thesis-freeze-v2`（提交 `5261b4b`），工程整理提交为 `ae703fe` / `405ca02`，仓库 `New-Semantic-RSMA-DRL`。

| 论文章节 | 内部名称 / 批次 | 核心源码与审计文件 |
| :--- | :--- | :--- |
| 第二章 2.3 | `NoFB-Rel`、`Full-2D-zlib`、`common_bitmap_audit` | `downlink/01_model/joint_screen.py`、`step2a.py`、`audit_motion.py`、`downlink/audit/common_bitmap_audit/report.md` |
| 第二章 2.4–2.6 | `microMix`、`dv.single()`、`legacy8=False` | `downlink/01_model/stage2_joint_eval.py`、`step2a_kernels.py` |
| 第二章 2.8 | `unified_final37` Part A/B、`main_access`、`overload_micro_dev37` | `downlink/audit/unified_final37/report.txt`、`downlink/audit/main_access/`、`downlink/audit/overload_micro_dev37/summary.json` |
| 第三章 3.2–3.4 | `hppo_gae`、`bc_hppo`、`watch12`、`pair_v2_K5r`、`lexico_s5` | `downlink/02_learning/hppo_gae.py`、`bc_hppo.py`、`watch12.py`、`alpha_local.py`、`downlink/04_reliability/qos_lexico_dev.py` |
| 第三章 3.6 | `joint_dev6`、`joint37` | `downlink/audit/joint_dev6/report.md`、`downlink/audit/joint37/report.md` |
| 第四章 4.2–4.5 | `fbl_reval_dev`、`deadline3`、`urllc_joint_dev6`、`urllc_joint_confirm37`、`urllc_region_dev` | `downlink/04_reliability/fbl_reval_dev.py`、`urllc_joint_dev6.py`、`urllc_joint_confirm37.py`、`urllc_region_dev.py` |
| 全文图表 | 中文插图与总记录 | `paper/figures/cn/fig01_semantic.png`–`fig11_streams.png`、`THESIS_MODEL_RESULTS_CN.md` |

目录与权重一致性校验命令：`python -B -m downlink.verify_layout --replay-dev`（注：公共流 48 bit 头不含显式车辆位图；附加审计 `common_bitmap_audit` 中追加 5/8 bit 每片位图会平均增加 31.2/49.8 bit，导致 52/74 槽新增失败）。
