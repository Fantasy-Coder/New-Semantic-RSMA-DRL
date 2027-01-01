# 面向 RSMA-V2X 网络的语义通信策略研究

当前冻结审阅版为 **`thesis-freeze-v2`**（分支 `probe/urllc-fbl-confirm37`，基线提交 `5261b4b`）。已完成 37 个算法留出场景的统一验证、六种子联合消融、独立多址确认（`main_access`）、37 场景有限码长（FBL）确认以及 10 ms 关键语义交付的条件可行域分析。

单台路侧单元（RSU）向 2–5 辆车下发目标旋转框或凸包。`NoFB-Rel` 不要求车端额外反馈回波点数；采用 RSMA 同槽公私流叠加、`BC+PPO` 候选生成型快速求解器及末槽字典序 QoS 保护（`lexico_s5`）。

## 核心文档与图表入口
- [数学建模与正式实验总记录](THESIS_MODEL_RESULTS_CN.md)（最权威主文档）
- [论文图表与图例完整说明手册](paper/figures/FIGURES_GUIDE_CN.md)（PNG 说明，另见[矢量图与图表册](paper/figures/README.md)）
- [中文论文全文初稿](THESIS_FULL_CN.md)（写作中，实验口径以冻结总记录为准）
- [源码目录索引](downlink/README.md)

## 关键实验结果目录
- 37 场景主表与 QoS 保护：[downlink/audit/unified_final37/report.txt](downlink/audit/unified_final37/report.txt)
- 独立多址确认（`main_access`）：[downlink/audit/main_access/report.md](downlink/audit/main_access/report.md)
- 37 场景 URLLC 联合确认：[downlink/audit/urllc_joint_confirm37/report.md](downlink/audit/urllc_joint_confirm37/report.md)
- 10 ms 跨层条件可行域：[downlink/audit/urllc_region_dev/report.md](downlink/audit/urllc_region_dev/report.md)

## 本地环境与外部数据
- V2X-Sim 2.0 原始数据与第三方参考源码（`coperception`、`Where2comm`）位于 `external/`，不纳入 Git。
- Python CPU 环境位于 `envs/rsma_sem/`，不纳入 Git。
