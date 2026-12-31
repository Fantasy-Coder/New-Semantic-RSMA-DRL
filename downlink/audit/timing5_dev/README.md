# 五轮计时核验记录

基于 fe6e35b，在独立空输出目录下依次运行 python -B -m downlink.timing5_dev 和 python -B -m downlink.timing5_report。原始数据在 round0..4.json.gz，按实际运行顺序保存，动作与波束在计时结束后哈希。计时器、末槽保护、信道与三种策略沿用 urllc_joint_dev6。原开发集记录仅用于核对，不使用其他数据集。单次进程内五轮，不能充当五次独立硬件环境采样。

Windows 平衡计划，接通电源。GetSystemCpuSetInformation 返回逻辑核 2 的 EfficiencyClass 为 1（最高类）。固定本进程亲和性，不独占该核。PDH 在沙箱内无有效值，额外用 Win32_PerfFormattedData_Counters_ProcessorInformation 的 0,2 实例每秒查询，按 Stopwatch 时间戳与 perf_counter 对齐，core.csv 只覆盖第 3、4 轮。ProcessorFrequency 读数恒为 2600 MHz，不用作实时睿频。后台负载未隔离，温度未测。

本次未复现三组同步持续减速。无持续 RSS 增长，未发生第 2 代 GC，第三、四轮同时伴有额外系统计数器采集，不能据此归因。纯公共流第 4 轮后续槽前 52 快照与后 53 快照中位耗时为 0.405 和 0.459 ms，第 5 轮恢复至 0.362 和 0.362 ms。按预设门槛保留其未通过结论。五轮 P50 排名和 10 ms 按时交付排名一致。先前漂移的唯一原因无法追溯，本轮结果不替代原留出集测量。
