# 五种对比算法的论文参数与分批运行

目标为截止前完成的整田面积。先单独运行外部算法，后续 EDA-UATR 只需补跑自己的部分。两批按地图、实例哈希、实例种子、优化种子、单次算时匹配。正式输出与早期统一种群 20 的试跑分开。

## 直接运行

Ubuntu 服务器请参照[迁移与运行说明](UBUNTU.md)。正式实验统一用 `python.paper.benchmark` 入口。独占 16 个物理核心时，可在对比算法的命令中加 `--workers 16`。保留相同的进程数续跑，改动进程数需要另选输出目录。EDA-UATR 的命令保持串行。

在 PowerShell 中打开项目。以下命令使用本机已安装 PyTorch 的环境。

```powershell
Set-Location 'D:\VScode\UAV_UATR'
$python = 'G:\Anaconda\envs\uatr\python.exe'
& $python -m python.paper.benchmark --dry-run
```

当前计划应显示 1000 次、40 张图、5 个优化种子、25 小时。程序同时显示各规模的算例数、单次预算和三类作业点数量。确认环境空闲后启动正式批次，运行过程中不需要联网。

```powershell
& $python -m python.paper.benchmark
```

- 正式批次扫描 [map_ini](../../../code/ar_uav-uatr_ma_v1.0/map_ini) 目录下全部 TXT 文件，当前 30 点图和 60 点图各 20 张，包括参与过参数校准的 8 张图。结果反映全算例表现，不能将其全部称为独立留出测试。
- 实例种子固定为 1，使相同地图的关联田块不随重复变化。每个算法在每张图上独立启动 5 次，优化种子为 1–5。每个地图与种子组合内按可复现的随机顺序安排五种外部方法。默认串行，启用并行后由空闲工作进程领取下一项任务。每种算法共 200 次。30 点每次 60 秒，60 点每次 120 秒，总预算 90000 秒，另有收尾、资源审计和写盘耗时。
- 单次求解只按时间停止。N 是从文件实际读出的作业点数。重复次数仅决定独立求解的批次数量，完成代数只作统计。PGA-VNS 的阶段轮数和 LEMO-Dist 的停滞阈值只控制内部切换或重启，不提前结束整次求解。正式入口不接受 `--iterations`。
- 统一采用上次确定的随机分机。逐架从兼容且可达的飞机中随机抽取，建议机数从 1 起随机生成，失败时最多同人数换一架。保留各算法的论文任务排序与搜索步骤。
- **续跑使用同一条命令。** 可按 Ctrl+C 停止。再次启动会复核已完成的单次文件并跳过，只重做尚未写完的求解。不要在运行时用 Excel 锁住 CSV。若文件被占用，关闭后用原命令继续。
- 预算、算法源码、分机策略或实例变更时，程序会拒绝混用旧结果。新实验使用不同的 `--output` 路径。结果目录位于 Git 忽略的 python/runs 下，请另行备份完整批次。测试期间保持设备唤醒，避免与校准或其他高负载进程同时运行。

首次正式运行会创建默认目录 `python/runs/paper-baselines`。需要另做短流程检查时可使用下列命令，避免占用正式目录。

```powershell
& $python -m python.paper.benchmark --maps code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --seeds 1 --seconds 8 --output python/runs/short-check
```

## 机型和作业点的匹配

原始 [C++ 入口](../../../code/ar_uav-uatr_ma_v1.0/main.cpp#L304) 读取每行前五列，依次为横坐标、纵坐标、面积、协作数量上限和允许机型代码。当前 40 个文件每行均为九列，最后四列没有参与这个入口的机型判定。前五列示例见 [map_30_1.txt](../../../code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt)。第一行的 34 是协作上限，第五列 2 允许两种机型，实际最多可由机队中的 15 架参与。第二行的 0 只允许 0 型，第七行的 1 只允许 1 型。

| TXT 第 5 列 | 允许机型 | 可选无人机编号（从 0 开始） | 30 点图 | 60 点图 | 合计 |
|---|---|---|---:|---:|---:|
| 0 | 仅 0 型 | 0–6 | 189 | 412 | 601 |
| 1 | 仅 1 型 | 7–14 | 200 | 411 | 611 |
| 2 | 0 型或 1 型，可混合 | 0–14 | 211 | 377 | 588 |
| 总计 | | | 600 | 1200 | 1800 |

[机队预设](../../../code/ar_uav-uatr_ma_v1.0/main.cpp#L14)为两类各 7、8 架，[编号映射](../../../code/ar_uav-uatr_ma_v1.0/main.cpp#L31)使 0–6 为 0 型、7–14 为 1 型。[随机初始化](../../../code/ar_uav-uatr_ma_v1.0/EDA_UATR.cpp#L62)按集合汇总允许机型，[学习分机](../../../code/ar_uav-uatr_ma_v1.0/EDA_UATR.cpp#L388)也检查集合成员资格。类型是每个作业点的兼容性约束。第 5 列为 2 时，允许单用一种或两种混用，不要求每类至少一架。

**原始 C++ 与现行实现的差异**

- 原程序 [main.cpp](../../../code/ar_uav-uatr_ma_v1.0/main.cpp#L285) 写死读取 map_30_1 至 map_30_30，当前只有前 20 张存在。[NODE_NUM](../../../code/ar_uav-uatr_ma_v1.0/include/problem_settings.h#L4) 也写为 30。正式比较使用 Python 批处理，按文件实际行数适配 30 和 60 点。
- [C++ 网络状态](../../../code/ar_uav-uatr_ma_v1.0/EDA_UATR.cpp#L342)将每个允许类型加一后相乘，导致 {1} 和 {0,1} 都编码为 2，关联点还沿用了当前点的代码。这个问题会影响特征区分，分机时仍另有集合检查。[Python 网络状态](../learn.py#L50)按每个子点独立编码为 1/3、2/3、1。[解码器](../model.py#L17)和[资源审计](../run.py#L52)都检查机型兼容性。
- [C++ 随机分机](../../../code/ar_uav-uatr_ma_v1.0/EDA_UATR.cpp#L263)的一个分支忽略传入的建议机数，重新抽取兼容机数，未在该函数内按单点上限截断。[C++ 资源检查](../../../code/ar_uav-uatr_ma_v1.0/solution.cpp#L125)未独立复查机型和协作上限。当前 Python 解码会拒绝超上限、机型不符和重复编号的机组。

## 参数出处与代码对应

页码按 PDF 顺序计。数值来自本地论文的 MinerU 解析结果，PGA-VNS 表 V 另对照了原页。[默认参数](../baselines/settings.py)与[正式入口](../benchmark.py)独立于 EDA-UATR 校准表。原论文未披露或原任务特有的内容列在适配栏。

| 方法与原始依据 | 采用的参数 | 项目适配与限制 |
|---|---|---|
| [LEMO-Dist](<../../../对比算法文献/Agricultural robots task allocation via learning-enhanced memetic optimization.pdf>)，第 6、9 页，表 2 | 每簇 100，交叉概率 0.8，二元锦标赛，7 邻域，连续未改进阈值 50 | 四站通常形成 4 簇，合计 400 个局部个体。每个初始完整解同时给每簇提供一个局部个体。高斯距离代替网络，跳过离线训练。按全局面积连续 50 轮未提高时保留最优解并刷新子种群。交叉片段比例取 0.25、0.5、0.75 作为迁移参数的初始候选。 |
| [PGA-VNS](<../../../对比算法文献/A Parallel Genetic Algorithm With Variable Neighborhood Search for the Vehicle Routing Problem in Forest Fire-Fighting.pdf>)，第 10–11 页，表 IV、V | 4 组各 100，交叉 0.8、变异 0.25，GA 50 轮、VNS 150 轮，6 邻域 | 子种群串行演化。固定 200 轮时按 50+150 执行。正式限时下每周期按剩余预算的 1/4 设置 GA 切换检查点，至多 50 轮，随后尝试 150 轮 VNS。提前做完则保留最优解开启下一周期。时间到可截断任一阶段。 |
| [SEAA](<../../../对比算法文献/Sector -scanning with energy-aware anchoring algorithm for task allocation of electric multi-robot systems.pdf>)，第 6–8、11–12 页，算法 2–3、式 (2)–(3) 和 §5.3.2 | 种群 30，负载扰动均值 1、标准差 0.167，单个 INNH 初始解，P7 自适应系数 α=已用时间/总时间 | 用喷洒时长代替载荷。30 个初始解含 1 个近邻、10 个随机、19 个扇区解。角度微扰上限取 1e−8 弧度。按面积优先，同面积按归一化完成时刻质量和分配差异综合选择。后者权重为 1−α。固定轮数调试时用轮数进度。 |
| [AACO-NC](<../../../对比算法文献/Adaptive Ant Colony Optimization With Node Clustering for the Multidepot Vehicle Routing Problem.pdf>)，第 4–8 页，§IV-B | 蚂蚁 192，每 10 代局部搜索，优先簇 4，簇大小 24，扇区 16。初始信息素 1，温度 0.1，温度更新系数 1，挥发率 0.001–0.1，增量系数 3，α=β=1 | 单基地共用一张信息素表，以相对面积损失做 Metropolis 抽样。按整田建簇，田数不足时使用实际候选数。小图可能只有一个簇。局部搜索用四次 2-opt 或插入尝试。关闭低熵早停，保留熵调节挥发率。 |
| [AEDGA](<../../../对比算法文献/An adaptive experience-based discrete genetic algorithm for multi-trip picking robot task scheduling in smart orchards.pdf>)，第 7–10 页，式 (23)–(24)、§4.1 和 §4.3 | 种群 10，选择范围 0.1–0.6、步长 0.1，平滑系数 1/10，σ=0.2。局部次数和路径重排次数分别为块数或块内田数乘 σ 后向上取整 | 每代 OX 交叉生成后代，在合并块中运行简化蚁群。正文未核实到明确的普通遗传变异概率，保留适配值 0.4 和二元锦标赛。块内蚁群采用 10 只蚂蚁、距离指数 2、信息素保留比例 0.5。共享分机代替整趟分派 MILP。 |

**统一停止条件。** 原论文预算不同。举例而言，LEMO 使用 10N 秒，SEAA 使用 0.5N 秒，AEDGA 使用 N 秒，PGA-VNS 表 V 使用迭代数。项目为后续横向比较沿用 2N 秒墙钟时间、每图 5 个种子。计时包含求解器初始化和搜索，地图读取与最终审计在计时外。论文中应分别说明检索到的原文参数和这些适配约定。[流程与既往试跑](../../../对比算法文献/复现前评估.md)

## 文件与配对

| 文件 | 内容 |
|---|---|
| plan.json | 求解代码摘要、分机策略、任务顺序、逐次参数、预算与实例哈希 |
| instances.csv | 每张地图的实际点数、三种兼容代码各自的点数、实例哈希与单次预算 |
| trials/0001.json 等 | 已完成的单次结果，含实际参数、点序、无人机轨迹、补给计数与资源状态。续跑以此为准 |
| runs.csv | 逐次明细，默认 1000 行。variant、instance、repeat 唯一确定一次求解。area 为整田完成面积，generations 为各方法自己的轮数，elapsed_seconds 为实际用时 |
| by_map.csv | 默认 200 行。每图每方法一行，area_1 至 area_5 和 seed_1 至 seed_5 按重复编号配对，另含重复数、均值、样本标准差、最优、最差、平均耗时及零代次数 |
| paths.jsonl | 整批完成后的全部轨迹。可用下面的命令独立复核 |
| paired.csv、summary.csv | 后续指定参考批次时写入 EDA 目录。给出每张图跨种子均值差、总体平均差与地图胜平负。正数表示 EDA-UATR 面积更大 |

`map_30_1.txt` 对应 `instance=map_30_1`、`task_size=30`、`instance_no=1`。组号在各规模内从 1 开始。两张结果表都逐次更新，尚未全部完成的组合标为 `complete=False`（仅在 by_map.csv 中），空位不计入统计。分析前核对 200 行均为 `runs=5` 且 `complete=True`。

```powershell
& $python -m python.paper.audit python/runs/paper-baselines/paths.jsonl
```

**将来补跑 EDA-UATR。** 外部批次完成后再执行。下例以增强版和 C01 为例，C01 只代表默认配置。若采用其他已确定的校准组合，请替换编号并为不同实验指定独立输出目录。使用原版时将 enhanced 改为 full。

```powershell
& $python -m python.paper.benchmark --eda enhanced --config C01 --reference python/runs/paper-baselines --output python/runs/eda-enhanced-C01 --dry-run
& $python -m python.paper.benchmark --eda enhanced --config C01 --reference python/runs/paper-baselines --output python/runs/eda-enhanced-C01
```

补跑部分共 200 次、预算 5 小时。读取全部参考轨迹核对实例与资源，不会再调用五种外部求解器。相同 EDA 批次可用同一条命令续跑。对出现零代记录、超时收尾较长或零面积的算例先核查原因，保留完整记录。
