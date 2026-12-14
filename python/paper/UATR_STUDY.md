# EDA-UATR 批量训练与两个单因素试验

## 哪些设置已进入 enhanced

默认每条非空个体轨迹作为一个小批次。先按实际机组重放出决策前状态，再批量计算 Actor 分数和 Critic 价值。按轨迹内的决策取平均损失，每条轨迹更新一次 Adam，下一条使用更新后的网络。每条轨迹的最后一步将后继价值设为零。同一轨迹内的价值目标都在本次更新前计算。变长关联点用填充掩码处理，原有机型标签筛选和推理可达性筛选保持原样。

当前 enhanced 默认使用 Top50 和带符号的 TD 权重。EDA 仍使用全部保留个体。下表各试验显式指定训练比例，不受默认值变更影响。历史批次仅供复核，源码摘要变更后请另选输出目录。

**时间预算** 仍按经过时间计，包含求解器和网络初始化、在线训练、候选构造与局部搜索。当前轮保留个体是刚从此实例上得到的，训练结果会立即影响下一轮的候选。把它从 2N 秒中扣除会给该方法额外的实际计算时间。若以后需要把训练放到求解前，可另设计使用独立训练实例、保存权重和冻结网络的离线版本，另行报告训练成本。当前没有进行跨实例训练。检查时限的粒度已细化到每条轨迹，在开始重放和前向计算前各检查一次。在进行中的一次优化、解码或局部搜索仍可能稍晚结束。已超时的新解不会计入最优面积。

## 试验设计

种群和其余参数统一使用 C01。每个算例使用单独的新网络，实例种子 1。网络训练以完整田块完成面积排序，比例向上取整，得分相同则沿用种群顺序。保留种群中的重复解不去重。空轨迹不产生梯度。选择子集只作用于网络训练，EDA 的分布更新、替换和局部搜索仍使用整个种群。

| arm | Actor 的 BCE 权重 | 每代输入网络的个体上限 | 解释 |
|---|---|---:|---|
| batch | δ | 20 | 全体训练参照 |
| positive | max(δ, 0) | 20 | 负 TD 误差不贡献 Actor 项 |
| imitation | 1 | 20 | Actor 直接使用多标签交叉熵 |
| top50 | δ | 10 | 当前 enhanced，只用面积前 50% 的个体 |
| top25 | δ | 5 | 只用面积前 25% 的个体 |

五个版本的 Critic 均拟合 δ²，δ 为即时面积奖励加折扣后继价值再减去当前价值，Actor 项对权重停止梯度。imitation 保留 Critic 和共享编码器，不能理解为整个网络改成纯监督训练。不同权重会改变 Actor 梯度量级。Top 组同时减少每代更新次数，该试验检验的是给定总预算下的综合效果。若要归因于样本质量，需额外用同数量的随机子集作对照。

## Ubuntu 上运行

压缩包请解压到独立目录，避免覆盖已经启动的对比算法。建议使用已有的 CPU 版 PyTorch 环境。若服务器尚无环境，可在解压后的目录中运行以下安装命令。

```bash
tar -xzf UATR-batch-study.tar.gz
cd UATR-batch-study
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest python.paper.tests.test_uatr_study
python -m python.paper.uatr_study --workers 16 --dry-run
```

实验默认只用 map_ini 下两个规模的前四张校准图。8 张图 × 5 次 × 5 个版本共 200 次，30 点限时 60 秒，60 点限时 120 秒，总计 5 小时的串行预算。16 个独占物理核心的理论下限约 18 分 45 秒，实际还包括启动、收尾和复核时间。根据可用物理核、配额和内存设置进程数，每进程一个计算线程。请避免与正式对比或参数校准抢占同一台服务器的 CPU。

在项目根目录激活环境后执行。命令先完成求解，再自动复核和汇总。中断后用同一条命令续跑。改变代码、进程数、重复次数或预算时请指定新的 --output 目录，并同步修改汇总路径。

```bash
nohup bash -c 'python -u -m python.paper.uatr_study --workers 16 && python -m python.paper.uatr_report python/runs/uatr-study-2N' >> study.log 2>&1 < /dev/null &
tail -f study.log
```

若需复现本地短测设置，执行下列两条命令。短测只用正式预算的六分之一，不能把结果用于正式性能表。

```bash
python -m python.paper.uatr_study --workers 5 --short --repeats 3
python -m python.paper.uatr_report python/runs/uatr-study-short
```

## 如何核对

- plan.json 记录代码摘要、配置、进程数和试验顺序。trials 下的每个文件记录单次目标值、点序和实际机组，续跑时读取。runs.csv 按计划编号更新，包含训练秒数、实际经过秒数、Adam 更新次数和完整代数。
- uatr_report 对每个解回放并检查工作量和资源，再生成 by_map.csv 和 summary.csv。前者按算例、方法列出每次面积和均值，后者分别报告整体和两个规模。全预算模式下应有 200 行明细、40 行逐图结果和 15 行汇总，均不含表头。
- wins、ties、losses 按同一张图的多次平均面积与 batch 比较。pair_wins、pair_ties、pair_losses 按相同算例和种子比较。同一图的多次求解不等于多张独立地图。单位都是原始完成面积，越大越好。
- 这些试验用于确认机制。L27 默认校准 enhanced，原版请显式传入 `--variant full`。正式对比算法及既有结果保持原样。
