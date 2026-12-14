# 资源受限的多植保无人机协同调度

## 实验入口

从项目根目录运行。当前 Windows 机制验证在 VS Code 中按“预览计划 → 运行或续跑 → 复核与汇总”操作。续跑时进程数须与原计划一致。已有批次请勿覆盖。

| 用途 | 入口与说明 |
|---|---|
| 网络机制验证 | [试验设计](UATR_STUDY.md) · [运行](uatr_study.py) · [复核](uatr_report.py) |
| 五种外部算法与配对实验 | [参数与命令](docs/BASELINES.md) · [Ubuntu](docs/UBUNTU.md) · [批处理](benchmark.py) · [算法源码](baselines/) |
| 单次求解与轨迹审计 | [单次运行](run.py) · [独立检查](audit.py) |
| 数学规划与微型算例 | [模型说明](docs/MIP.md) · [Gurobi](mip.py) · [穷举](exact.py) |
| 测试和早期试验 | [自动化测试](tests/) · [历史试验归档](archive/README.md) |

当前 `enhanced` 按整田完成面积选取前 50% 的保留个体，人数向上取整，每条轨迹批量训练一次。Actor 沿用带符号的 TD 加权 BCE。EDA 分布仍用全部保留个体更新。L27 默认使用该版本，原逐点版本可用 `--variant full`。结果统一保存在 `python/runs/`，不与源码混放。

## 问题与决策

一块农田可分为多个作业点。调度器选择要完成的整田、各点接受哪些无人机、每架飞机访问各点的顺序。多机可在不同时间到达同一点并共同完成喷洒。在共同作业期限内最大化完整完成的农田面积。地图提供点级任务，田块内部的覆盖航线已抽象为工作量。

令农田集合为 F，G_f 为农田 f 的子点集，A_i 是点 i 的面积。用二元变量 y_f 表示完成整田，z_i 表示完成作业点。目标与整田约束为

$$
\max \sum_{f\in F} y_f\sum_{i\in G_f} A_i,
\qquad z_i=y_f\quad(i\in G_f).
$$

解编码为无重复的任务子序列和每个点的机组。每机路径由该子序列中分给它的点按序构成，可为空。点 i 的机组大小最多是地图给出的协作上限，且所有机型满足药剂兼容性。满续航 B=1200 秒，满药量可持续喷洒 V=1800 秒，飞行速度 10，单机喷洒率 r=3 m²/s。地图中心坐标按原入口取整。15 架飞机分为 7、8 两类。

作业期限 T 按原始任务数 N 确定。30 点为 10000 秒，60 点为 20000 秒，其他规模沿用 10000 秒。求解预算仍为 2N 秒。实例种子 1 对应的[关联地块快照](../../code/ar_uav-uatr_ma_v1.0/map_ini_linked/README.md)可供核对。旧版 60 点结果采用 T=10000，不能与新版混用。新实验请用 `--output` 指定新目录。

[物理参数](schedule.py#L12)以续航 1200 秒为输入。药箱 10.8 L，单位施药量 20 L/ha，有效喷洒耗液速率为 20 × 3 / 10000 = 0.006 L/s，满箱可喷洒 1800 秒。两种机型共用这组基准参数。详见[数学模型](docs/MIP.md#药液容量与有效喷洒时间)。

## 服务时间与资源递推

机器从前一点结束后飞往 i，飞行消耗时间与续航，药量随喷洒消耗。记到达时刻 a、剩余续航 b、剩余药量时长 v、到最近补给点的单程飞行时间 d。要求 b≥d。首段最多喷洒 u=min(v,b−d) 秒，保留前往补给点所需续航。资源受限后，去最近站点同时补满电和药，飞回田间。一次往返耗时 2d，下一段最多喷洒 c=min(V,B−2d) 秒。当前地图均满足 B>2d。

在到达后 h 秒内，该机能提供的有效喷洒时间为

$$
 W(h)=\min(h,u)+m c+\max(0,s-2d),\quad
 h'=\max(0,h-u),\quad m=\lfloor h'/(2d+c)\rfloor,\quad s=h'-m(2d+c).
$$

对可达的候选机组 K_i，最早完成时间为

$$
 E_i=\inf\{t:\ r\sum_{k\in K_i}W_{ik}(\max(0,t-a_{ik}))\ge A_i\}.
$$

先检验 T 时能否完成，再二分求最早完成时刻。只有实际贡献工作量的飞机进入路径。仅当一次补给往返后还能继续作业时才执行该往返；等待时可落地且无资源消耗。参加的飞机在 E_i 释放。转场前不另作主动补给；末任务完成后不强制返回始发基地。补给装卸时长取零，站点无容量上限，始发基地 (500, 300) 仅用于出动。四个补给站为 (500, 500)、(1500, 500)、(500, 1500)、(1500, 1500)。按地图取整后的坐标计算各点到四站的最小欧氏距离，除以飞行速度得到 d。这些约定限定了模型和精确枚举的适用范围。当前两项资源的设定中电池比药量更早成为瓶颈；不能从默认设置推断载药量有独立的显著效应。

## 代码流程

1. `run.py` 以实例种子生成关联组。固定站点坐标和各点到最近站的距离随地图数据及资源参数一起计入实例 SHA-256。优化种子独立控制搜索与网络。每次从头求解。
2. `solver.py` 生成随机顺序和按距始发基地排序的初始个体，分别采用随机分机和预计到达时间分机。一个子点失败时，剔除整田并重新解码，直至保留点全部可行。
3. 初始群体用于第一次更新。之后按替换比例通过当代二元锦标赛补入新个体，保留其余精英，默认替换半数。精英序列累积更新 Q[位置,点,实际机数]。新位置采样点与建议机数，补全相关点，另加入重新初始化的个体。
4. `learn.py` 用两个可训练的无因果掩码 Transformer 编码机队与当前农田子点。按类型筛选后，Actor 在建议人数内选分数最高的飞机，另设 10% 随机探索。Critic 预测状态价值。训练按已接纳路径构造决策前状态，用实际参与机组作多标签，以时序差分误差加权 BCE，并拟合价值目标。奖励为点面积/1000，折扣 0.8，末状态后继价值取零。该更新使用精英轨迹的标签，不等同于标准在线策略梯度。
5. 局部搜索依次尝试同机路径两点交换、整田替换、按采样位置插入及尾插。交换保留已分配机组，以完成时刻之和作同面积改进判据。替换在占用工时产出较低的田块中选候选；插入失败时保留原解。输出最好可行解的点序与各机逐点轨迹。
6. `model.py` 为所有算法提供同一解码与回放函数。`run.py` 从保存的机组重算完成时刻，再用逐段飞行、喷洒和补给事件独立核查剩余资源与各点工作量。`exact.py:tiny_optimum` 对微型实例穷举顺序和兼容机组，给定上述服务规则求精确最优值。其组合数保护上限为 250000，适合校验，不适合 30/60 点地图。

## L27 参数校准

在 VS Code 打开项目根目录 `UAV_UATR`，选择安装了 PyTorch 的 Python 环境。可在“运行和调试”中先选“UATR · Top50 参数校准试跑（4次）”，再选“UATR · Top50 L27 正式校准（1080次）”。限时实验建议用 Ctrl+F5 无调试运行，或直接在终端运行以下命令。

**第一步，检查计划并试跑。** 第一条命令只检查计划。第二条命令在一张地图上运行两个组合、两个优化种子，每次一代，结果单独保存在 `python/runs/calibration-top50-demo`。

```powershell
python -m python.paper.calibrate --dry-run
python -m python.paper.calibrate --configs C10 C11 --maps code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --seeds 1 2 --iterations 1 --output python/runs/calibration-top50-demo
```

**第二步，运行正式校准。**

```powershell
python -m python.paper.calibrate
```

[正交表](calibration_L27.csv) 包含 27 组参数，C01 为原默认值。默认使用 30 点和 60 点地图各前 4 张，实例种子为 1，优化种子为 1 至 5。每个地图与优化种子组合内按固定随机顺序运行全部配置，每次重新建立求解器和网络。每次预算为作业点数的 2 倍秒，即 60 或 120 秒。串行共 1080 次，预算合计 27 小时，另有回放、写盘及限时收尾开销。正式比较使用 map_ini 全部地图，包含这 8 张校准图。报告全算例结果时应注明校准图重叠。

**查看结果和续跑。** 正式输出位于 `python/runs/calibration-top50`。每次求解通过回放校验后更新一次 `runs.csv`。中断后用原命令续跑，已保存的任务自动跳过。运行期间请用副本查看 CSV，避免 Excel 或 WPS 锁定原文件。更换设计表、地图、种子、预算或求解器版本时，请用 `--output` 指定新目录。可用 `--design` 读取同列名的新表，用 `--instance-seed` 指定关联组种子，用 `--seconds` 或 `--iterations` 覆盖默认预算。

| 文件 | 用途 |
|---|---|
| `runs.csv` | 每行一次求解。含组合编号、六个参数、地图、实例哈希、两类种子、预算、完整完成的农田面积 `area`、完整代数和耗时。待运行任务的面积为空。全部完成后补齐 `best_area` 和 `rpd_pct`。 |
| `summary.csv` | 每个组合一行，按平均 RPD（`arpd_pct`）升序排列。可用 `zero_generation_runs` 检查未跑完一整代的次数。 |
| `effects.csv` | 每个因素的每个水平一行，列出组合数及平均 RPD，供主效应图使用。完整 L27 中每个水平对应 9 组。 |

同一实例的参考值 B 取本批全部组合及重复中获得的最大面积。单次 RPD（%）为 `100 × (B − area) / B`，越小越好。若某实例所有运行均为零，程序将该实例的 RPD 统一记零，请先检查预算及可行性。不同批次各自计算参考值。主效应推荐的新组合如未在表内运行，应单独验证。

### 单独指定算法参数

| 参数 | 单次运行选项 | 默认值 | L27 水平 |
|---|---|---:|---|
| 种群规模 | `--population` | 20 | 4、12、20 |
| EDA 分布更新系数 | `--eda-alpha` | 0.1 | 0.05、0.1、0.3 |
| 种群替换比例 | `--replacement-rate` | 0.5 | 0.25、0.5、0.75 |
| 随机分机探索概率 | `--exploration-prob` | 0.1 | 0.05、0.1、0.2 |
| 折扣因子 | `--discount-gamma` | 0.8 | 0.6、0.8、0.95 |
| Adam 学习率 | `--adam-lr` | 0.001 | 0.0003、0.001、0.003 |

替换个数为种群规模乘以替换比例后四舍五入的整数。下例使用 C11 单次求解，输出带参数和路径的 JSON。

```powershell
python -m python.paper.run code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --population 4 --eda-alpha 0.05 --replacement-rate 0.5 --exploration-prob 0.2 --discount-gamma 0.6 --adam-lr 0.003 --seed 1 --iterations 1
```

## 复现及比较

在工作区根目录和已安装 PyTorch 的环境中执行：

```powershell
python -m unittest -v python.paper.tests.test_paper
python -m python.paper.run code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --seed 1 --instance-seed 1 --population 4 --iterations 2
```

正式比较时用 `--seconds` 替换 `--iterations`。计时从构造求解器前开始，包含神经网络初始化与在线训练；地图读取与最终审计在计时区间外。仅限时内完成的候选解可更新记录。正在执行的操作可以收尾，所以同时保存实际用时。所有组共用目标、资源和补给规则、机型兼容性及整田检查。

| 组别 | 改变的机制 | 可回答的问题 |
|---|---|---|
| full | EDA + UATR + 局部搜索 | 完整方法取得什么可行面积 |
| enhanced | EDA + UATR + 局部搜索，增加可达筛选、机数下界、失败修复及局部回退 | 检查这组改动对面积和耗时的合并影响 |
| rule | 用预计到达时间排序替代 UATR，免训练；保留 EDA 建议人数和局部搜索 | 同一算时下学习分机能否补偿训练成本 |
| uniform | 关闭点与机数的 Q 更新，保留可采样长度调整、UATR 和局部搜索 | 学到的分布相对于均匀采样是否有收益 |

对所有方法固定相同实例哈希与算时，对每张地图做多个独立优化种子。先按地图汇总种子结果，再比较配对的地图差值。固定迭代预算可用于核验流程。各方法每代工作量不同，不能据此推断相同算时下的优势。

### EDA-UATR 的分机与修复实验

[增强版](enhanced.py)沿用原始 EDA 更新、UATR 在线训练和局部搜索。初始化、采样和局部插入都先过滤不兼容或到达后无法飞往补给站的飞机。对点 i，机数下界取 ⌈Aᵢ/(rT)⌉，即忽略飞行及补给耗时仍必需的机数。同一田内不同点可由不同机组完成，不能将整田总工作量直接套到每个点上。

先按原模式随机、按到达时间或按网络评分选机。失败后才按最早到达顺序以同人数重试，再失败时尝试可用上限。整田失败时保留该田首次出现前的路径和资源，移除该田并重新调度受影响的后缀。这会改变随机数消耗和搜索轨迹。单独运行用 `--variant enhanced`。单次运行命令省略版本时仍使用 full。L27 默认使用 enhanced。

### 五种外部算法的整体比较

**先运行外部算法，稍后再配对 EDA-UATR**。使用[正式批处理与参数表](docs/BASELINES.md)和 [benchmark.py](benchmark.py)。默认只运行五种外部算法，自动读取 map_ini 下全部 40 张图、每图 5 个优化种子，共 1000 次，预算 25 小时。单次只用 2N 秒停止。机型定义见[第 5 列与机队配置](docs/BASELINES.md#机型和作业点的匹配)。支持断点续跑。下方 compare.py 用于六种方法在同一批中运行，输出目录必须为空。

[原文流程与适配细节](../../对比算法文献/复现前评估.md)列出了每种方法保留的操作及简化。五种实现都在 [baselines](baselines) 下，使用与 full 相同的资源模型。它们按整田排列搜索，在田内连续提交子点，默认随机选机。full 保留原有逐点选机与任务顺序。LEMO-Dist 用距离计算亲和度，省略了监督学习。PGA-VNS 串行运行各子种群。

| 外部适配策略 | 初始建议机数 | 分机与失败修复 |
|---|---|---|
| `--baseline-policy random`（默认） | 每田从 1 到各点兼容协作上限的最大值均匀抽取 | 按本点上限与可达数截断，逐架无放回随机抽取兼容可达飞机。失败且有备选时换一架，仍失败则整田回退。 |
| `--baseline-policy arrival`（原适配） | 以整田工作量估算下界 | 按到达时间选机，失败时尝试扩大至上限。AEDGA 拆尾段时也可扩大机组。 |

随机抽机次序由优化种子、子点编号和已接纳点数确定，重算相同前缀时不会重新洗牌。保留各论文的搜索算子，包括 SEAA 的负载平衡和 AEDGA 的工作量排序。建议对同一批实例同时报告两种策略，单独比较 full 与 enhanced 时固定基线策略，避免将外部适配的影响计为自身改进。

单独运行时，`--variant` 可选 `lemo-dist`、`pga-vns`、`seaa`、`aaco-nc` 和 `aedga`。外部算法按[论文参数](baselines/settings.py)自动取值。run.py 显式指定 `--population` 或 compare.py 指定 `--baseline-population` 会覆盖论文种群规模。LEMO-Dist 将种群分到各簇，每簇至少两个个体。PGA-VNS 在种群规模至少 4 时使用多个子种群。下面的命令在项目根目录执行。

```powershell
python -m unittest python.paper.tests.test_baselines python.paper.tests.test_paper
python -m python.paper.run code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --variant seaa --iterations 2
python -m python.paper.compare --eda-variant enhanced --baseline-policy random --maps code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt code/ar_uav-uatr_ma_v1.0/map_ini/map_60_1.txt --iterations 2 --output python/runs/compare-demo
python -m python.paper.audit python/runs/compare-demo/paths.jsonl
```

[配对入口](compare.py)对每个地图和优化种子按固定随机顺序串行运行选定的 EDA-UATR 版本（`--eda-variant full` 为默认，`--eda-variant enhanced` 启用增强版）和全部五种外部算法。默认实例种子 1、优化种子 1、EDA-UATR 使用 L27 的 C01、五种基线默认各用论文种群规模。可用 `--config`、`--design` 和 `--baseline-population` 调整。使用新的输出目录，运行中逐次保存 `runs.csv` 和可回放的 `paths.jsonl`。整批完成后生成 `by_map.csv` 和 `summary.csv`。差值为选定的 EDA-UATR 减去对应基线，正值代表 EDA-UATR 面积更大。胜平负按地图均值统计。新版汇总列使用 `eda_` 前缀，`eda_variant` 与 `baseline_policy` 记录两个版本选项。若有零代运行，汇总表的 `eda_zero_gens` 和 `baseline_zero_gens` 会标明次数，需查看实际耗时和初始解记录。

以下示例仅检查合并运行计划。共 40 张图、5 个独立重复、6 种方法，1200 次求解的总预算为 30 小时。已经用 benchmark.py 跑完外部算法后，请用其 `--eda` 和 `--reference` 补跑配对，无需重新运行全部方法。

```powershell
$maps = (Get-ChildItem -LiteralPath 'code/ar_uav-uatr_ma_v1.0/map_ini' -File -Filter '*.txt').FullName
python -m python.paper.compare --maps $maps --seeds 1 2 3 4 5 --config C01 --output python/runs/compare-all --dry-run
```


Gurobi 可直接求解的连续时间混合整数模型、变量和约束见 [数学规划模型](docs/MIP.md)，程序入口为 mip.py。
