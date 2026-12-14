# Ubuntu 上运行 UATR 对比实验

## 准备环境

在一个新的工作目录中解压，进入包含 `python/` 与 `code/` 的目录。建议使用 Python 3.11 和 CPU 版 PyTorch。服务器需要可用的 venv 和 pip。已有独立环境并安装了 torch 时可跳过创建与安装步骤，后续使用该环境的 Python。

```bash
tar -xzf UATR-Ubuntu-parallel.tar.gz
cd UATR-Ubuntu-parallel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python --version
python -m pip freeze > environment.txt
python -m unittest python.paper.tests.test_benchmark python.paper.tests.test_baselines python.paper.tests.test_paper
LC_ALL=C lscpu | grep -E '^(CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\))'
nproc
free -h
python -m python.paper.benchmark --workers 16 --dry-run
```

核对预览首行 `1000 trials | 40 maps | 5 seeds | 25.000 hours`。25 小时是全部试验的累计预算。规模 30 和 60 各 20 组，每次分别限时 60 秒、120 秒。预览只读取配置和算例，第二行显示并行度及理想时间下限。

## 选择并行度

每次求解占用一个工作进程，进程内 PyTorch 和常用数学库限制为单计算线程。主进程分配任务、校验轨迹和写入结果。每次求解从初始化求解器开始计时，排队和进程启动不占用 2N 秒。只需运行一条命令。省略 `--workers` 仍为串行，EDA-UATR 的校准和求解未启用并行。

| 服务器可用资源 | 建议参数 | 纯求解时间的理想下限 |
|---|---|---|
| 16 个独占物理核且内存充足 | `--workers 16` | 约 94 分钟 |
| 16 个物理核，需要留 2 核给其他工作 | `--workers 14` | 约 107 分钟 |
| 8 个物理核、16 个逻辑 CPU | 先用 `--workers 8` | 约 188 分钟 |

实际还要计入启动、任务分配、末批等待、验证和写盘。云服务器或容器还要核对实际 CPU 配额，系统可见的逻辑 CPU 数可能高于分配份额。每个进程会加载 PyTorch，请在正式启动前做一次短测。

```bash
.venv/bin/python -u -m python.paper.benchmark --workers 16 \
  --maps code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt code/ar_uav-uatr_ma_v1.0/map_ini/map_60_20.txt \
  --seconds 10 --output python/runs/probe-16
.venv/bin/python -m python.paper.audit python/runs/probe-16/paths.jsonl
```

这次短测有 50 条结果，单独保存在 probe-16。用另一个终端查看 `top`、`free -h` 和 `vmstat 1`。若持续换页、内存不足或 CPU 配额不足，减小并行度并换一个短测目录。短测只验证资源和运行情况。若要比较 8、14、16 个进程的资源争用，使用相同算例、种子与预算，分别选用不同的输出目录，观察同一算法在同一算例下的完成代数。避免在正式实验期间同时跑校准。后续比较时尽量保持硬件、单次计算线程数和并行负载一致。

## 正式启动五种对比算法

在解压后的项目根目录运行。若使用自己的环境，请将下方的 `.venv/bin/python` 换成该环境的解释器。

```bash
nohup .venv/bin/python -u -m python.paper.benchmark --workers 16 >> benchmark.log 2>&1 < /dev/null &
echo $!
tail -f benchmark.log
```

按 Ctrl+C 可退出日志查看。中断后在相同目录重新执行同一条 nohup 命令，程序会复核并跳过已完成的单次记录，补跑所有未保存的任务。请勿并发写同一目录。改动进程数、求解代码、参数或算例后请用 `--output` 指定新目录。先解压再运行，避免对已开始实验的目录覆盖解压。

默认读取 `code/ar_uav-uatr_ma_v1.0/map_ini/` 内所有 TXT。每次用新求解器，实例种子固定为 1，优化种子依次为 1 至 5。每个算例每轮打乱五种方法的执行次序。停止条件仅为 2N 秒，计时含求解器初始化，正在执行的操作可能造成少量超时。

## 结果与核对

请保留整个 `python/runs/paper-baselines/` 目录以及日志和环境记录。正式分析先核对日志末尾出现 `Verified 1000 trials`，再运行以下命令。

```bash
.venv/bin/python -m python.paper.audit python/runs/paper-baselines/paths.jsonl
wc -l python/runs/paper-baselines/{instances,runs,by_map}.csv
```

含表头依次为 41、1001、201 行。用 UTF-8 读取，Python 的 csv 模块可指定 `encoding="utf-8-sig"`。

| 文件 | 内容与检查方法 |
|---|---|
| instances.csv | 40 行算例信息。map_30_1 的 task_size 为 30，instance_no 为 1。组号按规模分别从 1 到 20，跨规模请用完整 instance 标识。三列 type_0_only、type_1_only、either_type 记录各类兼容任务数 |
| runs.csv | 1000 行原始结果。variant、instance、repeat 标识一次求解。seed 为优化种子，trial 为计划编号，允许乱序完成，表格始终按计划编号排序。area 为截止前完成的整田面积，越大越好。另有预算、耗时、代数、种群、分机策略和实例哈希等 |
| by_map.csv | 200 行。每行对应一个算法和一个算例，area_1 至 area_5 按重复编号排列，seed_1 至 seed_5 对应各次种子。汇总有均值、样本标准差、最佳、最差、平均秒数和零代次数。所有行应为 runs=5 且 complete=True |
| plan.json、trials/*.json、paths.jsonl | 实验计划、每次求解的参数和轨迹、最终合并轨迹。断点续跑及后续配对需要保留原始记录 |

两张结果表每完成一次就更新。未开始的组合尚无行，未完成的重复留空，统计只计已完成次数。zero_gens 大于零表示存在未完成一整代的运行，应检查对应的明细和时间预算，保留原始记录。各算法一代所做的工作不同。

并行时 runs.csv 额外记录设定的进程数 workers、工作进程编号 worker_pid 及 worker_cpu_ratio。该比值是工作进程处理一次任务（含本地校验）的 CPU 时间除以实际经过时间。单线程下若长期明显低于 1，请检查抢占或限额。该值无法反映超线程共享计算单元、降频等全部影响。elapsed_seconds 仍单独记录求解时间。

## 后续配对 EDA-UATR

外部实验全部完成后再执行。以下使用增强版和示例配置 C01。若已确定其他配置，请同时修改配置编号与输出目录。先带 --dry-run 验证参考批次，通过后启动。200 次求解的总计时预算为 5 小时。

```bash
.venv/bin/python -m python.paper.benchmark --eda enhanced --config C01 --reference python/runs/paper-baselines --output python/runs/eda-enhanced-C01 --dry-run
nohup .venv/bin/python -u -m python.paper.benchmark --eda enhanced --config C01 --reference python/runs/paper-baselines --output python/runs/eda-enhanced-C01 >> eda.log 2>&1 < /dev/null &
```

EDA 目录同样有 runs.csv、by_map.csv，另有 paired.csv 和 summary.csv。配对依据包括实例内容、实例种子、优化种子和时间预算。paired.csv 的 eda_minus_baseline 为同一算例两种方法各 5 次的平均面积之差，正值表示 EDA-UATR 更优。按规模统计时先按 task_size 分组，每种算法每个规模有 20 个算例。各规模前 4 组曾用于校准，报告全量结果时请注明。
