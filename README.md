# EDA-UATR 农业无人机协同调度

在共同截止期内，调度多架异构无人机协同作业，最大化完整完成的农田面积。关联子区域全部完成后才计入该田块的面积。

Python 实现、数学模型和测试位于 [python/paper](python/paper/README.md)。算例从 [map_ini](code/ar_uav-uatr_ma_v1.0/map_ini) 读取，请保留目录结构。

## 快速运行

使用 Python 3.10 或更高版本和 PyTorch，在仓库根目录执行以下命令。仅运行数学规划模型时需要额外安装 gurobipy 并配置相应许可。

```powershell
python -m unittest python.paper.tests.test_paper
python -m python.paper.run code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt --seed 1 --population 4 --iterations 1
python -m python.paper.calibrate --dry-run
```

最后一条命令仅检查校准计划。正式运行、参数说明和 CSV 格式见 [L27 参数校准](python/paper/README.md#l27-参数校准)。
