# EDA-UATR Field C28 消融运行包

使用之前运行 Field 的 Ubuntu CPU PyTorch 环境及 Python 3.11。在解压后的 UATR-ablation-C28 根目录运行。

```bash
python -m python.paper.ablation check
python -m python.paper.ablation smoke
nohup python -u -m python.paper.ablation run --workers 14 >> ablation.log 2>&1 < /dev/null &
tail -f ablation.log
```

- check 核对 200 条历史 A0 路径、实例及参数，预览 600 个新任务。
- smoke 用 2 个进程，对两种规模各取第一张图，A0/A4/A5/A6 各跑 12 秒，8 条试跑记录只写入 python/runs/smoke-ablation-C28。试跑的参考值来自 12 秒 A0，不能用于正式分析。
- run 默认 14 个单线程工作进程。A0 直接复用包内 200 条 Field 正式记录。A4 冻结 Q 为初始均匀权重，同时关闭地块顺序和建议机数的自适应学习。A5 保留训练和条件推理，网络排名权重为 0。A6 完全跳过网络，保留 EDA 和与 A5 相同的选机规则、探索随机数消耗。
- 正式按每图每种子打乱 A4、A5、A6 顺序。40 图、5 个种子、2N 秒，共 15 核时。进程意外退出后使用原命令恢复，保持源码和进程数不变，已完成任务先回放再跳过。不要同时启动两个正式批次。

## 结果

运行期间 python/runs/ablation-C28/raw/trials 逐次保留解和路径，raw/runs.csv 记录新增任务。正式批次全部完成后，程序在 python/runs/ablation-C28 根目录写出三份分析表：

| 文件 | 内容 |
|---|---|
| runs.csv | 800 行，含 A0，逐次算例、参数编号、种子、预算、面积、用时、迭代代数、固定参考面积及 rpd_pct |
| by_map.csv | 160 行，逐图逐版本列出 5 次面积、5 次 RPD、面积均值与样本标准差、arpd_pct |
| summary.csv | 12 行，按规模及总体汇总各版本的平均面积与 ARPD |

对每图固定 B 为历史 A0 五次最大面积。该值在这 40 图上均等于此前七种方法共 35 次中的最大值。RPD = 100 × (B − 本次面积) / B，单位为百分数。低者更好，超过 B 时为负。总体 ARPD 为逐图 ARPD 的等权均值。保留同一参考值可跨批次比较。

完成后执行以下命令，仅打包分析所需表格和日志。若需要轨迹复查，可另存 raw 目录。

```bash
tar -czf ~/UATR-ablation-C28-results.tar.gz ablation.log python/runs/ablation-C28/{runs,by_map,summary}.csv
```
