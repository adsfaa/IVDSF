# IVDSF 智能物流园车辆与泊位协同调度

根据所给论文 *A Unified Spatio-Temporal Multi-Agent Reinforcement Learning Framework for Conflict-Aware Cooperative Scheduling in Intelligent Logistics Parks* 独立实现。包内数据、权重和指标均为合成数据上的流程验证。没有使用作者原始划分或检查点，不能据此验证论文表格中的性能或显著性。

## 1. 快速运行

解压后在 IVDSF 目录中使用 Python 3.10 或更高版本。CPU 可运行，自动检测 CUDA。实测环境 Python 3.12、PyTorch 2.16.0+cpu。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python main.py --small --device cpu --out demo
python main.py --small --evaluate --device cpu --out demo
python check_modes.py
```

第一条 main 命令自动合成 10 个班次，按 7/1/2 划分，执行预测器预训练、2 回合调度训练、验证集选优和测试。第二条只加载最优权重。也可以把第二条的 demo 改成 runs，使用随包提供的小模型。重复训练会覆盖同一输出目录下同模式同种子的文件。check_modes.py 用小规模交叉转运场景测试全部 12 种模式，包括 10% 观测噪声。

使用随包 example.csv 测试论文尺寸网络和 60 车批次。这里缩短到 24 步和 1 回合，数据为人工构造。

```bash
python main.py --csv example.csv --steps 24 --episodes 1 --seeds 42 --out example_run
```

## 2. 代码对应关系

|文件|内容|
|---|---|
|data.py、prepare.py|数据转换、按数字编号排序切分、选择跨度最短的连续 60 辆车|
|park.py|5 分钟仿真、局部图、可行动作、排队和服务、共享奖励|
|model.py|空间 GAT、双层 LSTM、因果 Transformer、意图头、冲突 GAT、双 Actor 和集中式 Critic|
|train.py|轨迹采样、未来 5 步监督、GAE、裁剪 PPO 和价值损失、联合训练|
|baselines.py、ddpg.py|FCFS、SPT、遗传搜索和集中式 DDPG|
|main.py|配置、验证、保存权重、冻结评估、多种子汇总|
|test_ivdsf.py、test_inputs.py、check_modes.py|单元测试、输入转换和端到端测试|

## 3. 准备实际数据

论文列出的来源为 [ContainerLog-OCEL](https://zenodo.org/records/8428084) 和 [RT-CrossDock](https://data.mendeley.com/datasets/bgbspn8bxm/1)。没有随包分发。转换脚本需要先核对活动名称、字段和实体关系，尚未在这两个原始下载包上验证。

统一 CSV 每行一次车辆到达。详见 example.csv。episode 为按时间递增的整数班次号，arrival 为自班次起点起算的分钟，service 为正的处理分钟数，zone 为从 0 起的需求归属泊位，role 为入库 0 或出库 1，cargo 为 0/1/2，priority 为 0/1，due 为班次内截止分钟，destination 为 1/2/3。zone 必须在到达时已知，不能由最终实际调度结果反推。普通园区 role 全为 0。交叉转运的前半泊位入库，后半出库。缺失班次不会自动补齐。为与论文一致，应核对 150 或 200 个有记录的班次及相应到达总数。

OCEL 2 JSON 示例命令中的三个大写活动名应替换为数据中与同一 truck 对象直接关联的到达、开始服务、结束服务事件类型。跨对象记录需先关联到车辆。按到达日分组。没有 zone 属性时以车辆标识字节和取模，作为代理分区。

```bash
python prepare.py ocel log.json container.csv --truck Truck --arrive ARRIVAL --start START --end END
python prepare.py cross trucks.csv cross.csv --pallets pallets.csv --minutes 1
```

转运表须先将 Excel 等格式导出并映射为 CSV。车辆表字段为 episode,truck,arrival,zone,role，可选 priority。托盘表为 episode,truck,cargo,due,destination，其中 cargo 使用 A/B/C。每辆车必须有关联托盘，包括出库车。服务时长按托盘数乘以每托盘分钟数计算，取最早到期托盘的截止时间与目的地、数量最多的货类。

## 4. 正式训练与对比

```bash
python main.py --csv container.csv --out container
python main.py --csv cross.csv --cross --out cross
python main.py --csv container.csv --mode mappo --out container
python main.py --csv container.csv --mode no_cag --out container
python main.py --csv container.csv --evaluate --noise 0.15 --out container
```

默认 12 泊位、24 个车辆槽位（转运 20）、288 步、500 回合，种子 42/102/202/302/402。空间注意力 4×128，LSTM 2×256，Transformer 两层四头，冲突注意力 2×64。连续两级 8 步窗口采用 15 帧原始历史。按车辆代次隔离复用槽位。仅在训练班次内构造完整预测窗口。每 10 回合按验证回报选优。默认微批 16 步，梯度累计至 256 步或回合末，显存不足可降低 --micro。默认评估取最大概率，--sample 改为采样。--offline 0 1 可关闭前两个泊位。改变 --n 需重新映射 zone、配置相应到达强度并重新训练。

模式 full 为完整模型，scratch 关闭离线预训练，no_ste、no_dpm、no_cag、no_comm 对应四种消融。no_comm 仅保留策略冲突层自环。基线包括 fcfs、spt、ga、ddpg、mappo，另提供 mappo_dpm 作为预训练对照。该对照采用平坦编码器独立预训练，预测值不保证与 full 相同。

输出位于指定目录的模式子目录。config.json 记录配置与划分。每个种子保存 curve.jsonl、学习策略的 best.pt 及逐班次 test_noise 文件。summary 文件按种子报告均值、样本标准差及 Student t 双侧 95% 置信区间半宽。单种子不估计离散度。AWT 只计已入泊车辆，需同时检查 unfinished。TP 单位为辆/小时，DU 为百分比，CR 为每百次到达的累计多余请求数，重复冲突可超过 100。MS 单独重放峰段 60 车，单位为分钟，样本不足或超过四倍班次长度时记 null，并分别标记 ms_too_few 或 ms_timeout。

## 5. 实现假设与边界

- 论文未提供园区地图、仿真封装及场景构造脚本。泊位间距设为 12 米，缓冲区距泊位 60 米，相邻两个泊位共用通道。速度基准 45 米/分钟并随拥堵下降。超出车辆槽位的请求按到达顺序在入口等待。服务连续计时，资源在下一决策点释放。各班次独立初始化。
- 泊位动作 2 以优先预留给行程最短的当前请求近似。已预留车辆锁定至完成，未实现中途改派。冲突落选者在下一步继续等待。可行性按角色、可用性和 150 米范围控制，各货类共享同角色设备。没有独立建模托盘库存守恒或跨车依赖。
- 普通园区以训练集同货类均值估计服务时长，真实时长仅用于仿真。转运假设到达时已知托盘数。特征按固定物理尺度编码，噪声范围从训练集 FCFS 轨迹估计。训练集 FCFS 轨迹也用于一次默认预训练，可调 --pretrain。意图分数作为车辆动作残差以传递梯度。集中式价值网络使用所有槽位及泊位特征，未额外编码场外积压。
- GA 使用 60 个排列、50 代精英选择与交换变异，优化当前分配的等待、紧急度、服务和距离代理目标。DDPG 使用连续偏好、OU 噪声和可行 argmax，泊位按 FCFS。基线未公开的参数和目标均为近似。没有重做奖励网格搜索、多 GPU 计时及论文显著性分析。
