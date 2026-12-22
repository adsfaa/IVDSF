# IVDSF: Intelligent Vehicle–Dock Cooperative Scheduling in Logistics Parks


## 1. Quick Start

After extracting the package, navigate to the `IVDSF` directory and use Python 3.10 or later. The implementation supports CPU execution and automatically detects CUDA availability.

### 1.1 Environment Requirements

- Python 3.10 or later
- PyTorch
- CPU or CUDA-compatible GPU

The tested environment uses Python 3.12 and PyTorch 2.16.0+cpu.

### 1.2 Installation and Execution

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python main.py --small --device cpu --out demo
python main.py --small --evaluate --device cpu --out demo
python check_modes.py
```

The first `main.py` command automatically generates 10 synthetic operational shifts and divides them into training, validation, and test sets using a 7/1/2 split.

The execution pipeline includes:

1. Synthetic data generation.
2. Demand predictor pretraining.
3. Two episodes of scheduling policy training.
4. Model selection based on validation performance.
5. Final evaluation on the test set.

The second command loads the best model checkpoint for evaluation. Alternatively, replace `demo` with `runs` to evaluate the lightweight pretrained model included in the package.

Repeated training overwrites existing files associated with the same experimental mode and random seed in the specified output directory.

The `check_modes.py` script evaluates all 12 experimental modes using a small-scale cross-docking scenario with 10% observation noise.

### 1.3 Testing with Example Data

To test the network architecture with the dimensions specified in the paper and a batch of 60 vehicles, use the included `example.csv` file.

This example uses manually constructed data and reduces execution to 24 time steps and one training episode.

```bash
python main.py --csv example.csv --steps 24 --episodes 1 --seeds 42 --out example_run
```

## 2. Project Structure

| File | Description |
|---|---|
| `data.py` | Data loading, chronological splitting, and peak-period vehicle selection. |
| `prepare.py` | Data preprocessing, format conversion, and dataset preparation. |
| `park.py` | Five-minute simulation intervals, local graph construction, feasible action generation, queuing, service processes, and shared rewards. |
| `model.py` | Spatial GAT, two-layer LSTM, causal Transformer, intention prediction head, conflict-aware GAT, dual actors, and centralized critic. |
| `train.py` | Trajectory sampling, five-step-ahead forecasting, GAE, clipped PPO objectives, value loss, and joint training. |
| `baselines.py` | FCFS, SPT, and Genetic Algorithm baselines. |
| `ddpg.py` | Centralized Deep Deterministic Policy Gradient baseline. |
| `main.py` | Experimental configuration, validation, checkpoint management, frozen-policy evaluation, and multi-seed aggregation. |
| `test_ivdsf.py` | Unit tests for the scheduling framework. |
| `test_inputs.py` | Input validation and data conversion tests. |
| `check_modes.py` | End-to-end validation of all experimental modes. |
| `requirements.txt` | Required Python dependencies. |
| `example.csv` | Synthetic example dataset. |

## 3. Preparing Real-World Datasets

The original paper identifies two public data sources.

- [ContainerLog-OCEL](https://zenodo.org/records/8428084)
- [RT-CrossDock](https://data.mendeley.com/datasets/bgbspn8bxm/1)


### 3.1 Unified CSV Format

Each row in the unified CSV file represents a single vehicle arrival. Refer to `example.csv` for a complete example.

| Field | Type or Range | Description |
|---|---|---|
| `episode` | Integer | Chronologically ordered operational shift identifier. |
| `arrival` | Minutes | Vehicle arrival time relative to the beginning of the shift. |
| `service` | Positive number | Required service duration in minutes. |
| `zone` | Integer starting from 0 | Zero-based index of the dock associated with vehicle demand. |
| `role` | `0`, `1` | Inbound (`0`) or outbound (`1`) vehicle. |
| `cargo` | `0`, `1`, `2` | Cargo category. |
| `priority` | `0`, `1` | Vehicle priority indicator. |
| `due` | Minutes | Service deadline relative to the beginning of the shift. |
| `destination` | `1`, `2`, `3` | Destination category. |

The `zone` field must be available at vehicle arrival and must never be inferred from the final scheduling outcome. This restriction prevents future information leakage.

For standard logistics park scenarios, all vehicles have `role = 0`.

In cross-docking scenarios, the first half of the docks handles inbound vehicles, while the remaining docks handle outbound vehicles.

Missing operational shifts are not automatically reconstructed. To maintain consistency with the original paper, verify that the processed datasets contain the expected 150 or 200 recorded shifts and their corresponding vehicle arrival totals.

### 3.2 ContainerLog-OCEL Conversion

For OCEL 2 JSON files, replace the three uppercase activity names in the following example with the actual event types representing vehicle arrival, service initiation, and service completion.

These events must be directly associated with the same `truck` object. Records involving multiple object types must first be linked to their corresponding vehicles.

```bash
python prepare.py ocel log.json container.csv --truck Truck --arrive ARRIVAL --start START --end END
```

The conversion script groups records by arrival date.

If the `zone` attribute is unavailable, the script assigns a proxy zone by summing the bytes of the vehicle identifier and applying a modulo operation.

### 3.3 RT-CrossDock Conversion

Cross-docking records stored in Excel or other formats must first be exported and mapped to CSV files.

```bash
python prepare.py cross trucks.csv cross.csv --pallets pallets.csv --minutes 1
```

The vehicle and pallet tables must contain the following fields.

| Input File | Required Fields | Optional Fields |
|---|---|---|
| `trucks.csv` | `episode`, `truck`, `arrival`, `zone`, `role` | `priority` |
| `pallets.csv` | `episode`, `truck`, `cargo`, `due`, `destination` | None |

The `cargo` field in the pallet table uses categories `A`, `B`, and `C`.

Each vehicle must have associated pallet records, including outbound vehicles.

The conversion script applies the following aggregation rules.

- **Service duration:** Calculated by multiplying the number of pallets by the processing time per pallet.
- **Service deadline:** Determined by the earliest pallet deadline.
- **Destination:** Inherited from the pallet with the earliest deadline.
- **Cargo category:** Determined by the most frequent cargo type among the associated pallets.

## 4. Full-Scale Training and Comparative Experiments

### 4.1 Training and Evaluation Commands

#### Train IVDSF on ContainerLog

```bash
python main.py --csv container.csv --out container
```

#### Train IVDSF on RT-CrossDock

```bash
python main.py --csv cross.csv --cross --out cross
```

#### Train the MAPPO Baseline

```bash
python main.py --csv container.csv --mode mappo --out container
```

#### Conduct an Ablation Experiment

```bash
python main.py --csv container.csv --mode no_cag --out container
```

#### Evaluate Robustness Under Observation Noise

```bash
python main.py --csv container.csv --evaluate --noise 0.15 --out container
```

### 4.2 Default Experimental Configuration

| Parameter | Default Value |
|---|---|
| Number of docks | 12 |
| Vehicle slots | 24 |
| Vehicle slots in cross-docking scenarios | 20 |
| Decision interval | 5 minutes |
| Decision steps per episode | 288 |
| Training episodes | 500 |
| Random seeds | 42, 102, 202, 302, 402 |
| Spatial graph attention | 4 heads × 128 dimensions |
| LSTM | 2 layers × 256 hidden units |
| Causal Transformer | 2 layers × 4 attention heads |
| Conflict-aware attention | 2 heads × 64 dimensions |
| Temporal window length | 8 steps per stage |
| Raw historical observations | 15 frames |
| Forecasting horizon | 5 steps |
| Validation interval | 10 episodes |
| Micro-batch size | 16 steps |
| Gradient accumulation | 256 steps or the end of an episode |

Two consecutive eight-step temporal windows require 15 frames of raw historical observations. Reused vehicle slots are isolated according to vehicle generations to prevent historical information from different vehicles from being mixed.

Complete forecasting windows are constructed exclusively from training shifts. Model selection is performed every 10 training episodes based on validation returns.

The default micro-batch contains 16 time steps. Gradients are accumulated until 256 time steps have been processed or the current episode terminates.

Reduce the value of `--micro` if GPU memory is insufficient.

By default, evaluation selects the feasible action with the highest probability. Enable `--sample` to perform stochastic action sampling.

The following argument disables the first two docks.

```bash
--offline 0 1
```

Changing the number of docks through `--n` requires remapping the `zone` field, configuring the corresponding arrival intensity, and retraining the model.

### 4.3 Experimental Modes

The implementation supports 12 experimental modes, covering the complete framework, ablation studies, conventional scheduling algorithms, and reinforcement learning baselines.

| Mode | Category | Description |
|---|---|---|
| `full` | Proposed model | Complete IVDSF framework. |
| `scratch` | Ablation | Framework without offline pretraining. |
| `no_ste` | Ablation | Framework without the spatio-temporal encoder. |
| `no_dpm` | Ablation | Framework without the demand prediction module. |
| `no_cag` | Ablation | Framework without the conflict-aware graph module. |
| `no_comm` | Ablation | Communication disabled except for self-loops in the policy conflict layer. |
| `fcfs` | Heuristic | First-Come-First-Served scheduling. |
| `spt` | Heuristic | Shortest Processing Time scheduling. |
| `ga` | Metaheuristic | Genetic Algorithm scheduling. |
| `ddpg` | Reinforcement learning | Centralized Deep Deterministic Policy Gradient. |
| `mappo` | Multi-agent reinforcement learning | Multi-Agent Proximal Policy Optimization. |
| `mappo_dpm` | Control experiment | MAPPO with a separately pretrained demand prediction module. |

The `mappo_dpm` mode provides an additional control experiment for assessing the contribution of demand predictor pretraining.

It uses an independently pretrained flat encoder. Its predictions may therefore differ from those generated by the complete IVDSF framework.

### 4.4 Output Files

Experimental outputs are stored in mode-specific subdirectories under the specified output directory.

| File | Description |
|---|---|
| `config.json` | Experimental configuration and dataset split information. |
| `curve.jsonl` | Training trajectories and performance statistics for each random seed. |
| `best.pt` | Best model checkpoint selected according to validation performance for learning-based policies. |
| `test_noise*` | Shift-level evaluation results under the specified observation noise level. |
| `summary*` | Aggregated evaluation statistics across random seeds. |

Summary files report the following statistics.

- Mean performance across random seeds.
- Sample standard deviation.
- Half-width of the two-sided 95% confidence interval calculated using Student's *t*-distribution.

Dispersion statistics and confidence intervals are not estimated for single-seed experiments.

### 4.5 Evaluation Metrics

| Metric | Full Name | Unit | Definition |
|---|---|---|---|
| AWT | Average Waiting Time | Minutes | Average waiting time of vehicles that have entered a dock. |
| TP | Throughput | Vehicles/hour | Number of vehicles processed per hour. |
| DU | Dock Utilization | Percentage | Percentage of available dock capacity utilized. |
| CR | Conflict Rate | Excess requests per 100 arrivals | Cumulative number of excess requests normalized by vehicle arrivals. |
| MS | Makespan | Minutes | Completion time obtained by independently replaying a peak-period batch of 60 vehicles. |

Several considerations apply when interpreting these metrics.

- **AWT:** Includes only vehicles that have entered a dock. The `unfinished` indicator must also be examined to identify incomplete vehicle processing.
- **TP:** Reported in vehicles per hour.
- **DU:** Expressed as a percentage.
- **CR:** Measures cumulative excess requests per 100 vehicle arrivals. Repeated conflicts involving the same vehicles may cause CR to exceed 100.
- **MS:** Evaluated through a separate simulation of 60 vehicles during the peak arrival period. If fewer than 60 vehicles are available or the simulation exceeds four times the shift duration, MS is recorded as `null`.

Invalid makespan evaluations are identified using the following indicators.

| Indicator | Description |
|---|---|
| `ms_too_few` | Insufficient vehicles to construct a 60-vehicle evaluation batch. |
| `ms_timeout` | Simulation exceeds four times the original shift duration. |
