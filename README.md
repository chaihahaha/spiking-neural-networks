# spiking-neural-networks（重构版 + 生物物理/局部可塑性 SNN）

本仓库基于 [chaihahaha/spiking-neural-networks](https://github.com/chaihahaha/spiking-neural-networks)
（电导型 LIF 神经元 + 指数 STDP + 泊松/相关脉冲序列），做了四件事：

1. **保留原实现**：原始 6 个脚本原样归档在 `legacy/`，作为等价性测试的 golden reference；
2. **重构核心代码**：新增可复用、可测试、向量化的 `snn` 包，与 legacy 逐比特（bit-for-bit）等价，并修复若干缺陷；
3. **Fashion-MNIST 对比研究**：在 `benchmarks/` 中实现并训练了仓库原生范式 STDP-SNN（已升级为**层级生物物理 + 多巴胺 RPE 三因子学习**版本：两层电导型 LIF、不应期/SFA、易化 STP、可塑 top-down 反馈、triplet STDP、L1 突触归一化，以及多巴胺 RPE 神经元门控的决策可塑性）、监督 BPTT-SNN 与
   ViT-tiny Attention 三个模型，对比精度 / 参数量 / 噪声鲁棒性 / 训练耗时，
   报告见 [`benchmarks/results/comparison.md`](benchmarks/results/comparison.md)；
4. **生物物理与局部可塑性扩展**（重点）：围绕 INCF 课程
   [*Computational Modeling of Neuronal Plasticity*](https://training.incf.org/course/computational-modeling-neuronal-plasticity)
   及课程之后的前沿进展（Triplet STDP、钙基可塑性 + 慢钙积分器、BTSP、爆发依赖可塑性、三因子资格迹、稳态可塑性），
   新增 `snn/biophys.py`、`snn/plasticity.py`、`snn/neuro_experiments.py`，配套测试与文献综述
   [`docs/neuro_plasticity.md`](docs/neuro_plasticity.md)。这一部分关注**真实神经科学支撑的物理仿真 SNN**，
   与依赖全局反向传播的 BPTT 形成对照。

## 目录结构

| 路径 | 内容 |
|---|---|
| `snn/` | 重构后的核心包：`config.py`（参数配置）、`spike_trains.py`（泊松/相关脉冲）、`topology.py`（网络拓扑）、`simulator.py`（向量化 LIF+STDP 仿真器）、`plotting.py`、`experiments.py`、`__main__.py`（CLI）；**生物物理扩展**：`biophys.py`（电导 LIF + 不应期/ALIF/STP + 可塑性接口）、`plasticity.py`（局部可塑性规则）、`neuro_experiments.py`（7 个演示实验） |
| `docs/` | [`neuro_plasticity.md`](docs/neuro_plasticity.md)：INCF 教程 13 课对照、2020s 前沿进展、公式/参数/文献、演示结果与 API |
| `legacy/` | 原始脚本：`run_sim.py`、`Parameters_Int_and_Fire.py`、`Poisson_Spike_Trains.py`、`Correlated_Spike_Trains.py`、`sim_with_jax.py`、`sim_with_ray_slow.py` |
| `tests/` | pytest：与 legacy 逐比特等价（`test_equivalence_legacy.py`）、脉冲序列统计（`test_spike_trains.py`）、随机种子可复现（`test_reproducibility.py`）、生物物理与局部可塑性（`test_neuro_plasticity.py`，20 个用例）、层级 SNN-DA（`test_snn_stdp_da.py`，5 个用例） |
| `benchmarks/` | Fashion-MNIST 对比基准（数据加载、三个模型、训练脚本、汇总分析） |
| `results/` | 原仓库两个实验的复现输出（图表 + `summary.json`）；`results/neuro/` 为神经科学演示实验的 7 张图与 `summary.json` |
| `benchmarks/results/` | 基准结果：`attention.json`、`snn_bptt.json`、`snn_stdp.json`、`comparison.{json,md}`、`figures/`、`checkpoints/` |

## 环境准备

本机使用 conda 环境 `snn`（Python 3.11，实测依赖版本：numpy 2.4.6、scipy 1.17.1、matplotlib 3.11.2、
networkx 3.6.1、scikit-learn 1.9.1、pytest 9.2.0、torch 2.9.0+cu126、torchvision 0.24.0+cu126）：

```powershell
conda create -n snn python=3.11 -y
conda activate snn
pip install -r requirements.txt
# 基准额外依赖（GPU 版 torch 建议从 PyTorch 官方源安装，例如 cu126）：
pip install -r requirements-bench.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

也可以 `pip install -e ".[test,bench]"`（见 `pyproject.toml`）。

## 快速开始

运行与原仓库等价的实验 1 / 实验 2（30000 ms 仿真，向量化后各约 1 秒）：

```powershell
python -m snn --experiment all --seed 0 --outdir results
# 可选：--experiment 1 / 2 / all，--t-max 1000 覆盖仿真时长
```

运行生物物理 / 局部可塑性演示实验（7 个实验，共约 14 秒，生成 `results/neuro/` 下的图与 `summary.json`）：

```powershell
python -m snn.neuro_experiments                    # 全部实验
python -m snn.neuro_experiments --only triplet calcium btsp
```

运行单元测试（原有 8 个 + 神经科学模块 20 个 + SNN-DA 5 个，共 33 个用例）：

```powershell
pytest
pytest tests/test_neuro_plasticity.py -q           # 仅新模块，约 3 秒
```

复现 Fashion-MNIST 对比基准（约 25 分钟，RTX 3060 Laptop；其中层级 SNN-DA 两阶段训练约 19 分钟）：

```powershell
python -m benchmarks.run_all           # 依次训练 3 个模型并调用 analyze
python -m benchmarks.analyze           # 仅重新生成 comparison.md / figures / comparison.json
# 单独训练示例：
python -m benchmarks.train_attention --epochs 20 --seed 0
python -m benchmarks.train_snn_bptt --epochs 20 --seed 0
python -m benchmarks.train_snn_stdp --seed 0
```

## 重构要点

- **向量化仿真**：把逐时间步的 Python 神经元/突触对象循环改写为 NumPy 向量化实现（`np.bincount` 聚合突触电流、
  预计算输入脉冲序列的 `last_spike` 查表），默认 30000 ms 仿真从原来的慢速对象循环降到 ~0.7–1.0 s。
- **逐比特等价**：严格保留 legacy 的浮点求和顺序、双窗口 `pre_spiking/post_spiking` 判定、`last_spike` 初值等
  实现细节（quirk），`tests/test_equivalence_legacy.py` 以 `rtol=atol=1e-12` 与脉冲栅格完全一致作为断言；
  因此不改变原仓库模型语义，只改工程结构。
- **修复/改进**：不在无效分支上计算 STDP 指数项（消除 overflow 警告）；修复空脉冲序列导致的崩溃；
  输入接口吸收 `numpy` / 列表；随机种子统一由 `seed` 参数传入并可复现；提供 dataclass 配置、CLI、绘图与实验编排模块。
- **保留原始实现**：`legacy/` 目录下的 6 个脚本未做改动，方便对照。

原实验复现结果（`results/`）：实验 1 单读出神经元 2892 个脉冲（平均 96.4 Hz），相关输入组 1/组 2 权重由 0.5 分别增至
11.46 / 9.65；实验 2 的 20 个隐层神经元 130 条有效突触权重均值由 0.6 变为 7.93。

## 生物物理与局部可塑性 SNN（神经科学重点）

新增模块把 INCF 教程中的基础机制与 2006–2026 年的重要进展实现为可插拔、可测试的局部规则。完整综述（公式、参数来源、
实验结果、参考文献）见 [`docs/neuro_plasticity.md`](docs/neuro_plasticity.md)。

| 机制 | 实现 | 关键文献 | 演示图（`results/neuro/`） |
|---|---|---|---|
| 不应期、脉冲频率适应（ALIF）、Tsodyks–Markram 短时可塑性（PPF/PPD） | `BioNeuronParams`、`BioSynapseParams`、`BiophysicalSNN`（`snn/biophys.py`） | INCF 课程；Tsodyks & Markram 1997 | `biophys_dynamics.png` |
| Triplet STDP（配对频率依赖，复现 Sjöström 2001 视觉皮层数据） | `TripletSTDP`（`snn/plasticity.py`） | Pfister & Gerstner 2006 | `triplet_vs_pairwise.png` |
| 钙基 BCM 式可塑性 + 慢钙积分器 `c*`（τ*=70 s） | `CalciumPlasticity` | Graupner & Brunel 2012；Luboeinski & Tetzlaff 2021；Chindemi et al. 2022 | `calcium_bcm.png` |
| BTSP（平台电位 [-6,+4] s 窗口，内窗 LTP/外窗 LTD，单次诱导位置野） | `BTSPRule` | Bittner et al. 2017；Wu & Maass 2025；Jain et al. 2024；Magee 2026 | `btsp.png` |
| 爆发依赖可塑性（burst LTP / isolated LTD，滑动爆发概率 P̄ 门控） | `BurstDependentPlasticity` | Payeur et al. 2021 | `burst_dependent.png` |
| 三因子学习（资格迹 + 延迟神经调质/奖赏信号，无需 BPTT） | `ThreeFactorRule` | Frémaux & Gerstner 2016；Gerstner et al. 2018；Bellec et al. 2020 | `three_factor.png` |
| 稳态可塑性（乘性突触缩放、L1/L2 归一化、阈值稳态/内在可塑性） | `SynapticScaling`、`SynapticNormalization`、`IntrinsicPlasticity` | Turrigiano 1998；Triesch 2005；Hengen et al. 2016 | `homeostasis.png` |

公开 API 已从 `snn` 包导出（`BiophysicalSNN`、各类可塑性规则、`make_rule`、`run_protocol` 等）；按类别构造规则可用
`PLASTICITY_REGISTRY` / `make_rule("triplet_stdp")`。演示实验遵循固定随机种子，数值摘要写入
`results/neuro/summary.json`，例如：

- Triplet vs pairwise（60 对，Δt=+10 ms）：triplet 在 1 Hz 仅 +6.8e-5、40 Hz +0.534、50 Hz +0.741，与实验趋势一致；pairwise 在 1 Hz 为 +0.364、50 Hz 降至 -0.103；
- 钙基可塑性（2 s 配对）：10–40 Hz 为 LTD（最大 -0.295）、50–80 Hz 为 LTP（最大 +0.339）；慢积分器 c* 在 5/20/60 Hz 终值 619/2444/7284，对应 Δw = 0/-0.148/+0.252；
- BTSP：单平台电位扫描给出严格阶梯（内窗 [-3,+2] s 为 LTP、外窗 [-6,-3)∪(2,4] s 为 LTD）；40 细胞环形轨道上单个平台电位把 17 个输入突触从 0 翻转为 1，形成单次位置野；
- 爆发依赖可塑性：20 次 burst 使权重 0.5→0.553（P̄=1），随后 10 次孤立脉冲将权重压低到 0.0046（P̄=0.484）；无教学信号时权重不变；
- 三因子学习：延迟 600 ms 的 +1/−1 教学信号把两个线索权重分别改动 +0.0128/−0.0128，无教学信号时 Δw=0；
- 稳态：输入率 8→30 Hz 切换时对照发放率 0→11.9 Hz，突触缩放、内在可塑性及二者联合分别将阶段 2 平均率拉回 6.05 / 5.9 / 5.5 Hz。

**为什么强调「物理仿真 SNN 而非人造 BPTT」**：BPTT 依赖全局损失反向传播与替代梯度，是优化工具而非生物学习机制；
上述规则只使用局部量（前/后脉冲迹、钙浓度、平台电位、神经调质、自身权重与发放率），是在线、因果、事件驱动的，
并且每一项都有实验神经科学文献支撑。`benchmarks/models/snn_stdp.py` 已把这些核心机制组成**层级 SNN-DA** 并接入 Fashion-MNIST：
784→2000→256 两层电导型 LIF（不应期 + SFA/ALIF + 双层侧抑制 + 易化型 Tsodyks–Markram STP），L2 通过可塑 top-down 反馈回投 L1（弱增益 0.25），
W1/W2/Wfb 均由 all-to-all triplet STDP 与每列 L1 归一化更新；决策层 10 个 Q 神经元由**多巴胺 RPE 神经元**调制——RPE = r − Q_a，
相位性放电率（5 Hz 基线 + 20 Hz/RPE）门控三因子 Hebbian，仅增强/抑制被选动作对应的突触列。训练分为 1 个无监督 triplet-STDP 巩固 epoch
与 10 个冻结 STDP 的多巴胺 RPE 决策 epoch；**没有显式 loss、梯度反向传播或优化器，环境标签只用于给出标量奖赏**。
内在阈值可塑性 IP 仍作为可选开关 `--ip`。BPTT-SNN 仍保留在 `benchmarks/` 中作为工程精度上界对照（见下节）。

## Fashion-MNIST：SNN vs Attention 结果摘要

实验设置：Fashion-MNIST 60,000 训练 / 10,000 测试，seed=0；同一台 RTX 3060 Laptop GPU。

| 模型 | Test Acc | Best Acc | 参数量 | 训练耗时 | σ=0.5 噪声准确率 |
|---|---|---|---|---|---|
| Attention (ViT-tiny, 4×4 patch, d=128, 4 层 4 头) | **90.55%** | **90.61%** | 540,170 | 138 s | 57.94% |
| SNN-BPTT (784→448→448→10 LIF, T=25, arctan 替代梯度) | 89.98% | 89.98% | 556,416 | 217 s | 76.10% |
| SNN-DA（两层电导 LIF 784→2000→256 + SFA + 易化 STP + 可塑 top-down 反馈 + triplet STDP + L1 归一化 + 10 Q 神经元 + 多巴胺 RPE, T=200, 1 STDP + 10 DA-RPE epoch） | 78.97% | 78.97% | 2,614,570 | 956 s | 68.66% |

**哪个更强？**

- **只看干净精度**：Attention 略强（90.55% vs 89.98%，+0.57 pp），二者基本处于同一水平，且参数量相近；
  训练曲线显示 SNN-BPTT 前 10 个 epoch 反而领先，第 11 个 epoch 起被 Attention 反超。
- **噪声鲁棒性**：高斯噪声 σ=0.5 时 Attention 跌至 57.94%，而 SNN-BPTT 仍有 76.10%、SNN-DA 为 68.66%，
  脉冲率编码 + 阈值发放对输入扰动的容忍度明显更强；SNN-DA 在 σ=0.5 下还比旧单层无监督 STDP（65.09%）高 3.57 pp
  （σ=0.1/0.2/0.3 分别为 77.97%/76.58%/74.55%）。
- **训练成本与学习范式**：Attention 每 epoch 最快（稠密 GEMM 对 GPU 友好），SNN-BPTT 因 25 步时间展开约慢 1.5 倍；
  SNN-DA 采用两阶段局部可塑性（1 个无标签 triplet-STDP 巩固 epoch 约 141 s + 10 个冻结 STDP 的多巴胺 RPE 决策 epoch，
  每 epoch 约 81.5 s 训练 + 13.7 s 评估，共 956 s），是唯一不依赖反向传播、显式损失函数或优化器的模型。
- **无监督 / 生物可塑性**：层级 SNN-DA 用纯局部规则完成分类——W1/W2/Wfb 由 triplet STDP 与每列 L1 归一化更新，
  决策层 10 个 Q 神经元由多巴胺 RPE 神经元（RPE = r − Q_a，5 Hz 紧张性 + 20 Hz/RPE 相位性放电）门控的三因子 Hebbian
  只更新被选动作对应的突触列；环境标签只产生标量奖赏 ±1，优化目标由 RPE 门控的可塑性自发涌现。
  全量 60k 训练中决策阶段测试准确率由 66.45% 升至 78.97%（batch_acc 34.4%→57.0%，rpe 均值≈0，DA 发放率≈7.8 Hz，
  Q_chosen 均值 −0.31→+0.14）；与旧单层无监督 STDP + 逻辑回归读出（80.75%，1,588,010 参数，206 s）相比，
  干净精度 −1.78 pp，但参数量增至 2,614,570（2,592,000 个 STDP 可塑突触 + 22,570 个 Q 决策突触）、训练更慢，
  且 σ=0.5 噪声准确率 +3.57 pp；在冻结特征上逻辑回归上限为 79.75%（10k 训练），说明 Q 神经元已接近当前特征的线性可分上限。
  8192/1000 离线 DA-Q 消融（1 个 STDP epoch + 30 个决策 epoch，测试集抽样噪声约 ±1.3 pp）显示：无反馈 L1 75.7%、
  强反馈 gain=4 L1 74.8%/L1+L2 75.1%、弱可塑反馈 gain=0.25 L1 77.4%/L1+L2 78.3%、冻结反馈可塑性降至 74.7%/74.5%，
  说明弱且可塑的 top-down 反馈与 L2 读出共同带来增益，过强反馈会破坏 L1 选择性。
  它仍是「机制可行性验证」而非性能最优解：干净精度与参数效率落后于监督模型，σ=0.5 保持率（68.66%）也低于旧版简化模型（77.76%）。
  更多可塑性与稳态机制见上节与 [`docs/neuro_plasticity.md`](docs/neuro_plasticity.md)。

详细报告（含图表 `figures/accuracy_bar.png`、`noise_robustness.png`、`training_curves.png`）见
[`benchmarks/results/comparison.md`](benchmarks/results/comparison.md)。
