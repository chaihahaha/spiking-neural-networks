# 生物物理 SNN 与局部突触可塑性：从 INCF 教程到前沿进展

本仓库最初的仿真代码与基准面向「电导型 LIF + 指数 STDP」以及工程化的 BPTT 训练（其中 `benchmarks/` 的无监督 STDP 基线现已升级为层级生物物理 + 多巴胺 RPE 实现，见 3.3–3.4 节）。BPTT 依赖全局损失、BPTT 展开与替代梯度，是优化工具而非生物学习机制。本文档记录按 [INCF 课程 *Computational Modeling of Neuronal Plasticity*](https://training.incf.org/course/computational-modeling-neuronal-plasticity)（Kleberg & Triesch）梳理的基础机制，以及课程之后（重点 2020s）学术界的新进展如何落地到本目录的代码与可复现实验中：

| 模块 | 内容 |
|---|---|
| [`snn/biophys.py`](../snn/biophys.py) | 电导型 LIF 神经元（不应期、ALIF 适应、内在可塑性）、Tsodyks–Markram 短时可塑性、`BiophysicalSNN` 仿真器 |
| [`snn/plasticity.py`](../snn/plasticity.py) | 局部可塑性规则接口与实现：Pairwise/Triplet STDP、钙基可塑性（含慢钙积分器）、三因子资格迹、BTSP、爆发依赖可塑性、突触缩放/归一化、内在可塑性，`PLASTICITY_REGISTRY` 与 `run_protocol` |
| [`snn/neuro_experiments.py`](../snn/neuro_experiments.py) | 7 个可复现演示实验（生成 `results/neuro/*.png` 与 `summary.json`） |
| [`tests/test_neuro_plasticity.py`](../tests/test_neuro_plasticity.py) | 20 个单元测试，约 3 秒跑完 |

> 设计约束：`BiophysicalSNN` / `plasticity.py` 与原有 `VectorizedSNNSimulator` 完全独立，不改变 legacy 逐比特等价性（`tests/test_equivalence_legacy.py` 仍然通过）。

---

## 1. INCF 教程 13 课与本仓库实现对照

教程逐课讲授了脉冲神经元建模与经典可塑性/稳态机制。下表给出每课主题与对应实现位置：

| # | 教程主题 | 核心概念 | 本仓库实现 |
|---|---|---|---|
| 1 | LIF neuron | 膜时间常数、漏电位、阈值、重置 | `BioNeuronParams` / `BiophysicalSNN`（`snn/biophys.py`），沿用原 `snn/simulator.py` 电导 LIF 数值细节 |
| 2 | Synaptic input | 电导型兴奋/抑制突触、反转电位 | `BioSynapseParams`（`e_exc=0`、`tau_exc=3 ms`、`e_inh=-80`、`tau_inh=5 ms`） |
| 3 | Integration time step | 数值积分步长与稳定性 | `dt`（默认 1 ms），所有膜/突触/迹更新使用精确指数衰减 `exp(-dt/tau)` |
| 4 | Poisson spike trains | 泊松脉冲序列生成与率编码 | `snn/spike_trains.py` 的 `poisson_spike_trains`；演示实验 `_poisson_input` |
| 5 | Spike-rate adaptation | 脉冲频率适应（ALIF） | `BioNeuronParams.sfa_inc` / `tau_sfa`，每脉冲后阈值抬升 `sfa_inc` mV 并按 `tau_sfa` 衰减 |
| 6 | Refractory period | 绝对不应期 | `BioNeuronParams.t_ref`（按 `round(t_ref/dt)` 步阻塞发放） |
| 7 | STDP | 成对脉冲时序可塑性 | `PairwiseSTDP`（`snn/plasticity.py`；与原 `snn/simulator.py` 的指数 STDP 同构） |
| 8 | Correlated spike trains | 相关输入脉冲序列 | `snn/spike_trains.py` 的 `correlated_spike_trains`（原实验 1/2 使用） |
| 9 | Correlations and STDP | 相关活动下的 STDP 竞争 | 原 `snn/experiments.py` 实验 1/2；新模块用 triplet 频率依赖与爆发依赖可塑性演示更高阶相关性效应 |
| 10 | Synaptic normalisation | 突触权重归一化 | `SynapticNormalization`（L1/L2 行归一化，`target_norm`、`every_steps`） |
| 11 | Intrinsic plasticity | 内在可塑性/阈值稳态 | `IntrinsicPlasticity`（Triesch 2005 风格的阈值梯度规则，`r_target`、`eta`） |
| 12 | Short-term facilitation | 短时突触易化 | `BioSynapseParams.stp_enabled`（Tsodyks–Markram 模型，`stp_tau_fac > stp_tau_rec` 时易化主导） |
| 13 | Short-term depression | 短时突触抑制 | 同上（`stp_tau_rec > stp_tau_fac` 时抑制主导，`stp_u` 为基线释放概率） |

短时可塑性采用 Tsodyks–Markram 形式（仅作用于兴奋性释放；抑制性权重不加 STP）：

```text
u <- u + U (1 - u)          每次脉冲（U = stp_u）
释放 = u * x
x <- x - u * x              资源消耗
d u/dt = (U - u) / tau_fac  （tau_fac = stp_tau_fac）
d x/dt = (1 - x) / tau_rec  （tau_rec = stp_tau_rec）
```

---

## 2. 教程之后的学术进展（实现与参数来源）

### 2.1 Triplet STDP（Pfister & Gerstner 2006）

- **生物学背景**：成对 STDP 无法解释 Sjöström 等（2001）在视觉皮层观察到的配对频率依赖：同样 Δt = +10 ms，1 Hz 时几乎不增强，40–50 Hz 时显著 LTP。原因是高频下前后脉冲之外的「第三个脉冲」也参与诱导。
- **规则**（Pfister & Gerstner 2006, Eq. 5–6，all-to-all 形式；先衰减并读取迹，再更新迹）：

```text
post 脉冲： Δw =  A2+ r1(t) + A3+ r1(t) o2(t - ε)
pre  脉冲： Δw = -A2- o1(t) - A3- o1(t) r2(t - ε)
d r1/dt = -r1/tau_+  + [pre]      d o1/dt = -o1/tau_-  + [post]
d r2/dt = -r2/tau_x  + [pre]      d o2/dt = -o2/tau_y  + [post]
```

- **默认参数**（视觉皮层 All-to-All Full 拟合，Table 3；时间常数取 Bi & Poo 2001）：
  `tau_plus=16.8 ms`、`tau_minus=33.7 ms`、`tau_x=101 ms`、`tau_y=125 ms`；
  `a2_plus=5e-10`、`a3_plus=6.2e-3`、`a2_minus=7e-3`、`a3_minus=2.3e-4`。
- **代码**：`TripletSTDP`（`snn/plasticity.py`）。
- **演示结果**（60 对，Δt = +10 ms，w0=0.5，无权重裁剪；图 `results/neuro/triplet_vs_pairwise.png`）：

| 配对频率 (Hz) | Pairwise Δw | Triplet Δw | Sjöström 2001 实验 Δw（误差棒 SEM） |
|---|---|---|---|
| 1  | +0.364 | +0.00007 | — |
| 5  | +0.364 | +0.049 | — |
| 10 | +0.358 | +0.132 | +0.14 ± 0.10 |
| 20 | +0.292 | +0.247 | +0.29 ± 0.14 |
| 40 | +0.041 | +0.534 | +0.53 ± 0.11 |
| 50 | -0.103 | +0.741 | +0.56 ± 0.26 |
| 0.1 | — | — | -0.04 ± 0.05 |

Triplet 规则复现了「低频无变化、高频单调增强」，而成对规则在 40–50 Hz 反而回落甚至反号。

### 2.2 钙基可塑性（Graupner & Brunel 2012）与慢钙积分器（Chindemi et al. 2022）

- **生物学背景**：突触后钙浓度是诱导 LTP/LTD 的共同信号；中等钙浓度触发 LTD，高钙触发 LTP，形成 BCM 式的频率/强度依赖（Bienenstock, Cooper & Munro 1982）。Graupner & Brunel（2012）用双稳态突触效能变量 ρ 描述这一过程。
- **方程**（`CalciumPlasticity`）：

```text
τ_ρ dρ/dt = -ρ (1 - ρ)(ρ* - ρ)
            + γ_p (1 - ρ) Θ[c - θ_p]
            - γ_d        ρ Θ[c - θ_d]
c(t) = c_pre Σ δ_pre exp(-(t-t_pre)/τ_ca) + c_post Σ δ_post exp(-(t-t_post)/τ_ca)
```

- **默认参数**（海马拟合，转引自 Luboeinski & Tetzlaff 2021, Commun Biol, Table 2）：
  `c_pre=1.0`、`c_post=0.2758`、`tau_ca=48.8 ms`、`tau_rho=688400 ms` (`688.4 s`)、
  `gamma_p=1645.6`、`gamma_d=313.1`、`theta_p=3.0`、`theta_d=1.2`、`rho_star=0.5`；
  可选 `pre_delay_ms`（文献 18.8 ms）、`noise_sigma`（文献 0.290436，阈值化 Langevin 噪声）。
- **慢钙积分器**（Chindemi et al. 2022, Nat Commun 13:3038，用于把稀疏钙瞬态累积到行为时间尺度）：

```text
dc*/dt = -c*/tau* + c(t),   tau* = 70 s (70000 ms)
```

  启用 `slow_tau_ms > 0` 后阈值作用于 `c*`；因 `c*` 与 `c` 量纲不同，阈值需重标定。演示实验取 `theta_d*=1500`、`theta_p*=5000`。
- **代码**：`CalciumPlasticity`（`snn/plasticity.py`）。
- **演示结果**（2 s 配对，w0=0.5，无权重裁剪；图 `results/neuro/calcium_bcm.png`）：

| 频率 (Hz) | 1 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 80 |
|---|---|---|---|---|---|---|---|---|---|
| Δw（瞬时钙） | 0 | 0 | -0.012 | -0.194 | -0.295 | -0.225 | +0.280 | +0.339 | +0.339 |

慢积分器（`tau*=70 s`）下 5/20/60 Hz 的终值 `c*` 分别约为 619 / 2444 / 7284，对应 Δw = 0 / -0.148 / +0.252：同样呈现「低频不改变、中频 LTD、高频 LTP」的 BCM 曲线，但时间尺度由毫秒级钙瞬态扩展到秒级积分。

### 2.3 BTSP：行为时间尺度突触可塑性（Bittner et al. 2017；Wu & Maass 2025）

- **生物学发现**：海马 CA1 中，一次树突平台电位（plateau potential）即可在数秒窗口内重写突触权重并**单次**形成位置野（Bittner et al. 2017, Science 357:1033）。窗口是不对称的：平台电位前约 6 s 到后约 4 s 内的突触前活动受影响，内窗（约 [-3, +2] s）诱导 LTP，外窗（[-6, -3) s 与 (2, +4] s）诱导 LTD；单个突触以一定概率发生低↔高翻转（Milstein et al. 2021, eLife 10:e73046）。
- **近年进展**：
  - Jain et al. 2024, Nature 635:151–159：BTSP 中 CaMKII 的树突、延迟、随机激活（DDSC），在诱导后 10–100 s 才出现；
  - Madar et al. 2025, Nat Neurosci（DOI 10.1038/s41593-025-01894-6）：位置场的跨试次漂移用 BTSP 而非毫秒级 STDP 解释；
  - Wu & Maass 2025, Nat Commun 16:342：把 BTSP 简化为二值突触规则，用于二值联想记忆与单次学习；
  - Magee 2026, Nat Neurosci 29:520–534：BTSP 的性质、要素与功能综述。
- **实现**（`BTSPRule`，Wu & Maass 2025 Eq. 1 的在线版本）：
  - 低权重 `w_low=0`、高权重 `w_high=1`；
  - 平台电位 `ctx.plateau` 开启 `[-window_ms, +future_window_ms] = [-6000, +4000] ms` 窗口；
  - 内窗 `[-inner_before_ms, +inner_after_ms] = [-3000, +2000] ms`：低→高（LTP）；外窗：高→低（LTD）；
  - 每个突触每次平台电位至多翻转一次（`once_per_plateau=True`），翻转概率 `p_flip=0.5`；
  - 同时在线处理回溯（缓存近期 pre 脉冲，最新优先以避免外窗先触发翻转）与前瞻（挂起 plateau，等待未来 pre 脉冲）。
- **演示结果**（图 `results/neuro/btsp.png`）：
  - 单平台电位扫描（dt=5 ms，±250 ms 步进）给出干净阶梯：Δt∈[-3, +2] s 为 +1（LTP），[-6, -3) s 与 (+2, +4] s 为 -1（LTD），窗口外为 0；
  - 位置野：40 个环形位置细胞（视野 σ=0.2 rad，2 圈 ×20 s），第 2 圈 t=30 s（位置 π）施加单个平台电位，最终有 17 个突触（位置 1.73–4.24 rad，包含 LTP 窗对应的 [2.20, 3.77] rad）由 0 翻转为 1，其余保持 0——单次经历诱导的位置野。

### 2.4 爆发依赖可塑性 BDSP（Payeur et al. 2021）

- **生物学发现**：突触后单个动作电位倾向于诱导 LTD，而高频爆发（burst）诱导 LTP；Payeur、Guerguiev、Zenke、Richards & Naud（2021, Nat Neurosci 24:1010–1019）把这一现象与阈值自适应结合，提出适用于 SNN 的局部规则。
- **规则**（`BurstDependentPlasticity`）：

```text
dW_ij/dt = eta * M(t) * [ B_i(t) - Pbar_i(t) * E_i(t) ] * Etilde_j(t)

B_i(t)    ：burst 事件（ISI < b_th_ms=16 ms 的第二个脉冲）
E_i(t)    ：event 事件（孤立脉冲或 burst 的第一个脉冲）
Etilde_j  ：突触前迹，tau_pre = 50 ms
Pbar_i    = Bbar_i / Ebar_i，两者为 tau_avg = 15 s 的指数滑动平均，裁剪到 [0, 1]
M(t)      ：神经调质/教学信号（None 表示 0，不学习）
```

  一个 burst 先以 event 触发抑制 `-eta Pbar Etilde`，再以 burst 触发增强 `+eta Etilde`，净效应为 `eta (1 - Pbar) Etilde`；纯 burst 会使 `Pbar → 1` 趋于饱和，而历史上有 burst 之后的孤立脉冲则因 `Pbar > 0` 触发 LTD，形成自调节门控。
- **代码**：`BurstDependentPlasticity`（`snn/plasticity.py`），演示实验见 `exp_burst_dependent`（`snn/neuro_experiments.py`）。
- **演示结果**（w0=0.5，`results/neuro/burst_dependent.png`）：

| 条件 | 终权重 | Δw | 终 P̄ |
|---|---|---|---|
| 20 次 burst（有教学信号） | 0.553 | +0.053 | 1.000 |
| 10 次 burst 后 10 次孤立脉冲 | 0.0046 | -0.495 | 0.484 |
| 仅 10 次孤立脉冲 | 0.500 | 0 | 0 |
| 20 次 burst 但无教学信号 | 0.500 | 0 | 1.000 |

### 2.5 三因子学习规则与资格迹（Frémaux & Gerstner 2016；Gerstner et al. 2018；Bellec et al. 2020）

- **生物学背景**：多巴胺、乙酰胆碱等神经调质构成「第三因子」；前/后脉冲共同激活在突触处留下可衰减的资格迹（eligibility trace），只有当延迟到达的奖赏/惩罚信号出现时才改变权重，从而解决跨秒级延迟的信用分配问题。这一框架同时连接生物可塑性与在线 SNN 学习（e-prop，Bellec et al. 2020, Nat Commun 11:2318）。
- **规则**（`ThreeFactorRule`）：

```text
e_ij <- e_ij exp(-dt/tau_e) + a_plus [post]_i x_j - a_minus y_i [pre]_j
dw_ij/dt = eta * M(t) * e_ij
```

  `M(t)` 可为标量（全局神经调质）或 `(n_post,)` 向量（神经元特异教学信号）；`M = 0` 或 `None` 时权重不变。2025 年综述（arXiv:2504.05341）系统总结了从三因子局部规则到机器学习在线学习方法的谱系。
- **演示结果**（两个线索 A/B，输出脉冲在 10 ms 后发放，600 ms 后到达 +1/-1 教学信号，`tau_e=600 ms`、`eta=0.02`、10 次试验；图 `results/neuro/three_factor.png`）：
  - Δw_A = +0.0128，Δw_B = -0.0128；无教学信号对照组 Δw = [0, 0]；最大资格迹 ≈ 6.07e-3。
  - 单元测试进一步验证：延迟 590 ms 的奖励对权重的改变约为即时奖励的 0.445 倍（与 τ_e=600 ms 的衰减一致），负向教学信号降低权重。

### 2.6 稳态可塑性：突触缩放、归一化、内在可塑性与元可塑性

- **生物学背景**：Hebbian 可塑性是正反馈，需稳态机制防止失控。Turrigiano 等（1998, Nature 391:892）发现皮层神经元通过**乘性突触缩放**把整体兴奋性拉回目标水平且保留相对权重；BCM（1982）给出滑动阈值；Abraham & Bear（1996）提出元可塑性（可塑性自身的可塑性）；Triesch（2005, ICANN）提出基于梯度 / 信息论的内在可塑性；Hengen 等（2016, Cell 165:180）显示睡眠/觉醒调节神经元发放率稳态的实现。
- **代码**：
  - `SynapticScaling`：按 `r_i EMA（tau_rate）` 与 `r_target` 的误差乘性缩放整行权重：`w <- w (1 + dt/tau_scale * (r_target - r_i))`；
  - `SynapticNormalization`：每 `every_steps` 步把每行 L1/L2 范数重标定到 `target_norm`；
  - `IntrinsicPlasticity`：阈值偏移 `theta_i <- clip(theta_i + eta (r_i - r_target_i) dt, theta_min, theta_max)`，直接加在 `BiophysicalSNN` 的发放阈值上；`theta` 可为负（低输入时提高兴奋性）。
- **演示结果**（20 个泊松输入，8 Hz→30 Hz 两阶段各 20 s，目标发放率 5 Hz；`results/neuro/homeostasis.png`）：

| 条件 | 阶段 1 平均率 (Hz) | 阶段 2 平均率 (Hz) | 阶段 2 最后 5 s (Hz) | 终权重均值 / θ |
|---|---|---|---|---|
| control | 0.0 | 11.9 | 12.2 | 0.120 / — |
| 突触缩放 | 4.5 | 6.05 | 5.6 | 0.0927 / — |
| 内在可塑性 | 4.7 | 5.9 | 5.8 | 0.120 / +2.37 mV |
| 缩放 + 内在可塑性 | 4.95 | 5.5 | 4.8 | 0.1130 / +0.45 mV |

  对照在输入率切换后发放率从 0 跳到 ~12 Hz；两种稳态机制各自都能把发放率拉回 5 Hz 附近，联合使用兼顾权重与阈值调节。

### 2.7 生物物理构件（教程覆盖的基础机制）

`exp_biophys_dynamics` 演示 `BiophysicalSNN` 中与教程对应的动力学（图 `results/neuro/biophys_dynamics.png`，输入 100 Hz）：

- **绝对不应期**（`t_ref` = 0/2/5/10 ms）：发放率 100.0 / 100.0 / 75.0 / 50.0 Hz；`t_ref=5 ms` 时最小峰间隔 6 步（5 个后续步被阻塞）。
- **脉冲频率适应**（`sfa_inc` = 0/2/4/6 mV，`tau_sfa=100 ms`）：发放率 100.0 / 50.7 / 38.3 / 30.3 Hz。
- **短时突触可塑性**（Tsodyks–Markram）：配对脉冲比率 PPR（20 Hz 训练、不同 ISI，采用 control-run 相减去除第一个 EPSP 尾迹污染）——易化配置（`stp_u=0.1, tau_fac=100, tau_rec=50`）PPR ≈ 1.17（>1，易化），抑制配置（`stp_u=0.5, tau_fac=1, tau_rec=800`）PPR ≈ 0.26–0.42（<1，抑制），并随 ISI 增大回归 1。

---

## 3. 代码结构与 API 速查

### 3.1 `BiophysicalSNN`（`snn/biophys.py`）

```python
from snn import BiophysicalSNN, BioNeuronParams, BioSynapseParams, TripletSTDP

sim = BiophysicalSNN(
    n_pre=2, n_post=1,
    weights=np.array([[0.9, 0.5]]),
    neuron=BioNeuronParams(t_ref=2.0, sfa_inc=2.0),
    synapse=BioSynapseParams(stp_enabled=True),
    dt=1.0,
    plastic_rules=[TripletSTDP(w_bounds=(0.0, 1.0))],
    plastic_mask=np.array([[True, False]]),
    intrinsic_plasticity=None,
)
res = sim.run(
    pre_spikes,               # (T, n_pre) bool
    plateau=None,             # (T, n_post) bool，BTSP 用
    neuromodulator=None,      # 标量 / (T,) / (T, n_post)
    record_weights=True, record_voltage=False,
)
# res.time_ms, res.spike_raster, res.weight_history, res.voltage_history,
# res.final_weights, res.final_voltages, res.mean_firing_rate_hz
```

每个仿真步的顺序：神经元更新（电导电流、指数膜衰减、适应阈值 + 内在可塑性阈值、不应期、发放与重置）→ 突触更新（STP 状态、电导注入、指数衰减）→ 各 `PlasticityRule.step/apply` → `IntrinsicPlasticity.step` → 记录。

### 3.2 可塑性规则一览（`snn/plasticity.py`）

| 类 / 注册名 | 机制 | 依赖的 `StepContext` 信号 | 主要文献 |
|---|---|---|---|
| `PairwiseSTDP` / `pairwise_stdp` | 成对指数 STDP | pre/post 脉冲 | Bi & Poo 1998; Song et al. 2000 |
| `TripletSTDP` / `triplet_stdp` | 三脉冲 STDP | pre/post 脉冲 | Pfister & Gerstner 2006 |
| `CalciumPlasticity` / `calcium` | 钙控双稳可塑性 + 慢积分器 c* + 噪声 | pre/post、`weights` | Graupner & Brunel 2012; Luboeinski & Tetzlaff 2021; Chindemi et al. 2022 |
| `ThreeFactorRule` / `three_factor` | 资格迹 + 神经调质 | pre/post、`neuromodulator` | Frémaux & Gerstner 2016; Gerstner et al. 2018; Bellec et al. 2020 |
| `BTSPRule` / `btsp` | 平台电位触发的行为时间尺度翻转 | pre、`plateau`、`weights` | Bittner et al. 2017; Wu & Maass 2025 |
| `BurstDependentPlasticity` / `burst_dependent` | 爆发/孤立脉冲门控 | pre/post、`neuromodulator` | Payeur et al. 2021 |
| `SynapticScaling` / `synaptic_scaling` | 乘性突触缩放 | post、`weights` | Turrigiano et al. 1998 |
| `SynapticNormalization` / `synaptic_normalization` | L1/L2 行归一化 | `weights` | INCF 课程（突触归一化） |
| `IntrinsicPlasticity` | 阈值稳态（直接传给 `BiophysicalSNN`） | post（单独调用 `step`） | Triesch 2005 |

- 所有规则实现统一接口：`reset(n_post, n_pre)`、`step(ctx) -> dW | None`、`apply(weights, delta, plastic_mask=None)`（掩码与 `w_bounds` 裁剪）。
- 通过 `make_rule(name, **kwargs)` 按注册名构造；`PLASTICITY_REGISTRY` 列出全部可用名称。
- `run_protocol(rule, pre_times, post_times, t_max, dt=1.0, w0=0.5, plateau_times=None, neuromodulator=None)` 是单突触协议驱动器（返回完整权重轨迹），用于单元测试与配对/窗口扫描。
- 可复现性：带随机性的规则（`CalciumPlasticity(noise_sigma>0, seed=...)`、`BTSPRule(seed=...)`）使用 `np.random.default_rng(seed)`。

### 3.3 层级生物物理 SNN-DA（`benchmarks/models/snn_stdp.py`）

- `snn/simulator.py`（`VectorizedSNNSimulator`）与 `legacy/` 保持原样，逐比特等价测试不变；
- `benchmarks/` 中的 BPTT 模型作为工程上界对照保留；
- `benchmarks/` 中的 SNN 基准已升级为**层级生物物理 + 多巴胺 RPE 三因子学习**（SNN-DA，见 3.4 节），直接采用本文档的核心机制：
  * **两层电导型 LIF**：784→2000→256，`e_leak=-60`，`e_exc=0`，`e_inh=-80` mV，`tau_mem=20` ms，`v_reset=-70`，`v_thresh=-50`，3 ms 绝对不应期，精确指数欧拉积分以在强侧抑制下保持数值稳定；
  * **适应性阈值 SFA/ALIF**（每脉冲 +4 mV，`tau_sfa=100` ms，Bellec et al. 2020）；
  * **易化型 Tsodyks–Markram STP**（`U=0.15`，`tau_fac=680` ms，`tau_rec=200` ms；按输入共享突触前状态，Tsodyks & Markram 1997）；
  * **可塑 top-down 反馈**：L2（256）投影回 L1（2000），`feedback_gain=0.25`，Wfb 同样接受 triplet STDP；消融显示弱且可塑的反馈最佳，过强反馈（gain=4）会破坏 L1 选择性（3.4 节）；
  * **all-to-all triplet STDP**：W1/W2/Wfb 均由 Pfister & Gerstner 2006 的时间常数（`tau_+=16.8`、`tau_-=33.7`、`tau_x=101`、`tau_y=125` ms）驱动，系数按单遍泊松率编码输入重新标定为 `a2+=0.1`、`a3+=0.05`、`a2-=0.05`、`a3-=0.01`，并配合每列 L1 突触归一化（INCF 课程；Turrigiano 1998）与双层侧抑制电导（`inh_kick=0.12`/`inh_kick2=1.0`）；
  * **内在阈值可塑性 IP**（Triesch 2005）作为可选开关（`--ip`，默认关闭：在旧单层配置下 `r_target=2 Hz`、`eta=1e-3`、`tau_rate=2000` ms 会把发放率拉到 ~2 Hz/神经元并使精度下降约 1.2 pp，因此默认不启用）。
- 完整 Fashion-MNIST（60k 训练 / 10k 测试，seed=0）结果：SNN-DA 干净测试准确率 **78.97%**，噪声 σ=0.1/0.2/0.3/0.5 分别为 77.97%/76.58%/74.55%/68.66%，参数量 2,614,570（2,592,000 个 STDP 可塑突触 + 22,570 个 Q 决策突触），两阶段训练共 956 s（1 个 STDP epoch 141 s + 10 个 DA-RPE epoch 约 815 s）。
  与旧单层无监督 STDP + 逻辑回归读出基线（80.75%，1,588,010 参数，206 s；平均 354 spikes/img）相比，干净精度 −1.78 pp，但 σ=0.5 噪声准确率 +3.57 pp；原因是决策从「全批量凸优化线性读出」换成了「标量奖赏驱动的局部三因子 Hebbian」，而前向特征仍来自同一套 triplet-STDP 电路（STDP epoch 平均 L1 356 / L2 118 spikes/img，推理时 L2 85 spikes/img）。
  在冻结特征上拟合逻辑回归的上限为 79.75%（10k 训练 / 10k 测试，C=10），说明 10 个 Q 神经元（78.98%）已接近当前特征的线性可分上限，瓶颈在特征而非决策 epoch 数。详细对比见 `benchmarks/results/comparison.md`；
- 新的生物物理模块（`snn/biophys.py`、`snn/plasticity.py`）只依赖 NumPy，可在 CPU 上快速运行演示实验与测试，不依赖 PyTorch/GPU。

### 3.4 多巴胺 RPE 神经元、三因子 Hebbian 与层级反馈

**问题**：无监督 STDP 只能形成特征，分类仍需外部逻辑回归（显式损失 + 优化器）。能否让「优化目标」由神经回路自身涌现，使局部 Hebbian 学习能定向纠错？

**实现**：在 10 个线性 Q 神经元（输出层）旁引入多巴胺 RPE 神经元，用瞬时奖赏预测误差门控三因子 Hebbian 可塑性（Q-learning 的 delta 规则，Montague et al. 1996；Schultz et al. 1997）：

```text
E1_i = Σ_{s=t_i^{L1}}^{T-1} exp(-(s - t_i^{L1}) dt / tau_elig)     （L1 首脉冲资格迹，tau_elig = 66.7 ms）
x = normalize( concat( normalize(E1), 0.25 * normalize(E2) ) )       （每层先按行 L2 归一化，再整体 L2 归一化）

Q_a = w_a · x + b_a                        （a = 0..9，决策层 10 个 Q 神经元）
π = softmax(Q / temp),  temp = 0.5         （训练时按 π 采样动作，评估取 argmax）
r = +1 if a == y else -1                  （环境标签只用于给出标量奖赏）
RPE δ = clip(r - Q_a, -5, 5)               （多巴胺 RPE 神经元：奖赏预测误差）
DA rate = max(0, 5 Hz + 20 Hz * δ)         （5 Hz 紧张性基线 + 相位性放电）
Δw_a = η_DA * δ * x,   Δb_a = η_DA * δ     （η_DA = 5；只更新被选动作 a 对应的突触列）
```

- 资格迹 `E(t_first)` 是 trial 内从首脉冲到试次结束的积分衰减项；对两层分别做 L2 归一化使 L1（2000）与 L2（256）尺度可比，L2 权重 0.25 在离线对照中几乎无损且提供互补信息。
- **没有显式 loss、梯度、反向传播或优化器**：δ 本身就是多巴胺神经元的放电率，三因子 Hebbian 的第三因子只作用于被选动作的 Q 突触列；正 RPE 增强该动作，负 RPE 抑制该动作，从而完成定向纠错。
- **两阶段生物协议**：Phase 1（1 个 epoch，`y=None, stdp=True`）用无监督 triplet STDP 巩固特征；Phase 2（10 个 epoch，`stdp=False`）冻结 W1/W2/Wfb，仅用 DA-RPE 更新 W3/b3。同时更新时特征持续漂移导致决策无法收敛（batch_acc 停在 ~0.10），冻结后正常学习——类似「发育期可塑性巩固 → 成熟期神经调制决策」。
- **在线学习曲线**（全量 60k，10 个 DA epoch 的测试准确率）：66.45 → 74.92 → 76.36 → 76.90 → 77.62 → 78.51 → 77.65 → 78.02 → 78.94 → 78.97%；batch_acc 34.4%→57.0%，奖赏均值 −0.31→+0.14，Q_chosen 均值 −0.31→+0.14，RPE 均值≈0，DA 神经元平均发放率≈7.8 Hz。
- **消融**（8192 训练 / 1000 测试，1 个 STDP epoch，固定特征上离线 DA-Q 30 个 epoch；1000 测试样本抽样噪声约 ±1.3 pp）：

| 配置 | L1 读出 | L1+L2 读出 |
|---|---|---|
| 无 feedback | 75.7% | — |
| feedback gain=4.0（强） | 74.8% | 75.1% |
| feedback gain=1.0 | 76.3% | 76.1% |
| feedback gain=0.25（默认） | 77.4% | **78.3%** |
| feedback gain=0.25，冻结反馈可塑性 | 74.7% | 74.5% |
| feedback gain=0.5 / 0.1（仅 L1） | 75.0% / 75.5% | — |

  结论：弱且可塑的 top-down 反馈（gain=0.25）最好，L2 读出再带来约 +0.9 pp；强反馈破坏 L1 特征选择性，冻结反馈可塑性后增益消失。默认配置因此为 `feedback_gain=0.25, feedback_plastic=True, rpe_feature_layers="l1_l2", rpe_l2_weight=0.25`。
- **测试**：`tests/test_snn_stdp_da.py`（5 个用例）验证 STDP 阶段只更新局部突触、feedback 投影存在且可塑、资格迹覆盖两层并归一化、DA-RPE 只按符号更新被选动作列、冻结 STDP 阶段不改变 W1/W2/Wfb。
- **局限**：当前是「无监督特征巩固 + 冻结特征上的 DA-RPE 决策」两阶段而非全在线联合学习；DA-RPE 是单步 bandit 式 Q 学习（没有跨时间 TD bootstrapping 与 actor-critic 基线）；探索执行的动作准确率（57%）低于 greedy 评估（79%）；干净精度受限于特征本身（线性上限约 79.75%）。

---

## 4. 演示实验、结果文件与复现

```powershell
# 运行全部 7 个演示实验（约 14 秒），输出到 results/neuro/
python -m snn.neuro_experiments
python -m snn.neuro_experiments --only triplet calcium btsp
python -m snn.neuro_experiments --out results/neuro

# 只跑新模块的单元测试（20 个用例，约 3 秒）
pytest tests/test_neuro_plasticity.py -q
```

| 实验键 | 图 | 内容 |
|---|---|---|
| `triplet` | `results/neuro/triplet_vs_pairwise.png` | 成对 vs triplet STDP 的配对频率依赖与 Sjöström 2001 数据 |
| `calcium` | `results/neuro/calcium_bcm.png` | 钙基 BCM 曲线、钙瞬态与阈值、慢钙积分器 c* |
| `btsp` | `results/neuro/btsp.png` | 单平台电位时间窗扫描、单次诱导位置野 |
| `three_factor` | `results/neuro/three_factor.png` | 资格迹 + 延迟奖励的在线两线索学习 |
| `burst_dependent` | `results/neuro/burst_dependent.png` | 爆发/孤立脉冲切换与 P̄ 自适应门控 |
| `biophys_dynamics` | `results/neuro/biophys_dynamics.png` | 不应期、SFA、短时易化/抑制 PPR |
| `homeostasis` | `results/neuro/homeostasis.png` | 突触缩放与内在可塑性对两阶段输入切换的稳态调节 |

每个实验的数值结果写入 `results/neuro/summary.json`（UTF-8 无 BOM，`indent=2`），可单独通过 `--only` 重跑合并。

---

## 5. 「物理仿真 SNN」与「人造 BPTT」的定位差异

| 维度 | 本模块（生物物理/局部可塑性） | BPTT-SNN（`benchmarks/`） |
|---|---|---|
| 学习信号 | 局部：pre/post 迹、钙浓度、平台电位、神经调质、发放率 | 全局损失经时间展开的反向传播 + 替代梯度 |
| 时间性 | 在线、因果，支持毫秒到秒级延迟（资格迹/钙积分器/BTSP） | 需固定步数展开（T=25），依赖全局时间回溯 |
| 神经科学依据 | Triplet STDP、钙控可塑性、BTSP、BDSP、三因子、稳态等有实验文献支撑 | 替代梯度是数学近似，不对应真实突触机制 |
| 功能/精度 | 适合机制验证、可解释性与在线学习；层级 SNN-DA 以纯局部规则达到 78.97%（仍低于监督上界，高噪声 σ=0.5 下 68.66% 优于 Attention 的 57.94%） | 适合精度优先的工程任务，Fashion-MNIST ~90% |
| 可扩展性 | 规则插件化、显式权重边界/掩码、CPU 可跑 | 依赖 GPU/PyTorch，训练成本更高 |

两者不是互斥：可以用本模块的局部规则生成可解释的权重/特征，再与 BPTT 上界对比；本仓库的 SNN-DA 已按「局部三因子 + 任务奖励信号」路线实现——多巴胺 RPE 神经元把环境标量奖赏转换为三因子可塑性信号，在无反向传播、无显式损失与优化器的情况下完成决策学习（3.4 节），也是 e-prop / 三因子学习谱系的简化实现。

---

## 6. 已知限制与可继续扩展的方向

1. **网络拓扑**：`BiophysicalSNN` 目前是稠密前馈（`n_pre → n_post`），抑制性输入通过负权重实现；尚未实现循环连接、独立抑制性群体、层间结构与脉冲延迟。可在此基础上扩展稀疏连接与 recurrent mask。
2. **树突与平台电位生成**：BTSP 的 `plateau` 是外部给定事件；未模拟多室树突与电压门控钙通道产生平台电位的动力学（可用简化双室模型或 Ca 动力学替换）。
3. **抑制性可塑性**：尚未实现 Vogels 等（2011）的抑制性 STDP；当前规则只作用于兴奋性权重或整行权重。
4. **参数标定**：钙/BDSP/triplet 默认参数直接取自文献中的离体或特定皮层拟合，未在任务上重新优化（本仓库已按单遍泊松输入对基准中使用的 triplet 系数做比例缩放，见 3.3）；慢钙积分器的阈值需按 `c*` 单位重标定（演示已给出示例值）。
5. **结构可塑性**：未包含突触生成/修剪、元可塑性（可塑性速率的自适应）与睡眠/觉醒稳态切换。
6. **数值细节**：`dt=1 ms` 下指数欧拉稳定；更细时间尺度的钙/平台电位建模可改用自适应步长或指数积分器。

---

## 7. 参考文献

1. Kleberg, F. I. & Triesch, J. *Computational Modeling of Neuronal Plasticity*, INCF Training Space course. <https://training.incf.org/course/computational-modeling-neuronal-plasticity>
2. Bi, G. Q. & Poo, M. M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. *J. Neurosci.* 18(24):10464–10472.
3. Song, S., Miller, K. D. & Abbott, L. F. (2000). Competitive Hebbian learning through spike-timing-dependent synaptic plasticity. *Nat. Neurosci.* 3:919–926.
4. Sjöström, P. J., Turrigiano, G. G. & Nelson, S. B. (2001). Rate, timing, and cooperativity jointly determine cortical synaptic plasticity. *Neuron* 32:1149–1164. DOI: 10.1016/S0896-6273(01)00542-6.
5. Pfister, J.-P. & Gerstner, W. (2006). Triplets of spikes in a model of spike timing-dependent plasticity. *J. Neurosci.* 26(38):9673–9682. DOI: 10.1523/JNEUROSCI.1425-06.2006; PMC6674434.
6. Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex. *J. Neurosci.* 2(1):32–48.
7. Graupner, M. & Brunel, N. (2012). Calcium-based plasticity model explains sensitivity of synaptic changes to spike pattern, rate, and dendritic location. *PNAS* 109(10):3991–3996. DOI: 10.1073/pnas.1115569109.
8. Luboeinski, J. & Tetzlaff, C. (2021). Memory consolidation and improvement by synaptic tagging and capture in recurrent neural networks. *Commun. Biol.* 4:275. DOI: 10.1038/s42003-021-01778-y; PMC7977149.
9. Chindemi, G. et al. (2022). A calcium-based plasticity model for predicting long-term potentiation and depression in the neocortex. *Nat. Commun.* 13:3038. DOI: 10.1038/s41467-022-30214-w.
10. Bittner, K. C., Milstein, A. D., Grienberger, C., Romani, S. & Magee, J. C. (2017). Behavioral time scale synaptic plasticity underlies CA1 place fields. *Science* 357(6355):1033–1036. DOI: 10.1126/science.aan3846.
11. Milstein, A. D., Li, Y., Bittner, K. C., Grienberger, C., Soltesz, I., Magee, J. C. & Romani, S. (2021). Bidirectional synaptic plasticity rapidly modifies hippocampal representations. *eLife* 10:e73046. DOI: 10.7554/eLife.73046.
12. Jain, A. et al. (2024). Dendritic, delayed, stochastic CaMKII activation in behavioural time scale plasticity. *Nature* 635:151–159. DOI: 10.1038/s41586-024-08021-8.
13. Wu, Y. & Maass, W. (2025). A simple model for behavioral time scale synaptic plasticity (BTSP) provides content addressable memory with binary synapses and one-shot learning. *Nat. Commun.* 16:342. DOI: 10.1038/s41467-024-55563-6.
14. Madar, A. D., Jiang, A. & Sheffield, M. E. J. (2025). Synaptic plasticity rules driving representational shifting in the hippocampus. *Nat. Neurosci.* DOI: 10.1038/s41593-025-01894-6.
15. Magee, J. C. (2026). Behavioral timescale synaptic plasticity: properties, elements and functions. *Nat. Neurosci.* 29:520–534.
16. Payeur, A., Guerguiev, J., Zenke, F., Richards, B. A. & Naud, R. (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. *Nat. Neurosci.* 24:1010–1019. DOI: 10.1038/s41593-021-00857-x.
17. Frémaux, N. & Gerstner, W. (2016). Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules. *Front. Neural Circuits* 9:85. DOI: 10.3389/fncir.2015.00085.
18. Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D. & Brea, J. (2018). Eligibility traces and plasticity on behavioral time scales: experimental support of neoHebbian three-factor learning rules. *Front. Neural Circuits* 12:53.
19. Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R. & Maass, W. (2020). A solution to the learning dilemma for recurrent networks of spiking neurons. *Nat. Commun.* 11:2318.
20. Three-Factor Learning in Spiking Neural Networks: An Overview of Methods and Trends from a Machine Learning Perspective. arXiv:2504.05341 (2025).
21. Tsodyks, M. & Markram, H. (1997). The neural code between neocortical pyramidal neurons depends on neurotransmitter release probability. *PNAS* 94:719–723; Tsodyks, M., Pawelzik, K. & Markram, H. (1998). *Neural Comput.* 10:821–835.
22. Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C. & Nelson, S. B. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature* 391:892–896.
23. Triesch, J. (2005). A gradient rule for the plasticity of a neuron's intrinsic excitability. *ICANN 2005* (LNCS 3696), 65–70.
24. Abraham, W. C. & Bear, M. F. (1996). Metaplasticity: the plasticity of synaptic plasticity. *Trends Neurosci.* 19:126–130.
25. Hengen, K. B., Torrado Pacheco, A., McGregor, J. N., Van Hooser, S. D. & Turrigiano, G. G. (2016). Neuronal firing rate homeostasis is inhibited by sleep and promoted by wake. *Cell* 165:180–191. DOI: 10.1016/j.cell.2016.01.046.
26. Vogels, T. P., Sprekeler, H., Zenke, F., Clopath, C. & Gerstner, W. (2011). Inhibitory plasticity balances excitation and inhibition in sensory pathways and memory networks. *Science* 334:1569–1573.
27. Montague, P. R., Dayan, P. & Sejnowski, T. J. (1996). A framework for mesencephalic dopamine systems based on predictive Hebbian learning. *J. Neurosci.* 16(5):1936–1947.
28. Schultz, W., Dayan, P. & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science* 275(5306):1593–1599.
29. Frémaux, N., Sprekeler, H. & Gerstner, W. (2013). Reinforcement learning using a continuous time actor-critic framework with spiking neurons. *PLoS Comput. Biol.* 9(4):e1003024.
30. Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
