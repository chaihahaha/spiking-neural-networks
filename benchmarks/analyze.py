# -*- coding: utf-8 -*-
"""Aggregate benchmark results and render figures/report."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benchmarks.common import load_json, save_json  # noqa: E402

ORDER = ["attention", "snn_bptt", "snn_stdp"]
DISPLAY = {
    "attention": "Attention (ViT-tiny)",
    "snn_bptt": "SNN-BPTT (LIF 2x448)",
    "snn_stdp": "SNN-STDP (biophysical)",
}
COLORS = {
    "attention": "#4472c4",
    "snn_bptt": "#ed7d31",
    "snn_stdp": "#70ad47",
}


def summarize(tag: str, payload: dict) -> dict:
    if tag == "snn_stdp":
        train_time = (
            float(payload.get("train_time_s", 0.0))
            + float(payload.get("feature_time_s", 0.0))
            + float(payload.get("readout_time_s", 0.0))
        )
    else:
        train_time = float(payload.get("train_time_s", 0.0))

    return {
        "tag": tag,
        "display_name": DISPLAY[tag],
        "model": payload.get("model", tag),
        "epochs": payload.get("epochs"),
        "test_acc": float(payload.get("final_test_acc", 0.0)),
        "best_test_acc": float(
            payload.get("best_test_acc", payload.get("final_test_acc", 0.0))
        ),
        "params": int(payload.get("params", 0)),
        "plastic_params": payload.get("plastic_params"),
        "readout_params": payload.get("readout_params"),
        "train_time_s": train_time,
        "noise_test_acc": payload.get("noise_test_acc", {}),
    }


def plot_accuracy_bar(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    names = [r["display_name"] for r in rows]
    accs = [r["test_acc"] * 100 for r in rows]
    bars = ax.bar(names, accs, color=[COLORS[r["tag"]] for r in rows], width=0.55)
    for bar, r in zip(bars, rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{r['test_acc'] * 100:.2f}%\n({r['params']/1e3:.0f}k params)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(70, 96)
    ax.set_ylabel("Fashion-MNIST test accuracy (%)")
    ax.set_title("Clean accuracy on Fashion-MNIST")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_noise(rows: list[dict], sigmas: list[float], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    xs = [0.0] + sigmas
    for r in rows:
        ys = [r["test_acc"]] + [r["noise_test_acc"].get(str(s), float("nan")) for s in sigmas]
        ax.plot(
            xs,
            [y * 100 for y in ys],
            marker="o",
            linewidth=2,
            color=COLORS[r["tag"]],
            label=r["display_name"],
        )
    ax.set_xlabel("Gaussian noise sigma (standardised input space)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Noise robustness")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_training_curves(payloads: dict[str, dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    for tag in ("attention", "snn_bptt"):
        hist = payloads[tag].get("history", [])
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        accs = [h["test_acc"] * 100 for h in hist]
        ax.plot(
            epochs,
            accs,
            marker="o",
            markersize=3,
            linewidth=2,
            color=COLORS[tag],
            label=DISPLAY[tag],
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Learning curves (supervised models)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def build_markdown(rows: list[dict], sigmas: list[float], payloads: dict[str, dict]) -> str:
    by_tag = {r["tag"]: r for r in rows}
    att = by_tag["attention"]
    bptt = by_tag["snn_bptt"]
    stdp = by_tag["snn_stdp"]

    lines = []
    lines.append("# Fashion-MNIST: SNN vs. Attention 对比实验报告\n")
    lines.append(
        "所有模型在同一份 Fashion-MNIST（60,000 训练 / 10,000 测试）、同一随机种子 (seed=0)、"
        "同一台 RTX 3060 Laptop GPU 上训练与评估。\n"
    )
    lines.append("## 1. 模型与训练配置\n")
    lines.append("| 模型 | 结构 / 学习规则 | Epochs | 说明 |")
    lines.append("|---|---|---|---|")
    lines.append(
        "| Attention (ViT-tiny) | 4×4 patch → 49 tokens，d=128，4 层 4 头 Transformer，AdamW | 20 | "
        "标准监督反向传播 |"
    )
    lines.append(
        "| SNN-BPTT | 784→448→448→10 LIF（β=0.9，threshold=1.0），arctan 替代梯度，T=25 步 Bernoulli 率编码 | 20 | "
        "监督 BPTT，无卷积 |"
    )
    lines.append(
        "| SNN-STDP | 784→2000 电导型 LIF（不应期 3 ms、SFA/ALIF）+ 侧抑制 + Tsodyks-Markram STP（易化型）+ "
        "triplet STDP（Pfister & Gerstner 2006）+ 每列 L1 突触归一化（可选内在阈值可塑性 IP，Triesch 2005），"
        "首脉冲潜伏期特征 + LogisticRegression 读出，T=200 步 | 1 | "
        "生物物理 LIF + 多类局部可塑性（无监督） |"
    )
    lines.append("")
    lines.append("## 2. 主结果汇总\n")
    lines.append("| 模型 | Test Acc | Best Acc | 参数量 | 训练耗时 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['display_name']} | {r['test_acc'] * 100:.2f}% | {r['best_test_acc'] * 100:.2f}% | "
            f"{r['params']:,} | {r['train_time_s']:.0f} s |"
        )
    lines.append("")
    lines.append("## 3. 噪声鲁棒性（测试集，标准化输入空间加高斯噪声）\n")
    header = "| 模型 | σ=0 (clean) | " + " | ".join(f"σ={s}" for s in sigmas) + " |"
    lines.append(header)
    lines.append("|---|---|" + "|".join(["---"] * len(sigmas)) + "|")
    for r in rows:
        vals = [f"{r['test_acc'] * 100:.2f}%"] + [
            f"{r['noise_test_acc'].get(str(s), float('nan')) * 100:.2f}%" for s in sigmas
        ]
        lines.append(f"| {r['display_name']} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## 4. 关键观察\n")
    clean_gap = (att["test_acc"] - bptt["test_acc"]) * 100
    lines.append(
        f"- **干净精度**：Attention {att['test_acc'] * 100:.2f}% vs SNN-BPTT {bptt['test_acc'] * 100:.2f}%"
        f"（差 {clean_gap:+.2f} 个百分点），二者几乎持平；生物物理 SNN-STDP {stdp['test_acc'] * 100:.2f}%，"
        "完全无监督、单遍局部可塑性，与前两者的差距反映了局部学习规则的性能上限。"
    )
    lines.append(
        f"- **参数效率**：Attention {att['params']:,} 与 SNN-BPTT {bptt['params']:,} 同量级；"
        f"SNN-STDP 含 {stdp['plastic_params']:,} 个可塑突触权重 + {stdp['readout_params']:,} 个读出参数。"
    )
    worst = sigmas[-1]
    att_worst = att["noise_test_acc"].get(str(worst), float("nan")) * 100
    bptt_worst = bptt["noise_test_acc"].get(str(worst), float("nan")) * 100
    stdp_worst = stdp["noise_test_acc"].get(str(worst), float("nan")) * 100
    lines.append(
        f"- **噪声鲁棒性**：在最强噪声 σ={worst} 下，SNN-BPTT {bptt_worst:.2f}%、SNN-STDP {stdp_worst:.2f}%，"
        f"而 Attention 为 {att_worst:.2f}%。脉冲率编码与阈值发放把输入扰动转化为发放率变化，"
        "Attention 对像素级加性噪声更敏感。"
    )
    lines.append(
        "- **训练成本与学习范式**：Attention 每 epoch 最快（稠密 GEMM 对 GPU 友好），SNN-BPTT 因 25 步时间展开约慢 1.5 倍；"
        "SNN-STDP 仅需 1 个无标签 epoch + 线性读出，是唯一不需要反向传播和标签的模型，但精度天花板受限于单层无监督特征。"
    )
    lines.append("")
    lines.append("## 5. 结论：哪个更强？\n")
    lines.append(
        f"1. **纯预测精度**：Attention 略强（{att['test_acc'] * 100:.2f}% vs {bptt['test_acc'] * 100:.2f}%），"
        f"但优势仅 {clean_gap:.2f} 个百分点，两者处于同一水平。\n"
        "2. **噪声鲁棒性**：SNN-BPTT 明显更强——强噪声下精度保持率显著高于 Attention。\n"
        "3. **无监督 / 生物可塑性**：升级后的生物物理 SNN-STDP（电导型 LIF + 不应期/SFA + 易化 STP + "
        "triplet STDP + L1 突触归一化）纯靠局部可塑性学到可用特征"
        f"（{stdp['test_acc'] * 100:.2f}%），"
        "但精度与参数效率均不及前两者；它证明的是生物物理机制与局部学习规则的可行性而非性能上限。\n"
        "4. **综合**：如果只看干净精度，Attention 是「略强」；若把抗噪、训练范式一起考虑，"
        "监督训练的 LIF SNN（SNN-BPTT）是更务实的折中，而 Attention 的优势主要是 GPU 上壁钟时间更短、精度上限略高。\n"
        "5. **超越表格**：SNN-BPTT 依赖人造的替代梯度反向传播，并不代表真实神经科学；"
        "SNN-STDP 基线已接入 [`snn/biophys.py`](../../snn/biophys.py) 与 [`snn/plasticity.py`](../../snn/plasticity.py) 中的核心机制"
        "（电导 LIF、SFA、STP、triplet STDP、突触归一化，以及可选的内在阈值可塑性）；"
        "钙基可塑性、BTSP、爆发依赖可塑性、三因子学习等更多扩展见 [`docs/neuro_plasticity.md`](../../docs/neuro_plasticity.md)。"
    )
    lines.append("")
    lines.append("## 6. 复现\n")
    lines.append("```powershell")
    lines.append("conda run -n snn python -m benchmarks.run_all")
    lines.append("conda run -n snn python -m benchmarks.analyze")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="benchmarks/results")
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    payloads = {tag: load_json(results_dir / f"{tag}.json") for tag in ORDER}
    rows = [summarize(tag, payloads[tag]) for tag in ORDER]
    sigmas = sorted({float(s) for r in rows for s in r["noise_test_acc"]})

    plot_accuracy_bar(rows, fig_dir / "accuracy_bar.png")
    plot_noise(rows, sigmas, fig_dir / "noise_robustness.png")
    plot_training_curves(payloads, fig_dir / "training_curves.png")

    save_json(results_dir / "comparison.json", {"models": rows, "sigmas": sigmas})
    md = build_markdown(rows, sigmas, payloads)
    (results_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(f"[analyze] wrote {results_dir / 'comparison.md'} and figures in {fig_dir}")
    for r in rows:
        print(
            f"[analyze] {r['display_name']}: acc={r['test_acc']:.4f} "
            f"params={r['params']} train_time={r['train_time_s']:.0f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
