"""
Comprehensive Experimental Suite for Bayesian Deep Learning (CNTT007 - EPU Master's Report).

Runs 4 core experimental scenarios + Domain Energy Load Case Study + Ablation Study:
  - Scenario 1: 1D Nonlinear Heteroscedastic Regression with In-between Gap & OOD Extrapolation
  - Scenario 2: 2D Nonlinear Classification (Two Moons) & Out-of-Distribution (OOD) Detection
  - Scenario 3A: UCI Optical Digits (10-class) Calibration & Robustness under Covariate Shift
  - Scenario 3B: UCI Breast Cancer Wisconsin Medical Diagnosis - Calibration & Selective Prediction
  - Scenario 3C: Probabilistic Electric Load Forecasting under Extreme Heatwave Shift (EPU Domain)
  - Scenario 4: Bayesian Active Learning (BALD vs Predictive Entropy vs Random Acquisition)
  - Ablation: MC Samples T, KL Beta (Cold Posterior), Ensemble Size M, Dropout Rate p

Outputs:
  - experiments/results/benchmark_results.json
  - report/figures/fig*.png (300 DPI, NO titles inside any image!)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.datasets import make_moons, load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

from bdl_models import (
    StandardNeuralNet,
    BayesByBackpropNet,
    LastLayerLaplaceNet,
    DeepEnsembleNet,
    expected_calibration_error,
    brier_score_multiclass,
    classification_nll,
    gaussian_nll,
    regression_coverage_metrics,
    selective_prediction_curve,
    predictive_entropy,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "report" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic publication styling (Times New Roman / Serif, high-contrast colors + distinct line styles)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

METHOD_STYLES = {
    "Deterministic MLP": {"color": "#1f2937", "ls": "--", "marker": "s"},
    "MC Dropout": {"color": "#2563eb", "ls": "-.", "marker": "^"},
    "Bayes by Backprop": {"color": "#059669", "ls": "-", "marker": "o"},
    "Laplace Approx.": {"color": "#d97706", "ls": ":", "marker": "D"},
    "Deep Ensembles": {"color": "#dc2626", "ls": "-", "marker": "v"},
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [FIG] Saved {out_path.name}")


# ===========================================================================
# Conceptual & Architecture Figures (Chapters 1, 2, 3) - NO titles inside images
# ===========================================================================

def generate_conceptual_figures() -> None:
    print("Generating conceptual & architectural figures (Chapters 1-3)...")

    # --- Fig 1.1: Aleatoric vs Epistemic Uncertainty Taxonomy ---
    rng = np.random.default_rng(7)
    x_grid = np.linspace(-3.5, 3.5, 300)
    y_true = np.sin(1.4 * x_grid) + 0.25 * np.cos(2.6 * x_grid)
    x_left = rng.uniform(-2.6, -0.5, 45)
    x_right = rng.uniform(0.8, 2.6, 55)
    x_obs = np.concatenate([x_left, x_right])
    noise_std = np.where(x_obs < 0, 0.09, 0.35)
    y_obs = np.sin(1.4 * x_obs) + 0.25 * np.cos(2.6 * x_obs) + rng.normal(0, noise_std)

    aleatoric = 0.09 + 0.26 / (1.0 + np.exp(-3.0 * (x_grid - 0.2)))
    epistemic = (
        0.05
        + 0.42 * np.exp(-((x_grid - 0.15) / 0.55) ** 2)
        + 0.45 * np.maximum(0.0, np.abs(x_grid) - 2.45) ** 1.3
    )
    total = np.sqrt(aleatoric ** 2 + epistemic ** 2)

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.axvspan(-0.5, 0.8, color="#fef3c7", alpha=0.55, label="Vùng thiếu dữ liệu (Epistemic cao)")
    ax.axvspan(-3.5, -2.6, color="#fee2e2", alpha=0.45, label="Vùng ngoại suy OOD (Epistemic rất cao)")
    ax.axvspan(2.6, 3.5, color="#fee2e2", alpha=0.45)
    ax.fill_between(x_grid, y_true - 2 * total, y_true + 2 * total, color="#93c5fd", alpha=0.35, label="Tổng độ bất định (±2σ_total)")
    ax.fill_between(x_grid, y_true - 2 * aleatoric, y_true + 2 * aleatoric, color="#3b82f6", alpha=0.35, label="Bất định Aleatoric (±2σ_a)")
    ax.plot(x_grid, y_true, color="#111827", lw=1.8, label="Hàm mục tiêu f(x)")
    ax.scatter(x_obs, y_obs, s=22, color="#111827", edgecolors="white", linewidth=0.4, zorder=5, label="Dữ liệu quan sát D")
    ax.annotate("Nhiễu thấp\n(σ_a nhỏ)", xy=(-1.7, -0.5), xytext=(-2.45, -1.65),
                arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8.8)
    ax.annotate("Nhiễu dị phương sai cao\n(σ_a lớn)", xy=(1.8, 0.7), xytext=(1.1, 1.55),
                arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8.8)
    ax.set_xlabel("Biến đầu vào x")
    ax.set_ylabel("Giá trị đầu ra y")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-2.1, 2.2)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=8)
    save_fig(fig, "fig1_1_uncertainty_taxonomy.png")

    # --- Fig 2.1: Variational Inference & KL Divergence Geometry ---
    w = np.linspace(-4.5, 5.5, 400)
    # True bimodal posterior
    p_true = 0.58 * np.exp(-0.5 * ((w - 0.8) / 0.75) ** 2) / (0.75 * np.sqrt(2 * np.pi)) + \
             0.42 * np.exp(-0.5 * ((w - 2.9) / 0.65) ** 2) / (0.65 * np.sqrt(2 * np.pi))
    # Mode-seeking VI (reverse KL: KL(q||p))
    q_vi = np.exp(-0.5 * ((w - 0.85) / 0.72) ** 2) / (0.72 * np.sqrt(2 * np.pi))
    # Laplace approximation at MAP mode
    q_lap = np.exp(-0.5 * ((w - 0.80) / 0.62) ** 2) / (0.62 * np.sqrt(2 * np.pi))
    # Prior N(0, 1.8^2)
    prior = np.exp(-0.5 * (w / 1.8) ** 2) / (1.8 * np.sqrt(2 * np.pi))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    ax1.plot(w, p_true, color="#111827", lw=2.0, label="Hậu nghiệm thật p(θ|D)")
    ax1.plot(w, q_vi, color="#059669", lw=1.7, ls="--", label="Xấp xỉ biến phân q_φ(θ)")
    ax1.plot(w, q_lap, color="#d97706", lw=1.6, ls=":", label="Xấp xỉ Laplace N(θ_MAP, H⁻¹)")
    ax1.plot(w, prior, color="#6b7280", lw=1.2, ls="-.", label="Tiên nghiệm p(θ)")
    ax1.axvline(0.80, color="#dc2626", lw=1.1, ls="--", alpha=0.8, label="Ước lượng điểm θ_MAP")
    ax1.set_xlabel("Không gian tham số θ")
    ax1.set_ylabel("Mật độ xác suất")
    ax1.text(0.03, 0.93, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (b): ELBO Decomposition bar/curve over iterations
    iters = np.arange(1, 101)
    log_evidence = np.full_like(iters, -1.2, dtype=float)
    elbo = -3.8 + 2.45 * (1.0 - np.exp(-iters / 22.0))
    kl_gap = log_evidence - elbo
    ax2.plot(iters, log_evidence, color="#111827", lw=1.8, ls="--", label="Log-bằng chứng log p(D)")
    ax2.plot(iters, elbo, color="#2563eb", lw=2.0, label="Cận dưới biến phân ELBO(φ)")
    ax2.fill_between(iters, elbo, log_evidence, color="#93c5fd", alpha=0.35, label="Khoảng cách KL(q_φ(θ) || p(θ|D))")
    ax2.set_xlabel("Vòng lặp tối ưu hóa biến phân")
    ax2.set_ylabel("Giá trị hàm mục tiêu")
    ax2.text(0.03, 0.93, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig2_1_variational_vi_elbo.png")

    # --- Fig 2.2: Reparameterization Trick & Local Reparameterization ---
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def draw_box(x, y, w, h, text, ls="-", lw=1.2, fc="white", ec="#111827", fs=9):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                      linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111827")

    def draw_circle(x, y, r, text, fc="white", ec="#111827", ls="-", fs=9):
        circ = patches.Circle((x, y), r, linewidth=1.2, linestyle=ls, edgecolor=ec, facecolor=fc)
        ax.add_patch(circ)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#111827")

    # Top row: Non-reparameterized (blocked gradient)
    ax.text(0.2, 4.35, "(a) Lấy mẫu trực tiếp (không lan truyền ngược qua nút ngẫu nhiên)", fontsize=9.2, fontweight="bold")
    draw_box(0.4, 3.3, 1.8, 0.7, "Tham số φ\n(μ, ρ)")
    draw_circle(4.1, 3.65, 0.48, "w ~ q_φ", ls="--", fc="#f3f4f6")
    draw_box(6.4, 3.3, 2.6, 0.7, "Hàm mất mát\nL(w; D)")
    ax.annotate("", xy=(3.58, 3.65), xytext=(2.28, 3.65), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(6.32, 3.65), xytext=(4.62, 3.65), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(2.4, 3.25), xytext=(6.2, 3.25),
                arrowprops=dict(arrowstyle="->", lw=1.1, ls="--", color="#dc2626"))
    ax.text(4.3, 2.95, "✗ Đạo hàm bị chặn tại nút ngẫu nhiên", ha="center", fontsize=8.3, color="#dc2626")

    # Bottom row: Reparameterization Trick
    ax.text(0.2, 2.35, "(b) Thủ thuật tái tham số hóa (Reparameterization Trick: w = μ + softplus(ρ) ⊙ ε)", fontsize=9.2, fontweight="bold")
    draw_box(0.4, 1.15, 1.8, 0.75, "Tham số φ\n(μ, ρ)")
    draw_circle(4.1, 0.45, 0.42, "ε ~ N(0,I)", ls="--", fc="#f3f4f6", fs=8.3)
    draw_box(3.0, 1.15, 2.2, 0.75, "Biến đổi tất định\nw = μ + σ ⊙ ε")
    draw_box(6.4, 1.15, 2.6, 0.75, "Hàm mất mát\nELBO(μ, ρ, ε)")
    ax.annotate("", xy=(2.92, 1.52), xytext=(2.28, 1.52), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(4.1, 1.07), xytext=(4.1, 0.90), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(6.32, 1.52), xytext=(5.28, 1.52), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(2.35, 2.02), xytext=(6.25, 2.02),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#059669"))
    ax.text(4.3, 2.13, "✓ Lan truyền ngược trực tiếp ∂L/∂μ, ∂L/∂ρ", ha="center", fontsize=8.3, color="#059669")
    save_fig(fig, "fig2_2_reparam_trick.png")

    # --- Fig 2.3: Comparison Schematic of 5 BDL Paradigms ---
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    cols = [
        ("Deterministic\nMLP (MAP)", "Điểm duy nhất\nθ_MAP", "1 lần suy luận\nKhông có σ_e", "#e5e7eb"),
        ("MC Dropout\n(Gal, 2016)", "Mặt nạ Bernoulli\nW_l·diag(z_l)", "T lần truyền xuôi\nXấp xỉ VI", "#dbeafe"),
        ("Bayes by Backprop\n(Blundell, 2015)", "Phân phối trọng số\nN(μ_ij, σ_ij²)", "Tối ưu ELBO\nLRT + KL", "#d1fae5"),
        ("Laplace Approx.\n(MacKay/Daxberger)", "Hậu nghiệm cục bộ\nN(θ_MAP, H⁻¹)", "GGN Hessian\nHậu xử lý nhanh", "#fef3c7"),
        ("Deep Ensembles\n(Lakshminarayanan)", "M mô hình độc lập\n{θ_1, ..., θ_M}", "Đa cực trị\nHiệu chuẩn mạnh", "#fee2e2"),
    ]
    for idx, (name, rep, inf, fc) in enumerate(cols):
        x0 = 0.25 + idx * 2.02
        draw_box(x0, 3.85, 1.82, 0.95, name, fc=fc, lw=1.2, fs=8.3)
        draw_box(x0, 2.25, 1.82, 0.95, rep, fc="white", lw=1.0, fs=8.0)
        draw_box(x0, 0.65, 1.82, 0.95, inf, fc="white", lw=1.0, ls="--", fs=8.0)
        ax.annotate("", xy=(x0 + 0.91, 3.28), xytext=(x0 + 0.91, 3.78), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111827"))
        ax.annotate("", xy=(x0 + 0.91, 1.68), xytext=(x0 + 0.91, 2.18), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111827"))
    ax.text(0.02, 4.32, "Mô hình", fontsize=8.3, fontweight="bold", rotation=90, va="center")
    ax.text(0.02, 2.72, "Biểu diễn", fontsize=8.3, fontweight="bold", rotation=90, va="center")
    ax.text(0.02, 1.12, "Suy luận", fontsize=8.3, fontweight="bold", rotation=90, va="center")
    save_fig(fig, "fig2_3_bdl_methods_comparison_diagram.png")

    # --- Fig 3.1: Full System Architecture (Python Experiments + Next.js Vercel + Firebase) ---
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Layer 1: Python Offline Scientific Engine
    draw_box(0.3, 3.7, 3.0, 1.5, "Tầng Thực nghiệm Khoa học\n(Python / NumPy / SciPy)\n• 5 Mô hình BDL chuẩn hóa\n• 4 Kịch bản + Ablation\n• Xuất JSON & Biểu đồ 300 DPI", fc="#f8fafc", lw=1.2, fs=8.0)
    # Layer 2: Next.js Web App on Vercel
    draw_box(3.8, 3.7, 3.2, 1.5, "Ứng dụng Web Tương tác\n(Next.js + TypeScript / Vercel)\n• BDL Lab chạy trực tiếp trên trình duyệt\n• Dashboard 4 kịch bản thực nghiệm\n• Trực quan hóa Aleatoric / Epistemic", fc="#eff6ff", lw=1.2, fs=8.0)
    # Layer 3: Firebase Firestore
    draw_box(7.5, 3.7, 2.8, 1.5, "Cơ sở dữ liệu Đám mây\n(Firebase Cloud Firestore)\n• Collection: experiments\n• Collection: datasets\n• Collection: predictions", fc="#fefce8", lw=1.2, fs=8.0)

    # Bottom: GitHub CI/CD & Client Browser
    draw_box(0.8, 0.8, 3.8, 1.35, "Quản lý Mã nguồn & CI/CD\n(GitHub Repository → Vercel Auto-Deploy)\n• Kiểm soát phiên bản mã nguồn & kết quả\n• Tự động build & triển khai HTTPS toàn cầu", fc="#f3f4f6", lw=1.1, fs=8.0)
    draw_box(5.6, 0.8, 4.2, 1.35, "Người dùng / Nghiên cứu sinh (Trình duyệt)\n• Thử nghiệm siêu tham số (T, β, p, σ_prior)\n• Thêm/xóa điểm dữ liệu & kiểm thử OOD trực tiếp\n• Lưu, truy vấn & so sánh phiên thực nghiệm", fc="#ecfdf5", lw=1.1, fs=8.0)

    # Arrows
    ax.annotate("", xy=(3.72, 4.45), xytext=(3.38, 4.45), arrowprops=dict(arrowstyle="->", lw=1.3, color="#111827"))
    ax.text(3.55, 4.63, "JSON", ha="center", fontsize=7.5)
    ax.annotate("", xy=(7.42, 4.45), xytext=(7.08, 4.45), arrowprops=dict(arrowstyle="<->", lw=1.3, color="#111827"))
    ax.text(7.25, 4.65, "SDK\nCRUD", ha="center", fontsize=7.2)
    ax.annotate("", xy=(4.7, 3.62), xytext=(2.7, 2.22), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.text(3.1, 2.95, "Git Push / Deploy", ha="center", fontsize=7.6)
    ax.annotate("", xy=(5.6, 3.62), xytext=(7.2, 2.22), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#111827"))
    ax.text(6.95, 2.95, "HTTPS / Realtime", ha="center", fontsize=7.6)
    save_fig(fig, "fig3_1_system_architecture.png")

    # --- Fig 3.2: Firebase Firestore Data Model / Collection Schema ---
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    collections = [
        (0.3, "experiments/{expId}", [
            "id: string (PK)",
            "name: string",
            "method: enum(5 BDL)",
            "scenario: string",
            "hyperparams: map",
            "metrics: {rmse, nll, ece}",
            "createdAt: timestamp",
        ]),
        (3.85, "datasets/{dsId}", [
            "id: string (PK)",
            "title: string",
            "taskType: reg | cls",
            "points: array<{x, y}>",
            "noiseLevel: number",
            "oodRegion: map",
            "updatedAt: timestamp",
        ]),
        (7.4, "predictions/{predId}", [
            "id: string (PK)",
            "experimentId: ref",
            "inputSample: array",
            "meanPred: number/vec",
            "aleatoricStd: number",
            "epistemicStd: number",
            "isOodFlag: boolean",
        ]),
    ]
    for x0, header, fields in collections:
        # Header box
        draw_box(x0, 3.75, 2.85, 0.65, header, fc="#e5e7eb", lw=1.3, fs=8.6)
        body_text = "\n".join(fields)
        draw_box(x0, 0.85, 2.85, 2.82, body_text, fc="white", lw=1.1, fs=8.0)

    ax.annotate("", xy=(3.78, 2.6), xytext=(3.22, 2.6), arrowprops=dict(arrowstyle="<->", lw=1.1, color="#111827"))
    ax.text(3.50, 2.82, "N : 1", ha="center", fontsize=7.8)
    ax.annotate("", xy=(7.32, 2.6), xytext=(6.78, 2.6), arrowprops=dict(arrowstyle="->", lw=1.1, color="#111827"))
    ax.text(7.05, 2.82, "1 : N", ha="center", fontsize=7.8)
    save_fig(fig, "fig3_2_firestore_erd.png")


# ===========================================================================
# SCENARIO 1: 1D Nonlinear Heteroscedastic Regression + Gap + OOD
# ===========================================================================

def run_scenario_1() -> Dict:
    print("\n[Scenario 1] 1D Heteroscedastic Regression (ID + In-between Gap + OOD)...")
    rng = np.random.default_rng(42)

    def f_true(x: np.ndarray) -> np.ndarray:
        return np.sin(1.8 * x) + 0.35 * np.cos(3.2 * x) + 0.15 * x

    def sigma_true(x: np.ndarray) -> np.ndarray:
        return 0.08 + 0.20 / (1.0 + np.exp(-2.5 * (x - 0.5)))

    # Train: two disconnected clusters leaving a gap in (-0.4, 0.8)
    x_tr_1 = rng.uniform(-2.5, -0.4, 110)
    x_tr_2 = rng.uniform(0.8, 2.6, 110)
    X_train = np.concatenate([x_tr_1, x_tr_2]).reshape(-1, 1)
    y_train = f_true(X_train.ravel()) + rng.normal(0.0, sigma_true(X_train.ravel()))

    # Test sets: ID, Gap, OOD
    x_id = np.concatenate([rng.uniform(-2.4, -0.5, 100), rng.uniform(0.9, 2.5, 100)]).reshape(-1, 1)
    y_id = f_true(x_id.ravel()) + rng.normal(0.0, sigma_true(x_id.ravel()))

    x_gap = rng.uniform(-0.35, 0.75, 120).reshape(-1, 1)
    y_gap = f_true(x_gap.ravel()) + rng.normal(0.0, sigma_true(x_gap.ravel()))

    x_ood = np.concatenate([rng.uniform(-3.6, -2.7, 80), rng.uniform(2.8, 3.7, 80)]).reshape(-1, 1)
    y_ood = f_true(x_ood.ravel()) + rng.normal(0.0, sigma_true(x_ood.ravel()))

    x_grid = np.linspace(-3.8, 3.8, 320).reshape(-1, 1)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    x_id_s = scaler.transform(x_id)
    x_gap_s = scaler.transform(x_gap)
    x_ood_s = scaler.transform(x_ood)
    x_grid_s = scaler.transform(x_grid)

    arch = [1, 32, 32, 1]
    preds_grid: Dict[str, Dict] = {}
    metrics_table: Dict[str, Dict] = {}

    # 1. Deterministic MLP
    t0 = time.perf_counter()
    det_net = StandardNeuralNet(arch, task="regression", activation="tanh", dropout_rate=0.0, weight_decay=5e-4, seed=42)
    det_net.fit(X_tr_s, y_train, epochs=900, batch_size=64, lr=0.01)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_id = det_net.predict_deterministic(x_id_s)
    inf_t = (time.perf_counter() - t1) * 1000.0
    p_gap = det_net.predict_deterministic(x_gap_s)
    p_ood = det_net.predict_deterministic(x_ood_s)
    preds_grid["Deterministic MLP"] = det_net.predict_deterministic(x_grid_s)
    metrics_table["Deterministic MLP"] = _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t)

    # 2. MC Dropout
    t0 = time.perf_counter()
    mc_net = StandardNeuralNet(arch, task="regression", activation="tanh", dropout_rate=0.15, weight_decay=5e-4, seed=43)
    mc_net.fit(X_tr_s, y_train, epochs=1100, batch_size=64, lr=0.01)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_id = mc_net.predict_mc(x_id_s, n_samples=100)
    inf_t = (time.perf_counter() - t1) * 1000.0
    p_gap = mc_net.predict_mc(x_gap_s, n_samples=100)
    p_ood = mc_net.predict_mc(x_ood_s, n_samples=100)
    preds_grid["MC Dropout"] = mc_net.predict_mc(x_grid_s, n_samples=100)
    metrics_table["MC Dropout"] = _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t)

    # 3. Bayes by Backprop
    t0 = time.perf_counter()
    bbb_net = BayesByBackpropNet(arch, task="regression", activation="tanh", prior_sigma=1.0, kl_weight=0.5, seed=44)
    bbb_net.fit(X_tr_s, y_train, epochs=1200, batch_size=64, lr=0.012, kl_warmup_epochs=200)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_id = bbb_net.predict_mc(x_id_s, n_samples=100)
    inf_t = (time.perf_counter() - t1) * 1000.0
    p_gap = bbb_net.predict_mc(x_gap_s, n_samples=100)
    p_ood = bbb_net.predict_mc(x_ood_s, n_samples=100)
    preds_grid["Bayes by Backprop"] = bbb_net.predict_mc(x_grid_s, n_samples=100)
    metrics_table["Bayes by Backprop"] = _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t)

    # 4. Last-Layer Laplace Approximation
    t0 = time.perf_counter()
    lap_net = LastLayerLaplaceNet(arch, task="regression", activation="tanh", weight_decay=5e-4, prior_precision=1.5, seed=45)
    lap_net.fit(X_tr_s, y_train, epochs=900, batch_size=64, lr=0.01)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_id = lap_net.predict(x_id_s)
    inf_t = (time.perf_counter() - t1) * 1000.0
    p_gap = lap_net.predict(x_gap_s)
    p_ood = lap_net.predict(x_ood_s)
    preds_grid["Laplace Approx."] = lap_net.predict(x_grid_s)
    metrics_table["Laplace Approx."] = _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t)

    # 5. Deep Ensembles (M=10)
    t0 = time.perf_counter()
    ens_net = DeepEnsembleNet(arch, task="regression", n_members=10, activation="tanh", weight_decay=5e-4, seed=46)
    ens_net.fit(X_tr_s, y_train, epochs=900, batch_size=64, lr=0.01)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_id = ens_net.predict(x_id_s)
    inf_t = (time.perf_counter() - t1) * 1000.0
    p_gap = ens_net.predict(x_gap_s)
    p_ood = ens_net.predict(x_ood_s)
    preds_grid["Deep Ensembles"] = ens_net.predict(x_grid_s)
    metrics_table["Deep Ensembles"] = _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t)

    for k, v in metrics_table.items():
        print(f"  {k:20s} | ID RMSE={v['id']['rmse']:.3f} NLL={v['id']['nll']:.3f} PICP={v['id']['picp_95']:.2%} | Gap NLL={v['gap']['nll']:.3f} | OOD NLL={v['ood']['nll']:.3f} | EpRatio(OOD/ID)={v['epistemic_ratio_ood_id']:.2f}")

    # --- Fig 4.1: 5-Panel Regression Predictions (NO titles inside image!) ---
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    xg = x_grid.ravel()
    yg_true = f_true(xg)
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    method_names = list(METHOD_STYLES.keys())

    for idx, name in enumerate(method_names):
        ax = axes_flat[idx]
        p = preds_grid[name]
        st = METHOD_STYLES[name]
        ax.axvspan(-0.4, 0.8, color="#fef3c7", alpha=0.45)
        ax.axvspan(-3.8, -2.5, color="#fee2e2", alpha=0.32)
        ax.axvspan(2.6, 3.8, color="#fee2e2", alpha=0.32)
        ax.fill_between(xg, p["mean"] - 2 * p["total_std"], p["mean"] + 2 * p["total_std"],
                        color=st["color"], alpha=0.22, label="±2σ tổng")
        ax.fill_between(xg, p["mean"] - 2 * p["aleatoric_std"], p["mean"] + 2 * p["aleatoric_std"],
                        color=st["color"], alpha=0.38, label="±2σ aleatoric")
        ax.plot(xg, yg_true, color="#111827", lw=1.1, ls="--", label="f(x) thật")
        ax.plot(xg, p["mean"], color=st["color"], lw=1.7, label=name)
        ax.scatter(X_train.ravel(), y_train, s=7, color="#111827", alpha=0.55)
        ax.text(0.03, 0.90, panel_tags[idx], transform=ax.transAxes, fontweight="bold", fontsize=9.5)
        ax.set_xlim(-3.8, 3.8)
        ax.set_ylim(-2.6, 2.8)
        ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.88)
        if idx >= 2:
            ax.set_xlabel("x")
        if idx % 3 == 0:
            ax.set_ylabel("y")

    # 6th panel: Epistemic Uncertainty comparison across x
    ax6 = axes_flat[5]
    ax6.axvspan(-0.4, 0.8, color="#fef3c7", alpha=0.45)
    ax6.axvspan(-3.8, -2.5, color="#fee2e2", alpha=0.32)
    ax6.axvspan(2.6, 3.8, color="#fee2e2", alpha=0.32)
    for name in method_names:
        st = METHOD_STYLES[name]
        ax6.plot(xg, preds_grid[name]["epistemic_std"], color=st["color"], ls=st["ls"], lw=1.5, label=name)
    ax6.text(0.03, 0.90, "(f)", transform=ax6.transAxes, fontweight="bold", fontsize=9.5)
    ax6.set_xlabel("x")
    ax6.set_ylabel("σ_epistemic(x)")
    ax6.set_ylim(-0.05, 1.5)
    ax6.legend(loc="upper center", fontsize=6.7, frameon=True, framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, "fig4_1_reg_predictions.png")

    # --- Fig 4.2: Dedicated Epistemic vs Aleatoric Decomposition ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    ax1.axvspan(-0.4, 0.8, color="#fef3c7", alpha=0.45, label="Khoảng trống (Gap)")
    ax1.axvspan(-3.8, -2.5, color="#fee2e2", alpha=0.32, label="Vùng OOD")
    ax1.axvspan(2.6, 3.8, color="#fee2e2", alpha=0.32)
    for name in method_names:
        st = METHOD_STYLES[name]
        ax1.plot(xg, preds_grid[name]["epistemic_std"], color=st["color"], ls=st["ls"], lw=1.6, label=name)
    ax1.text(0.03, 0.92, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.set_xlabel("x")
    ax1.set_ylabel("Độ lệch chuẩn nhận thức σ_epistemic(x)")
    ax1.legend(loc="upper center", fontsize=7.2, ncol=2)

    ax2.plot(xg, sigma_true(xg), color="#111827", lw=2.0, ls="-", label="Nhiễu thật σ_true(x)")
    for name in method_names:
        st = METHOD_STYLES[name]
        ax2.plot(xg, preds_grid[name]["aleatoric_std"], color=st["color"], ls=st["ls"], lw=1.4, label=name)
    ax2.text(0.03, 0.92, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Độ lệch chuẩn ngẫu nhiên σ_aleatoric(x)")
    ax2.legend(loc="upper left", fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, "fig4_2_reg_uncertainty_decomp.png")

    # Downsample grid for JSON (80 points for smooth web charts)
    step = 4
    grid_export = {
        "x": xg[::step].round(4).tolist(),
        "y_true": yg_true[::step].round(4).tolist(),
        "sigma_true": sigma_true(xg)[::step].round(4).tolist(),
        "train_x": X_train.ravel()[::2].round(4).tolist(),
        "train_y": y_train[::2].round(4).tolist(),
        "models": {
            name: {
                "mean": preds_grid[name]["mean"][::step].round(4).tolist(),
                "total_std": preds_grid[name]["total_std"][::step].round(4).tolist(),
                "epistemic_std": preds_grid[name]["epistemic_std"][::step].round(4).tolist(),
                "aleatoric_std": preds_grid[name]["aleatoric_std"][::step].round(4).tolist(),
            }
            for name in method_names
        },
    }
    return {"metrics": metrics_table, "grid": grid_export}


def _summarize_reg(y_id, y_gap, y_ood, p_id, p_gap, p_ood, train_t, inf_t) -> Dict:
    m_id = regression_coverage_metrics(y_id, p_id["mean"], p_id["total_std"])
    m_gap = regression_coverage_metrics(y_gap, p_gap["mean"], p_gap["total_std"])
    m_ood = regression_coverage_metrics(y_ood, p_ood["mean"], p_ood["total_std"])
    ep_id = float(np.mean(p_id["epistemic_std"]))
    ep_gap = float(np.mean(p_gap["epistemic_std"]))
    ep_ood = float(np.mean(p_ood["epistemic_std"]))
    return {
        "id": m_id,
        "gap": m_gap,
        "ood": m_ood,
        "epistemic_mean_id": ep_id,
        "epistemic_mean_gap": ep_gap,
        "epistemic_mean_ood": ep_ood,
        "epistemic_ratio_gap_id": float(ep_gap / max(ep_id, 1e-6)),
        "epistemic_ratio_ood_id": float(ep_ood / max(ep_id, 1e-6)),
        "train_time_s": float(train_t),
        "infer_time_ms": float(inf_t),
    }


# ===========================================================================
# SCENARIO 2: 2D Nonlinear Classification (Two Moons) & OOD Detection
# ===========================================================================

def run_scenario_2() -> Dict:
    print("\n[Scenario 2] 2D Two-Moons Classification & OOD Detection...")
    X, y = make_moons(n_samples=700, noise=0.20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    # Generate diverse OOD samples surrounding the Two-Moons manifold
    rng = np.random.default_rng(100)
    angles = rng.uniform(0, 2 * np.pi, 220)
    radii = rng.uniform(2.8, 4.5, 220)
    X_ood_s = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    # Meshgrid for entropy contour plots
    xx, yy = np.meshgrid(np.linspace(-4.2, 4.2, 85), np.linspace(-4.2, 4.2, 85))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]

    arch = [2, 32, 32, 2]
    models_out: Dict[str, Dict] = {}
    grid_entropy: Dict[str, np.ndarray] = {}
    roc_data: Dict[str, Dict] = {}

    def eval_cls(name: str, p_id: Dict, p_ood: Dict, p_grid: Dict, train_t: float, inf_t: float):
        acc = float(np.mean(np.argmax(p_id["probs"], axis=1) == y_test))
        nll = classification_nll(p_id["probs"], y_test)
        brier = brier_score_multiclass(p_id["probs"], y_test)
        ece, mce, _ = expected_calibration_error(p_id["probs"], y_test, n_bins=10)

        y_ood_labels = np.concatenate([np.zeros(len(X_te_s)), np.ones(len(X_ood_s))])
        ent_scores = np.concatenate([p_id["entropy"], p_ood["entropy"]])
        mi_scores = np.concatenate([p_id["epistemic"], p_ood["epistemic"]])

        auroc_ent = float(roc_auc_score(y_ood_labels, ent_scores))
        aupr_ent = float(average_precision_score(y_ood_labels, ent_scores))
        auroc_mi = float(roc_auc_score(y_ood_labels, mi_scores)) if np.std(mi_scores) > 1e-9 else 0.5
        fpr, tpr, _ = roc_curve(y_ood_labels, ent_scores)

        models_out[name] = {
            "accuracy": acc,
            "nll": nll,
            "brier": brier,
            "ece": ece,
            "mce": mce,
            "auroc_entropy": auroc_ent,
            "aupr_entropy": aupr_ent,
            "auroc_epistemic": auroc_mi,
            "mean_conf_id": float(np.mean(p_id["confidence"])),
            "mean_conf_ood": float(np.mean(p_ood["confidence"])),
            "mean_ent_id": float(np.mean(p_id["entropy"])),
            "mean_ent_ood": float(np.mean(p_ood["entropy"])),
            "train_time_s": float(train_t),
            "infer_time_ms": float(inf_t),
        }
        grid_entropy[name] = p_grid["entropy"].reshape(xx.shape)
        roc_data[name] = {"fpr": fpr[::max(1, len(fpr) // 50)].tolist(), "tpr": tpr[::max(1, len(tpr) // 50)].tolist(),
                          "ent_id": p_id["entropy"], "ent_ood": p_ood["entropy"]}
        print(f"  {name:20s} | Acc={acc:.3f} NLL={nll:.3f} ECE={ece:.3f} | OOD AUROC(Ent)={auroc_ent:.3f} AUROC(MI)={auroc_mi:.3f} | Conf(OOD)={np.mean(p_ood['confidence']):.3f}")

    # 1. Deterministic MLP
    t0 = time.perf_counter()
    m1 = StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.0, weight_decay=1e-4, seed=42)
    m1.fit(X_tr_s, y_train, epochs=450, batch_size=64, lr=0.01)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter(); pid = m1.predict_deterministic(X_te_s); inf = (time.perf_counter() - t1) * 1000
    eval_cls("Deterministic MLP", pid, m1.predict_deterministic(X_ood_s), m1.predict_deterministic(grid_pts), tr, inf)

    # 2. MC Dropout
    t0 = time.perf_counter()
    m2 = StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.20, weight_decay=1e-4, seed=43)
    m2.fit(X_tr_s, y_train, epochs=550, batch_size=64, lr=0.01)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter(); pid = m2.predict_mc(X_te_s, n_samples=100); inf = (time.perf_counter() - t1) * 1000
    eval_cls("MC Dropout", pid, m2.predict_mc(X_ood_s, n_samples=100), m2.predict_mc(grid_pts, n_samples=60), tr, inf)

    # 3. Bayes by Backprop
    t0 = time.perf_counter()
    m3 = BayesByBackpropNet(arch, task="classification", activation="relu", prior_sigma=1.0, kl_weight=0.5, seed=44)
    m3.fit(X_tr_s, y_train, epochs=600, batch_size=64, lr=0.012, kl_warmup_epochs=100)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter(); pid = m3.predict_mc(X_te_s, n_samples=100); inf = (time.perf_counter() - t1) * 1000
    eval_cls("Bayes by Backprop", pid, m3.predict_mc(X_ood_s, n_samples=100), m3.predict_mc(grid_pts, n_samples=60), tr, inf)

    # 4. Last-Layer Laplace
    t0 = time.perf_counter()
    m4 = LastLayerLaplaceNet(arch, task="classification", activation="relu", weight_decay=1e-3, prior_precision=2.0, seed=45)
    m4.fit(X_tr_s, y_train, epochs=450, batch_size=64, lr=0.01)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter(); pid = m4.predict(X_te_s, n_samples=100); inf = (time.perf_counter() - t1) * 1000
    eval_cls("Laplace Approx.", pid, m4.predict(X_ood_s, n_samples=100), m4.predict(grid_pts, n_samples=60), tr, inf)

    # 5. Deep Ensembles
    t0 = time.perf_counter()
    m5 = DeepEnsembleNet(arch, task="classification", n_members=10, activation="relu", weight_decay=1e-4, seed=46)
    m5.fit(X_tr_s, y_train, epochs=450, batch_size=64, lr=0.01)
    tr = time.perf_counter() - t0
    t1 = time.perf_counter(); pid = m5.predict(X_te_s); inf = (time.perf_counter() - t1) * 1000
    eval_cls("Deep Ensembles", pid, m5.predict(X_ood_s), m5.predict(grid_pts), tr, inf)

    # --- Fig 4.3: 2D Predictive Entropy Maps (NO titles inside image!) ---
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6))
    axes_flat = axes.ravel()
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    method_names = list(METHOD_STYLES.keys())
    cf = None
    for idx, name in enumerate(method_names):
        ax = axes_flat[idx]
        cf = ax.contourf(xx, yy, grid_entropy[name], levels=np.linspace(0.0, np.log(2.0), 16), cmap="YlOrRd", alpha=0.88)
        ax.scatter(X_te_s[y_test == 0, 0], X_te_s[y_test == 0, 1], c="#1d4ed8", s=12, edgecolors="white", lw=0.3, label="Lớp 0 (ID)")
        ax.scatter(X_te_s[y_test == 1, 0], X_te_s[y_test == 1, 1], c="#047857", s=12, edgecolors="white", lw=0.3, label="Lớp 1 (ID)")
        ax.scatter(X_ood_s[::3, 0], X_ood_s[::3, 1], c="#111827", marker="x", s=16, lw=0.7, alpha=0.65, label="Mẫu OOD")
        ax.text(0.03, 0.90, f"{panel_tags[idx]} {name}", transform=ax.transAxes, fontweight="bold",
                fontsize=8.2, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#111827", alpha=0.88))
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.2, 4.2)
        if idx >= 2:
            ax.set_xlabel("Đặc trưng x₁ (chuẩn hóa)")
        if idx % 3 == 0:
            ax.set_ylabel("Đặc trưng x₂ (chuẩn hóa)")
        if idx == 0:
            ax.legend(loc="lower right", fontsize=6.6, frameon=True)

    # 6th panel: Colorbar + OOD Confidence bar comparison
    ax6 = axes_flat[5]
    x_pos = np.arange(len(method_names))
    c_id = [models_out[m]["mean_conf_id"] for m in method_names]
    c_ood = [models_out[m]["mean_conf_ood"] for m in method_names]
    ax6.bar(x_pos - 0.18, c_id, width=0.34, color="#3b82f6", label="Độ tự tin ID")
    ax6.bar(x_pos + 0.18, c_ood, width=0.34, color="#ef4444", label="Độ tự tin OOD (thấp hơn tốt hơn)")
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(["Det.", "MC-D", "BBB", "Lap.", "Ens."], fontsize=8.3)
    ax6.set_ylim(0.45, 1.05)
    ax6.set_ylabel("Độ tự tin trung bình max p(y|x)")
    ax6.text(0.03, 0.90, "(f)", transform=ax6.transAxes, fontweight="bold", fontsize=9)
    ax6.legend(loc="lower left", fontsize=7.0)
    fig.tight_layout()
    save_fig(fig, "fig4_3_ood_2d_decision.png")

    # --- Fig 4.4: OOD ROC Curves + Entropy Distributions ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for name in method_names:
        st = METHOD_STYLES[name]
        auroc = models_out[name]["auroc_entropy"]
        ax1.plot(roc_data[name]["fpr"], roc_data[name]["tpr"], color=st["color"], ls=st["ls"], lw=1.7,
                 label=f"{name} (AUROC={auroc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#6b7280", ls=":", lw=1.0)
    ax1.set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax1.set_ylabel("Tỷ lệ dương tính thật (TPR)")
    ax1.text(0.03, 0.92, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.4)

    # Panel (b): ID vs OOD Entropy box/histogram comparison (Deterministic vs Deep Ensembles & BBB)
    bins = np.linspace(0, np.log(2.0), 18)
    ax2.hist(roc_data["Deterministic MLP"]["ent_ood"], bins=bins, alpha=0.45, color="#1f2937",
             label="Det. MLP (OOD)", density=True)
    ax2.hist(roc_data["Bayes by Backprop"]["ent_ood"], bins=bins, alpha=0.48, color="#059669",
             label="BBB (OOD)", density=True)
    ax2.hist(roc_data["Deep Ensembles"]["ent_ood"], bins=bins, alpha=0.48, color="#dc2626",
             label="Deep Ensembles (OOD)", density=True)
    ax2.hist(roc_data["Deep Ensembles"]["ent_id"], bins=bins, alpha=0.35, color="#2563eb",
             histtype="step", lw=1.8, label="Deep Ensembles (ID)", density=True)
    ax2.set_xlabel("Entropy dự đoán H[y | x, D] (nats)")
    ax2.set_ylabel("Mật độ phân bố")
    ax2.text(0.03, 0.92, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper center", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, "fig4_4_ood_roc_curves.png")

    return {
        "metrics": models_out,
        "roc": {m: {"fpr": roc_data[m]["fpr"], "tpr": roc_data[m]["tpr"]} for m in method_names},
    }


# ===========================================================================
# SCENARIO 3A: UCI Digits Calibration & Robustness under Covariate Shift
# ===========================================================================

def run_scenario_3a() -> Dict:
    print("\n[Scenario 3A] UCI Optical Digits (10-class) Calibration & Covariate Shift...")
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(digits.data, digits.target, test_size=0.30, random_state=42, stratify=digits.target)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    arch = [64, 48, 24, 10]
    severities = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    rng = np.random.default_rng(77)
    corrupted_sets = [X_te_s + rng.normal(0.0, s, size=X_te_s.shape) if s > 0 else X_te_s.copy() for s in severities]

    # Train 5 models
    models = {}
    train_times = {}

    t0 = time.perf_counter()
    m1 = StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.0, weight_decay=1e-3, seed=42)
    m1.fit(X_tr_s, y_tr, epochs=220, batch_size=64, lr=0.008)
    models["Deterministic MLP"] = ("det", m1); train_times["Deterministic MLP"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m2 = StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.25, weight_decay=1e-3, seed=43)
    m2.fit(X_tr_s, y_tr, epochs=280, batch_size=64, lr=0.008)
    models["MC Dropout"] = ("mc", m2); train_times["MC Dropout"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m3 = BayesByBackpropNet(arch, task="classification", activation="relu", prior_sigma=1.0, kl_weight=0.3, seed=44)
    m3.fit(X_tr_s, y_tr, epochs=320, batch_size=64, lr=0.01, kl_warmup_epochs=60)
    models["Bayes by Backprop"] = ("mc", m3); train_times["Bayes by Backprop"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m4 = LastLayerLaplaceNet(arch, task="classification", activation="relu", weight_decay=2e-3, prior_precision=2.5, seed=45)
    m4.fit(X_tr_s, y_tr, epochs=220, batch_size=64, lr=0.008)
    models["Laplace Approx."] = ("lap", m4); train_times["Laplace Approx."] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m5 = DeepEnsembleNet(arch, task="classification", n_members=8, activation="relu", weight_decay=1e-3, seed=46)
    m5.fit(X_tr_s, y_tr, epochs=220, batch_size=64, lr=0.008)
    models["Deep Ensembles"] = ("ens", m5); train_times["Deep Ensembles"] = time.perf_counter() - t0

    shift_results: Dict[str, List[Dict]] = {k: [] for k in models}
    reliability_clean: Dict[str, List[Dict]] = {}
    reliability_shift: Dict[str, List[Dict]] = {}

    for name, (kind, model) in models.items():
        for s_idx, (sev, X_c) in enumerate(zip(severities, corrupted_sets)):
            t1 = time.perf_counter()
            if kind == "det":
                out = model.predict_deterministic(X_c)
            elif kind == "mc":
                out = model.predict_mc(X_c, n_samples=60)
            elif kind == "lap":
                out = model.predict(X_c, n_samples=60)
            else:
                out = model.predict(X_c)
            inf_ms = (time.perf_counter() - t1) * 1000.0

            acc = float(np.mean(np.argmax(out["probs"], axis=1) == y_te))
            nll = classification_nll(out["probs"], y_te)
            brier = brier_score_multiclass(out["probs"], y_te)
            ece, mce, bins = expected_calibration_error(out["probs"], y_te, n_bins=10)
            rec = {
                "severity": sev,
                "accuracy": acc,
                "nll": nll,
                "brier": brier,
                "ece": ece,
                "mce": mce,
                "mean_entropy": float(np.mean(out["entropy"])),
                "mean_epistemic": float(np.mean(out["epistemic"])),
                "mean_confidence": float(np.mean(out["confidence"])),
                "infer_time_ms": float(inf_ms),
                "train_time_s": float(train_times[name]),
            }
            shift_results[name].append(rec)
            if sev == 0.0:
                reliability_clean[name] = bins
            if sev == 1.5:
                reliability_shift[name] = bins
        c0 = shift_results[name][0]
        c3 = shift_results[name][3]  # severity=1.5
        print(f"  {name:20s} | Clean Acc={c0['accuracy']:.3f} NLL={c0['nll']:.3f} ECE={c0['ece']:.3f} | Shift(1.5) Acc={c3['accuracy']:.3f} NLL={c3['nll']:.3f} ECE={c3['ece']:.3f}")

    # --- Fig 4.5: Shift Robustness (Accuracy, NLL, ECE, Entropy vs Corruption Severity) ---
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), sharex=True)
    panels = [
        (axes[0, 0], "accuracy", "Độ chính xác (Accuracy)", "(a)"),
        (axes[0, 1], "nll", "Negative Log-Likelihood (NLL)", "(b)"),
        (axes[1, 0], "ece", "Sai số hiệu chuẩn ECE", "(c)"),
        (axes[1, 1], "mean_entropy", "Entropy dự đoán trung bình (nats)", "(d)"),
    ]
    for ax, key, ylabel, tag in panels:
        for name in METHOD_STYLES:
            st = METHOD_STYLES[name]
            vals = [r[key] for r in shift_results[name]]
            ax.plot(severities, vals, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.6, label=name)
        ax.set_ylabel(ylabel)
        ax.text(0.03, 0.90, tag, transform=ax.transAxes, fontweight="bold")
        if key in ("ece", "mean_entropy"):
            ax.set_xlabel("Cường độ nhiễu dịch chuyển miền (σ)")
        if key == "nll":
            ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig4_5_digits_shift_calibration.png")

    # --- Fig 4.6: Reliability Diagrams under Covariate Shift (σ=1.5) ---
    fig, axes = plt.subplots(1, 5, figsize=(10.2, 2.7), sharey=True)
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    for idx, name in enumerate(METHOD_STYLES):
        ax = axes[idx]
        bins = reliability_shift[name]
        centers = [b["bin_center"] for b in bins]
        accs = [b["accuracy"] for b in bins]
        confs = [b["confidence"] for b in bins]
        ece_val = shift_results[name][3]["ece"]
        ax.bar(centers, accs, width=0.085, color=METHOD_STYLES[name]["color"], alpha=0.68, edgecolor="#111827", lw=0.6, label="Thực nghiệm")
        ax.bar(centers, [max(0.0, c - a) for c, a in zip(confs, accs)], bottom=accs, width=0.085,
               color="#ef4444", alpha=0.28, hatch="//", edgecolor="#dc2626", lw=0.5, label="Độ lệch (Gap)")
        ax.plot([0, 1], [0, 1], color="#111827", ls="--", lw=1.1)
        ax.text(0.05, 0.87, f"{panel_tags[idx]} ECE={ece_val:.3f}", transform=ax.transAxes, fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#111827", alpha=0.88))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Độ tự tin")
        if idx == 0:
            ax.set_ylabel("Độ chính xác thực tế")
            ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, "fig4_6_reliability_diagrams.png")

    return {
        "severities": severities,
        "shift_metrics": shift_results,
        "reliability_shift": reliability_shift,
    }


# ===========================================================================
# SCENARIO 3B: UCI Breast Cancer Medical Diagnosis - Selective Prediction
# ===========================================================================

def run_scenario_3b() -> Dict:
    print("\n[Scenario 3B] UCI Breast Cancer Medical Diagnosis - Selective Prediction...")
    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.35, random_state=42, stratify=data.target)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Add moderate realistic measurement noise to test set to surface borderline clinical cases
    rng = np.random.default_rng(99)
    X_te_noisy = X_te_s + rng.normal(0.0, 0.55, size=X_te_s.shape)

    arch = [30, 24, 16, 2]
    results = {}
    rc_curves = {}

    specs = [
        ("Deterministic MLP", StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.0, weight_decay=5e-4, seed=42), "det"),
        ("MC Dropout", StandardNeuralNet(arch, task="classification", activation="relu", dropout_rate=0.25, weight_decay=5e-4, seed=43), "mc"),
        ("Bayes by Backprop", BayesByBackpropNet(arch, task="classification", activation="relu", prior_sigma=1.0, kl_weight=0.4, seed=44), "bbb"),
        ("Laplace Approx.", LastLayerLaplaceNet(arch, task="classification", activation="relu", weight_decay=1e-3, prior_precision=2.0, seed=45), "lap"),
        ("Deep Ensembles", DeepEnsembleNet(arch, task="classification", n_members=10, activation="relu", weight_decay=5e-4, seed=46), "ens"),
    ]

    for name, model, kind in specs:
        if kind == "bbb":
            model.fit(X_tr_s, y_tr, epochs=360, batch_size=32, lr=0.01, kl_warmup_epochs=60)
            out = model.predict_mc(X_te_noisy, n_samples=80)
        elif kind == "mc":
            model.fit(X_tr_s, y_tr, epochs=300, batch_size=32, lr=0.008)
            out = model.predict_mc(X_te_noisy, n_samples=80)
        elif kind == "lap":
            model.fit(X_tr_s, y_tr, epochs=260, batch_size=32, lr=0.008)
            out = model.predict(X_te_noisy, n_samples=80)
        elif kind == "ens":
            model.fit(X_tr_s, y_tr, epochs=260, batch_size=32, lr=0.008)
            out = model.predict(X_te_noisy)
        else:
            model.fit(X_tr_s, y_tr, epochs=260, batch_size=32, lr=0.008)
            out = model.predict_deterministic(X_te_noisy)

        acc = float(np.mean(np.argmax(out["probs"], axis=1) == y_te))
        nll = classification_nll(out["probs"], y_te)
        brier = brier_score_multiclass(out["probs"], y_te)
        ece, mce, _ = expected_calibration_error(out["probs"], y_te, n_bins=10)
        rc = selective_prediction_curve(out["probs"], y_te, out["entropy"])
        # Accuracy at 80% coverage (rejecting 20% most uncertain)
        idx_80 = int(np.argmin(np.abs(np.array(rc["coverages"]) - 0.8)))
        acc_80 = rc["accuracies"][idx_80]
        results[name] = {
            "accuracy_100": acc,
            "accuracy_80": acc_80,
            "error_reduction_at_80": float((1.0 - acc) - (1.0 - acc_80)),
            "nll": nll,
            "brier": brier,
            "ece": ece,
            "aurc": rc["aurc"],
        }
        rc_curves[name] = rc
        print(f"  {name:20s} | Acc@100%={acc:.3f} -> Acc@80%={acc_80:.3f} | NLL={nll:.3f} ECE={ece:.3f} AURC={rc['aurc']:.4f}")

    # --- Fig 4.7: Selective Prediction (Risk-Coverage & Accuracy-Coverage) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for name in METHOD_STYLES:
        st = METHOD_STYLES[name]
        rc = rc_curves[name]
        ax1.plot(rc["coverages"], [r * 100 for r in rc["risks"]], color=st["color"], ls=st["ls"],
                 marker=st["marker"], ms=4, lw=1.6, label=f"{name} (AURC={rc['aurc']:.4f})")
        ax2.plot(rc["coverages"], [a * 100 for a in rc["accuracies"]], color=st["color"], ls=st["ls"],
                 marker=st["marker"], ms=4, lw=1.6, label=name)
    ax1.set_xlabel("Tỷ lệ bao phủ dự đoán (Coverage)")
    ax1.set_ylabel("Tỷ lệ lỗi chẩn đoán (%)")
    ax1.text(0.03, 0.91, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.2)

    ax2.set_xlabel("Tỷ lệ bao phủ dự đoán (Coverage)")
    ax2.set_ylabel("Độ chính xác chọn lọc (%)")
    ax2.text(0.03, 0.06, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, "fig4_7_selective_prediction.png")

    return {"metrics": results, "curves": rc_curves}


# ===========================================================================
# SCENARIO 3C: EPU Domain Case Study - Probabilistic Electric Load Forecasting
# ===========================================================================

def run_scenario_3c_energy() -> Dict:
    print("\n[Scenario 3C - EPU Domain] Probabilistic Electric Load Forecasting under Heatwave Shift...")
    rng = np.random.default_rng(2026)

    # Simulate 60 days of hourly electrical load (MW) for a regional substation:
    # Features: [sin(2pi*h/24), cos(2pi*h/24), is_weekend, temperature_C, humidity]
    def gen_load_data(n_days: int, temp_base: float, temp_amp: float, seed: int):
        g = np.random.default_rng(seed)
        hours = np.tile(np.arange(24), n_days)
        days = np.repeat(np.arange(n_days), 24)
        is_wknd = ((days % 7) >= 5).astype(float)
        # Daily temperature cycle + day-to-day drift
        day_offset = np.repeat(g.normal(0.0, 2.2, n_days), 24)
        temp = temp_base + day_offset + temp_amp * np.sin(2 * np.pi * (hours - 9) / 24.0) + g.normal(0, 0.8, len(hours))
        humid = np.clip(75.0 - 0.9 * (temp - 22.0) + g.normal(0, 4.0, len(hours)), 30.0, 96.0)

        # True nonlinear load demand (MW): double peak (midday cooling + evening peak) + quadratic AC load above 27C
        diurnal = 22.0 * np.sin(2 * np.pi * (hours - 7) / 24.0) + 12.0 * np.sin(4 * np.pi * (hours - 11) / 24.0)
        cooling = 0.55 * np.maximum(0.0, temp - 26.0) ** 1.65
        wknd_drop = -14.0 * is_wknd
        # Heteroscedastic demand volatility (higher during peak afternoon/evening & hot temperatures)
        noise_sigma = 2.4 + 0.14 * np.maximum(0.0, temp - 25.0) + 1.4 * np.maximum(0.0, np.sin(2 * np.pi * (hours - 8) / 24.0))
        load_clean = 145.0 + diurnal + cooling + wknd_drop + 0.12 * (humid - 65.0)
        load_obs = load_clean + g.normal(0.0, noise_sigma)

        X = np.column_stack([
            np.sin(2 * np.pi * hours / 24.0),
            np.cos(2 * np.pi * hours / 24.0),
            is_wknd,
            temp,
            humid,
        ])
        return X, load_obs, load_clean, temp, hours

    # Train on 25 normal spring/early-summer days (22-33 C)
    X_tr, y_tr, _, _, _ = gen_load_data(25, temp_base=26.0, temp_amp=4.5, seed=10)
    # Test ID: 4 normal days
    X_id, y_id, y_id_clean, temp_id, _ = gen_load_data(4, temp_base=26.5, temp_amp=4.5, seed=20)
    # Test OOD: 3 extreme heatwave days (36-43 C, out-of-distribution temperature regime!)
    X_hw, y_hw, y_hw_clean, temp_hw, _ = gen_load_data(3, temp_base=37.5, temp_amp=4.8, seed=30)

    sx = StandardScaler()
    sy = StandardScaler()
    X_tr_s = sx.fit_transform(X_tr)
    y_tr_s = sy.fit_transform(y_tr.reshape(-1, 1)).ravel()
    X_id_s = sx.transform(X_id)
    X_hw_s = sx.transform(X_hw)

    arch = [5, 32, 24, 1]
    specs = [
        ("Deterministic MLP", StandardNeuralNet(arch, task="regression", activation="tanh", dropout_rate=0.0, weight_decay=5e-4, seed=42), "det"),
        ("MC Dropout", StandardNeuralNet(arch, task="regression", activation="tanh", dropout_rate=0.15, weight_decay=5e-4, seed=43), "mc"),
        ("Bayes by Backprop", BayesByBackpropNet(arch, task="regression", activation="tanh", prior_sigma=1.0, kl_weight=0.35, seed=44), "bbb"),
        ("Laplace Approx.", LastLayerLaplaceNet(arch, task="regression", activation="tanh", weight_decay=1e-3, prior_precision=1.5, seed=45), "lap"),
        ("Deep Ensembles", DeepEnsembleNet(arch, task="regression", n_members=8, activation="tanh", weight_decay=5e-4, seed=46), "ens"),
    ]

    metrics = {}
    series_export = {}
    y_scale = float(sy.scale_[0])
    y_mean = float(sy.mean_[0])

    for name, model, kind in specs:
        if kind == "bbb":
            model.fit(X_tr_s, y_tr_s, epochs=650, batch_size=64, lr=0.01, kl_warmup_epochs=100)
            p_id = model.predict_mc(X_id_s, n_samples=80)
            p_hw = model.predict_mc(X_hw_s, n_samples=80)
        elif kind == "mc":
            model.fit(X_tr_s, y_tr_s, epochs=600, batch_size=64, lr=0.01)
            p_id = model.predict_mc(X_id_s, n_samples=80)
            p_hw = model.predict_mc(X_hw_s, n_samples=80)
        elif kind == "lap":
            model.fit(X_tr_s, y_tr_s, epochs=550, batch_size=64, lr=0.01)
            p_id = model.predict(X_id_s)
            p_hw = model.predict(X_hw_s)
        elif kind == "ens":
            model.fit(X_tr_s, y_tr_s, epochs=550, batch_size=64, lr=0.01)
            p_id = model.predict(X_id_s)
            p_hw = model.predict(X_hw_s)
        else:
            model.fit(X_tr_s, y_tr_s, epochs=550, batch_size=64, lr=0.01)
            p_id = model.predict_deterministic(X_id_s)
            p_hw = model.predict_deterministic(X_hw_s)

        # Unscale to MW
        m_id_mw = p_id["mean"] * y_scale + y_mean
        s_id_mw = p_id["total_std"] * y_scale
        ep_id_mw = p_id["epistemic_std"] * y_scale
        al_id_mw = p_id["aleatoric_std"] * y_scale

        m_hw_mw = p_hw["mean"] * y_scale + y_mean
        s_hw_mw = p_hw["total_std"] * y_scale
        ep_hw_mw = p_hw["epistemic_std"] * y_scale
        al_hw_mw = p_hw["aleatoric_std"] * y_scale

        met_id = regression_coverage_metrics(y_id, m_id_mw, s_id_mw)
        met_hw = regression_coverage_metrics(y_hw, m_hw_mw, s_hw_mw)
        metrics[name] = {
            "normal_id": met_id,
            "heatwave_ood": met_hw,
            "epistemic_mw_id": float(np.mean(ep_id_mw)),
            "epistemic_mw_heatwave": float(np.mean(ep_hw_mw)),
            "epistemic_ratio": float(np.mean(ep_hw_mw) / max(np.mean(ep_id_mw), 1e-6)),
        }
        series_export[name] = {
            "mean": np.concatenate([m_id_mw[:48], m_hw_mw[:48]]).round(2).tolist(),
            "total_std": np.concatenate([s_id_mw[:48], s_hw_mw[:48]]).round(2).tolist(),
            "epistemic_std": np.concatenate([ep_id_mw[:48], ep_hw_mw[:48]]).round(2).tolist(),
            "aleatoric_std": np.concatenate([al_id_mw[:48], al_hw_mw[:48]]).round(2).tolist(),
        }
        print(f"  {name:20s} | Normal RMSE={met_id['rmse']:.2f}MW PICP={met_id['picp_95']:.2%} | Heatwave RMSE={met_hw['rmse']:.2f}MW NLL={met_hw['nll']:.2f} PICP={met_hw['picp_95']:.2%} Ep={np.mean(ep_hw_mw):.2f}MW")

    # --- Fig 4.8: Probabilistic Electric Load Forecasting (Normal vs Heatwave OOD) ---
    t_axis = np.arange(96)
    y_concat = np.concatenate([y_id[:48], y_hw[:48]])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.axvspan(48, 95, color="#fee2e2", alpha=0.40, label="Giai đoạn nắng nóng cực đoan (OOD: 36–43°C)")
    ax1.axvline(48, color="#dc2626", ls="--", lw=1.1)
    ax1.plot(t_axis, y_concat, color="#111827", lw=1.4, label="Phụ tải thực tế (MW)")

    for name, color in [("Deterministic MLP", "#4b5563"), ("Bayes by Backprop", "#059669"), ("Deep Ensembles", "#dc2626")]:
        m = np.array(series_export[name]["mean"])
        s = np.array(series_export[name]["total_std"])
        ax1.plot(t_axis, m, color=color, ls=METHOD_STYLES[name]["ls"], lw=1.5, label=name)
        if name == "Deep Ensembles":
            ax1.fill_between(t_axis, m - 1.96 * s, m + 1.96 * s, color=color, alpha=0.18, label="Khoảng tin cậy 95% (Deep Ensembles)")
        elif name == "Bayes by Backprop":
            ax1.fill_between(t_axis, m - 1.96 * s, m + 1.96 * s, color=color, alpha=0.14, label="Khoảng tin cậy 95% (BBB)")
    ax1.set_ylabel("Công suất phụ tải (MW)")
    ax1.text(0.015, 0.90, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True)

    # Bottom panel: Epistemic uncertainty alarm signal (MW)
    ax2.axvspan(48, 95, color="#fee2e2", alpha=0.40)
    ax2.axvline(48, color="#dc2626", ls="--", lw=1.1)
    for name in METHOD_STYLES:
        st = METHOD_STYLES[name]
        ax2.plot(t_axis, series_export[name]["epistemic_std"], color=st["color"], ls=st["ls"], lw=1.5, label=name)
    ax2.set_xlabel("Thời gian dự báo (giờ)")
    ax2.set_ylabel("σ_epistemic (MW)")
    ax2.text(0.015, 0.84, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper left", ncol=3, fontsize=7.2, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig4_8_energy_load_forecast.png")

    return {
        "metrics": metrics,
        "hours": t_axis.tolist(),
        "actual_mw": y_concat.round(2).tolist(),
        "temperature_c": np.concatenate([temp_id[:48], temp_hw[:48]]).round(1).tolist(),
        "series": series_export,
    }


# ===========================================================================
# SCENARIO 4: Bayesian Active Learning (BALD vs Max Entropy vs Random)
# ===========================================================================

def run_scenario_4_active_learning() -> Dict:
    print("\n[Scenario 4] Bayesian Active Learning (BALD vs Entropy vs Random) on UCI Digits...")
    digits = load_digits()
    X_pool_all, X_test, y_pool_all, y_test = train_test_split(
        digits.data, digits.target, test_size=0.30, random_state=42, stratify=digits.target
    )
    scaler = StandardScaler()
    X_pool_all = scaler.fit_transform(X_pool_all)
    X_test = scaler.transform(X_test)

    # Initial seed set: 2 samples per class = 20 samples
    rng_init = np.random.default_rng(12)
    init_idx = []
    for c in range(10):
        c_idx = np.where(y_pool_all == c)[0]
        init_idx.extend(rng_init.choice(c_idx, size=2, replace=False).tolist())
    init_idx = sorted(init_idx)

    n_rounds = 10
    acq_batch = 20
    strategies = ["BALD (Epistemic MI)", "Max Predictive Entropy", "Random Sampling"]
    al_results: Dict[str, Dict[str, List[float]]] = {}

    for strat in strategies:
        labeled_idx = list(init_idx)
        pool_mask = np.ones(len(X_pool_all), dtype=bool)
        pool_mask[labeled_idx] = False
        rng_s = np.random.default_rng(55)

        counts, accs, nlls = [], [], []
        for r in range(n_rounds + 1):
            X_lab = X_pool_all[labeled_idx]
            y_lab = y_pool_all[labeled_idx]

            # Use 5-member MC-Dropout Bayesian committee for fast, crisp BALD MI estimation
            net = StandardNeuralNet([64, 48, 24, 10], task="classification", activation="relu",
                                    dropout_rate=0.25, weight_decay=1e-3, seed=100 + r)
            net.fit(X_lab, y_lab, epochs=180, batch_size=32, lr=0.01)
            pred_te = net.predict_mc(X_test, n_samples=50, seed=200 + r)
            acc = float(np.mean(np.argmax(pred_te["probs"], axis=1) == y_test))
            nll = classification_nll(pred_te["probs"], y_test)
            counts.append(len(labeled_idx))
            accs.append(acc)
            nlls.append(nll)

            if r < n_rounds:
                avail = np.where(pool_mask)[0]
                if strat == "Random Sampling":
                    chosen = rng_s.choice(avail, size=acq_batch, replace=False)
                else:
                    pred_pool = net.predict_mc(X_pool_all[avail], n_samples=50, seed=300 + r)
                    scores = pred_pool["epistemic"] if "BALD" in strat else pred_pool["entropy"]
                    top_k = np.argsort(scores)[-acq_batch:]
                    chosen = avail[top_k]
                labeled_idx.extend(chosen.tolist())
                pool_mask[chosen] = False

        al_results[strat] = {"n_labeled": counts, "accuracy": accs, "nll": nlls}
        print(f"  {strat:24s} | Start Acc={accs[0]:.3f} -> Mid({counts[5]})={accs[5]:.3f} -> End({counts[-1]})={accs[-1]:.3f}")

    # --- Fig 4.9: Bayesian Active Learning Curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    al_styles = {
        "BALD (Epistemic MI)": {"color": "#059669", "ls": "-", "marker": "o"},
        "Max Predictive Entropy": {"color": "#2563eb", "ls": "-.", "marker": "^"},
        "Random Sampling": {"color": "#6b7280", "ls": "--", "marker": "s"},
    }
    for strat, st in al_styles.items():
        d = al_results[strat]
        ax1.plot(d["n_labeled"], [a * 100 for a in d["accuracy"]], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.8, label=strat)
        ax2.plot(d["n_labeled"], d["nll"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.8, label=strat)
    ax1.set_xlabel("Số mẫu dữ liệu được gán nhãn")
    ax1.set_ylabel("Độ chính xác tập kiểm thử (%)")
    ax1.text(0.03, 0.91, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.set_xlabel("Số mẫu dữ liệu được gán nhãn")
    ax2.set_ylabel("Negative Log-Likelihood (NLL)")
    ax2.text(0.03, 0.91, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    save_fig(fig, "fig4_9_active_learning_bald.png")

    return al_results


# ===========================================================================
# ABLATION STUDY: MC Samples T, KL Weight beta (Cold Posterior), Ensemble M
# ===========================================================================

def run_ablation_study() -> Dict:
    print("\n[Ablation Study] MC Samples T, KL Weight Beta, Ensemble Size M...")
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(digits.data, digits.target, test_size=0.30, random_state=42, stratify=digits.target)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    rng = np.random.default_rng(77)
    X_te_shift = X_te_s + rng.normal(0.0, 1.2, size=X_te_s.shape)
    arch = [64, 48, 24, 10]

    # A. Effect of Monte Carlo samples T on BBB & MC Dropout
    bbb = BayesByBackpropNet(arch, task="classification", activation="relu", prior_sigma=1.0, kl_weight=0.3, seed=44)
    bbb.fit(X_tr_s, y_tr, epochs=280, batch_size=64, lr=0.01, kl_warmup_epochs=50)
    T_vals = [1, 3, 5, 10, 25, 50, 100, 150]
    mc_ablation = []
    for T in T_vals:
        t0 = time.perf_counter()
        out = bbb.predict_mc(X_te_shift, n_samples=T, seed=123)
        ms = (time.perf_counter() - t0) * 1000.0
        nll = classification_nll(out["probs"], y_te)
        ece, _, _ = expected_calibration_error(out["probs"], y_te, n_bins=10)
        acc = float(np.mean(np.argmax(out["probs"], axis=1) == y_te))
        mc_ablation.append({"T": T, "nll": nll, "ece": ece, "acc": acc, "latency_ms": ms})

    # B. Effect of KL Weight beta (Cold Posterior effect) in Bayes by Backprop
    betas = [0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 2.0]
    beta_ablation = []
    for beta in betas:
        m = BayesByBackpropNet(arch, task="classification", activation="relu", prior_sigma=1.0, kl_weight=beta, seed=44)
        m.fit(X_tr_s, y_tr, epochs=260, batch_size=64, lr=0.01, kl_warmup_epochs=50)
        out_c = m.predict_mc(X_te_s, n_samples=50)
        out_s = m.predict_mc(X_te_shift, n_samples=50)
        ece_s, _, _ = expected_calibration_error(out_s["probs"], y_te, n_bins=10)
        beta_ablation.append({
            "beta": beta,
            "acc_clean": float(np.mean(np.argmax(out_c["probs"], axis=1) == y_te)),
            "nll_clean": classification_nll(out_c["probs"], y_te),
            "nll_shift": classification_nll(out_s["probs"], y_te),
            "ece_shift": ece_s,
        })

    # C. Effect of Ensemble size M
    full_ens = DeepEnsembleNet(arch, task="classification", n_members=12, activation="relu", weight_decay=1e-3, seed=46)
    full_ens.fit(X_tr_s, y_tr, epochs=200, batch_size=64, lr=0.008)
    member_probs = [m.predict_deterministic(X_te_shift)["probs"] for m in full_ens.members]
    M_vals = [1, 2, 3, 5, 8, 10, 12]
    ens_ablation = []
    for M in M_vals:
        avg_p = np.mean(member_probs[:M], axis=0)
        ece_m, _, _ = expected_calibration_error(avg_p, y_te, n_bins=10)
        ens_ablation.append({
            "M": M,
            "acc_shift": float(np.mean(np.argmax(avg_p, axis=1) == y_te)),
            "nll_shift": classification_nll(avg_p, y_te),
            "ece_shift": ece_m,
        })

    print(f"  MC T=1 NLL={mc_ablation[0]['nll']:.3f} -> T=100 NLL={mc_ablation[-2]['nll']:.3f}")
    print(f"  Ensemble M=1 NLL={ens_ablation[0]['nll_shift']:.3f} -> M=12 NLL={ens_ablation[-1]['nll_shift']:.3f}")

    # --- Fig 4.10: 3-Panel Ablation Study ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.0, 3.3))

    # (a) MC samples T
    ax1_r = ax1.twinx()
    ax1.plot([r["T"] for r in mc_ablation], [r["nll"] for r in mc_ablation], color="#059669", marker="o", ms=4.5, lw=1.7, label="NLL (trục trái)")
    ax1_r.plot([r["T"] for r in mc_ablation], [r["latency_ms"] for r in mc_ablation], color="#dc2626", ls="--", marker="s", ms=4.0, lw=1.4, label="Độ trễ ms (trục phải)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Số mẫu Monte Carlo T (log)")
    ax1.set_ylabel("NLL trên dữ liệu dịch chuyển", color="#059669")
    ax1_r.set_ylabel("Thời gian suy luận (ms)", color="#dc2626")
    ax1.text(0.04, 0.90, "(a)", transform=ax1.transAxes, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7.0)

    # (b) KL Weight beta (Cold Posterior)
    ax2.plot([r["beta"] for r in beta_ablation], [r["nll_shift"] for r in beta_ablation], color="#2563eb", marker="^", ms=4.5, lw=1.7, label="NLL dịch chuyển")
    ax2.plot([r["beta"] for r in beta_ablation], [r["nll_clean"] for r in beta_ablation], color="#1f2937", ls="--", marker="s", ms=4.0, lw=1.5, label="NLL tập sạch")
    ax2.set_xscale("log")
    ax2.set_xlabel("Trọng số điều chuẩn KL β (log)")
    ax2.set_ylabel("Negative Log-Likelihood (NLL)")
    ax2.text(0.04, 0.90, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.4)

    # (c) Ensemble size M
    ax3.plot([r["M"] for r in ens_ablation], [r["nll_shift"] for r in ens_ablation], color="#dc2626", marker="v", ms=4.5, lw=1.7, label="NLL dịch chuyển")
    ax3.plot([r["M"] for r in ens_ablation], [r["ece_shift"] * 5 for r in ens_ablation], color="#d97706", ls="-.", marker="D", ms=4.0, lw=1.5, label="ECE × 5")
    ax3.set_xlabel("Số thành viên Ensemble M")
    ax3.set_ylabel("Giá trị sai số (NLL / 5×ECE)")
    ax3.text(0.04, 0.90, "(c)", transform=ax3.transAxes, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig4_10_ablation_study.png")

    return {"mc_samples": mc_ablation, "kl_beta": beta_ablation, "ensemble_size": ens_ablation}


def main() -> None:
    t_start = time.perf_counter()
    generate_conceptual_figures()
    s1 = run_scenario_1()
    s2 = run_scenario_2()
    s3a = run_scenario_3a()
    s3b = run_scenario_3b()
    s3c = run_scenario_3c_energy()
    s4 = run_scenario_4_active_learning()
    ablation = run_ablation_study()

    payload = {
        "metadata": {
            "course": "CNTT007 - Học máy hiện đại",
            "topic": "Học sâu Bayes (Bayesian Deep Learning)",
            "university": "Trường Đại học Điện lực (EPU)",
            "faculty": "Khoa Điện toán và Công nghệ số năng lượng",
            "class_name": "CH14.2.CNTT",
            "authors": [
                {"name": "Trương Hoàng Hiệp", "student_id": "26CH0000025"},
                {"name": "Cao Tiến Lập", "student_id": "26CH0000037"},
                {"name": "Trần Xuân Trường", "student_id": "26CH0000018"},
            ],
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
        },
        "scenario_1_regression": s1,
        "scenario_2_ood_2d": s2,
        "scenario_3a_digits_shift": s3a,
        "scenario_3b_medical_selective": s3b,
        "scenario_3c_energy_load": s3c,
        "scenario_4_active_learning": s4,
        "ablation": ablation,
    }

    out_json = RESULTS_DIR / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nALL EXPERIMENTS COMPLETE in {payload['metadata']['total_runtime_s']}s!")
    print(f"Saved full results to: {out_json}")


if __name__ == "__main__":
    main()
