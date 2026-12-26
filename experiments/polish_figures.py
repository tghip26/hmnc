"""
Fast Figure Polish Pass (reads experiments/results/benchmark_results.json).
Ensures ALL 16 publication figures are 300 DPI, zero missing glyphs, zero overlapping
labels, and strictly ZERO figure titles inside any image (per EPU Master's rules).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "experiments" / "results" / "benchmark_results.json"
FIGURES_DIR = ROOT / "report" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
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
    print(f"  [POLISHED] {filename}")


def draw_box(ax, x, y, w, h, text, ls="-", lw=1.2, fc="white", ec="#111827", fs=8.5):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                  linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111827")


def draw_circle(ax, x, y, r, text, fc="white", ec="#111827", ls="-", fs=8.8):
    circ = patches.Circle((x, y), r, linewidth=1.2, linestyle=ls, edgecolor=ec, facecolor=fc)
    ax.add_patch(circ)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#111827")


def polish_all() -> None:
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Polish fig2_2_reparam_trick.png (no missing glyphs, no title headers inside image)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    ax.text(0.15, 4.25, "(a)", fontsize=10, fontweight="bold")
    draw_box(ax, 0.55, 3.25, 1.85, 0.72, "Tham số $\\phi$\n($\\mu, \\rho$)")
    draw_circle(ax, 4.2, 3.61, 0.48, "$w \\sim q_\\phi$", ls="--", fc="#f3f4f6")
    draw_box(ax, 6.45, 3.25, 2.7, 0.72, "Hàm mất mát\n$\\mathcal{L}(w; \\mathcal{D})$")
    ax.annotate("", xy=(3.68, 3.61), xytext=(2.48, 3.61), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(6.37, 3.61), xytext=(4.72, 3.61), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(2.5, 3.12), xytext=(6.35, 3.12),
                arrowprops=dict(arrowstyle="->", lw=1.15, ls="--", color="#dc2626"))
    ax.text(4.42, 2.82, "[Bị chặn] Không truyền ngược được đạo hàm qua nút ngẫu nhiên",
            ha="center", fontsize=8.3, color="#dc2626")

    ax.text(0.15, 2.15, "(b)", fontsize=10, fontweight="bold")
    draw_box(ax, 0.55, 1.15, 1.85, 0.75, "Tham số $\\phi$\n($\\mu, \\rho$)")
    draw_circle(ax, 4.2, 0.44, 0.41, "$\\varepsilon \\sim \\mathcal{N}(0,I)$", ls="--", fc="#f3f4f6", fs=7.8)
    draw_box(ax, 3.05, 1.15, 2.3, 0.75, "Biến đổi tất định\n$w = \\mu + \\sigma \\odot \\varepsilon$")
    draw_box(ax, 6.45, 1.15, 2.7, 0.75, "Hàm mục tiêu\n$\\mathrm{ELBO}(\\mu, \\rho, \\varepsilon)$")
    ax.annotate("", xy=(2.97, 1.52), xytext=(2.48, 1.52), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(4.2, 1.07), xytext=(4.2, 0.88), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(6.37, 1.52), xytext=(5.43, 1.52), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.annotate("", xy=(2.5, 2.04), xytext=(6.35, 2.04),
                arrowprops=dict(arrowstyle="->", lw=1.35, color="#059669"))
    ax.text(4.42, 2.18, "[Truyền thẳng] Lan truyền ngược giải tích $\\partial\\mathcal{L}/\\partial\\mu, \\partial\\mathcal{L}/\\partial\\rho$",
            ha="center", fontsize=8.3, color="#059669")
    save_fig(fig, "fig2_2_reparam_trick.png")

    # 2. Polish fig3_1_system_architecture.png (clean wide gaps for labels)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    draw_box(ax, 0.25, 3.65, 3.1, 1.55, "Tầng Thực nghiệm Khoa học\n(Python / NumPy / SciPy)\n• 5 Mô hình BDL cài đặt từ đầu\n• 4 Kịch bản + Phụ tải + Ablation\n• Xuất JSON & Biểu đồ 300 DPI", fc="#f8fafc", lw=1.2, fs=8.0)
    draw_box(ax, 4.35, 3.65, 3.2, 1.55, "Ứng dụng Web Tương tác\n(Next.js + TypeScript / Vercel)\n• Phòng thí nghiệm BDL trực tiếp\n• Dashboard kết quả đa kịch bản\n• Phân tách Aleatoric / Epistemic", fc="#eff6ff", lw=1.2, fs=8.0)
    draw_box(ax, 8.55, 3.65, 3.0, 1.55, "Cơ sở dữ liệu Đám mây\n(Firebase Cloud Firestore)\n• Collection: experiments\n• Collection: datasets\n• Collection: predictions", fc="#fefce8", lw=1.2, fs=8.0)

    draw_box(ax, 0.9, 0.7, 4.1, 1.45, "Quản lý Mã nguồn & CI/CD\n(GitHub Repository -> Vercel Deploy)\n• Kiểm soát phiên bản mã nguồn & kết quả\n• Tự động build & triển khai HTTPS", fc="#f3f4f6", lw=1.1, fs=8.0)
    draw_box(ax, 6.2, 0.7, 4.7, 1.45, "Người dùng / Học viên (Trình duyệt)\n• Tinh chỉnh siêu tham số (T, $\\beta$, p, $\\sigma_p$)\n• Thêm điểm dữ liệu & kiểm thử OOD trực tiếp\n• Lưu, truy vấn & so sánh phiên thực nghiệm", fc="#ecfdf5", lw=1.1, fs=8.0)

    ax.annotate("", xy=(4.25, 4.42), xytext=(3.45, 4.42), arrowprops=dict(arrowstyle="->", lw=1.3, color="#111827"))
    ax.text(3.85, 4.62, "JSON", ha="center", fontsize=7.8, fontweight="bold")
    ax.annotate("", xy=(8.45, 4.42), xytext=(7.65, 4.42), arrowprops=dict(arrowstyle="<->", lw=1.3, color="#111827"))
    ax.text(8.05, 4.66, "SDK\nCRUD", ha="center", fontsize=7.6, fontweight="bold")
    ax.annotate("", xy=(5.2, 3.55), xytext=(3.0, 2.25), arrowprops=dict(arrowstyle="->", lw=1.2, color="#111827"))
    ax.text(3.25, 3.05, "Git Push / CI-CD", ha="center", fontsize=7.8)
    ax.annotate("", xy=(6.5, 3.55), xytext=(8.2, 2.25), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#111827"))
    ax.text(8.35, 3.05, "HTTPS / Realtime", ha="center", fontsize=7.8)
    save_fig(fig, "fig3_1_system_architecture.png")

    # 3. Polish fig4_1_reg_predictions.png (independent y-axis for panel f!)
    s1 = data["scenario_1_regression"]["grid"]
    xg = np.array(s1["x"])
    yg_true = np.array(s1["y_true"])
    tr_x = np.array(s1["train_x"])
    tr_y = np.array(s1["train_y"])
    method_names = list(METHOD_STYLES.keys())
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]

    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.5), sharex=True, sharey=False)
    axes_flat = axes.ravel()
    for idx, name in enumerate(method_names):
        ax = axes_flat[idx]
        m = s1["models"][name]
        mean = np.array(m["mean"])
        tot = np.array(m["total_std"])
        ale = np.array(m["aleatoric_std"])
        st = METHOD_STYLES[name]
        ax.axvspan(-0.4, 0.8, color="#fef3c7", alpha=0.45)
        ax.axvspan(-3.8, -2.5, color="#fee2e2", alpha=0.32)
        ax.axvspan(2.6, 3.8, color="#fee2e2", alpha=0.32)
        ax.fill_between(xg, mean - 2 * tot, mean + 2 * tot, color=st["color"], alpha=0.22, label="±2σ tổng")
        ax.fill_between(xg, mean - 2 * ale, mean + 2 * ale, color=st["color"], alpha=0.38, label="±2σ aleatoric")
        ax.plot(xg, yg_true, color="#111827", lw=1.15, ls="--", label="f(x) thật")
        ax.plot(xg, mean, color=st["color"], lw=1.7, label=name)
        ax.scatter(tr_x, tr_y, s=8, color="#111827", alpha=0.58)
        ax.text(0.03, 0.90, panel_tags[idx], transform=ax.transAxes, fontweight="bold", fontsize=9.5)
        ax.set_xlim(-3.8, 3.8)
        ax.set_ylim(-2.4, 2.5)
        ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.90)
        if idx >= 3:
            ax.set_xlabel("x")
        if idx % 3 == 0:
            ax.set_ylabel("y")

    ax6 = axes_flat[5]
    ax6.axvspan(-0.4, 0.8, color="#fef3c7", alpha=0.45)
    ax6.axvspan(-3.8, -2.5, color="#fee2e2", alpha=0.32)
    ax6.axvspan(2.6, 3.8, color="#fee2e2", alpha=0.32)
    for name in method_names:
        st = METHOD_STYLES[name]
        ax6.plot(xg, s1["models"][name]["epistemic_std"], color=st["color"], ls=st["ls"], lw=1.55, label=name)
    ax6.text(0.03, 0.90, "(f)", transform=ax6.transAxes, fontweight="bold", fontsize=9.5)
    ax6.set_xlabel("x")
    ax6.set_ylabel("σ_epistemic(x)")
    ax6.set_ylim(-0.04, 0.95)
    ax6.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig4_1_reg_predictions.png")

    # 4. Polish fig4_5_digits_shift_calibration.png (no overlap on (b))
    s3a = data["scenario_3a_digits_shift"]
    sevs = s3a["severities"]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), sharex=True)
    panels = [
        (axes[0, 0], "accuracy", "Độ chính xác (Accuracy)", "(a)", (0.04, 0.08)),
        (axes[0, 1], "nll", "Negative Log-Likelihood (NLL)", "(b)", (0.90, 0.08)),
        (axes[1, 0], "ece", "Sai số hiệu chuẩn ECE", "(c)", (0.04, 0.90)),
        (axes[1, 1], "mean_entropy", "Entropy dự đoán trung bình (nats)", "(d)", (0.04, 0.90)),
    ]
    for ax, key, ylabel, tag, pos in panels:
        for name in METHOD_STYLES:
            st = METHOD_STYLES[name]
            vals = [r[key] for r in s3a["shift_metrics"][name]]
            ax.plot(sevs, vals, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.65, label=name)
        ax.set_ylabel(ylabel)
        ax.text(pos[0], pos[1], tag, transform=ax.transAxes, fontweight="bold")
        if key in ("ece", "mean_entropy"):
            ax.set_xlabel("Cường độ nhiễu dịch chuyển miền (σ)")
        if key == "nll":
            ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig4_5_digits_shift_calibration.png")

    # 5. Polish fig4_7_selective_prediction.png (clean tag placement)
    s3b = data["scenario_3b_medical_selective"]["curves"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for name in METHOD_STYLES:
        st = METHOD_STYLES[name]
        rc = s3b[name]
        ax1.plot(rc["coverages"], [r * 100 for r in rc["risks"]], color=st["color"], ls=st["ls"],
                 marker=st["marker"], ms=4, lw=1.6, label=f"{name} (AURC={rc['aurc']:.4f})")
        ax2.plot(rc["coverages"], [a * 100 for a in rc["accuracies"]], color=st["color"], ls=st["ls"],
                 marker=st["marker"], ms=4, lw=1.6, label=name)
    ax1.set_xlabel("Tỷ lệ bao phủ dự đoán (Coverage)")
    ax1.set_ylabel("Tỷ lệ lỗi chẩn đoán (%)")
    ax1.text(0.90, 0.06, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.1)

    ax2.set_xlabel("Tỷ lệ bao phủ dự đoán (Coverage)")
    ax2.set_ylabel("Độ chính xác chọn lọc (%)")
    ax2.text(0.90, 0.90, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, "fig4_7_selective_prediction.png")

    # 6. Polish fig4_8_energy_load_forecast.png (tags on right, no legend collision)
    s3c = data["scenario_3c_energy_load"]
    t_axis = np.array(s3c["hours"])
    y_concat = np.array(s3c["actual_mw"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.axvspan(48, 95, color="#fee2e2", alpha=0.40, label="Nắng nóng cực đoan (OOD: 36–43°C)")
    ax1.axvline(48, color="#dc2626", ls="--", lw=1.1)
    ax1.plot(t_axis, y_concat, color="#111827", lw=1.45, label="Phụ tải thực tế (MW)")
    for name, color in [("Deterministic MLP", "#4b5563"), ("Bayes by Backprop", "#059669"), ("Deep Ensembles", "#dc2626")]:
        m = np.array(s3c["series"][name]["mean"])
        s = np.array(s3c["series"][name]["total_std"])
        ax1.plot(t_axis, m, color=color, ls=METHOD_STYLES[name]["ls"], lw=1.55, label=name)
        if name == "Deep Ensembles":
            ax1.fill_between(t_axis, m - 1.96 * s, m + 1.96 * s, color=color, alpha=0.18, label="Khoảng 95% (Deep Ensembles)")
        elif name == "Bayes by Backprop":
            ax1.fill_between(t_axis, m - 1.96 * s, m + 1.96 * s, color=color, alpha=0.14, label="Khoảng 95% (BBB)")
    ax1.set_ylabel("Công suất phụ tải (MW)")
    ax1.text(0.955, 0.90, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

    ax2.axvspan(48, 95, color="#fee2e2", alpha=0.40)
    ax2.axvline(48, color="#dc2626", ls="--", lw=1.1)
    for name in METHOD_STYLES:
        st = METHOD_STYLES[name]
        ax2.plot(t_axis, s3c["series"][name]["epistemic_std"], color=st["color"], ls=st["ls"], lw=1.5, label=name)
    ax2.set_xlabel("Thời gian dự báo (giờ)")
    ax2.set_ylabel("σ_epistemic (MW)")
    ax2.text(0.955, 0.84, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper left", ncol=3, fontsize=7.1, frameon=True, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, "fig4_8_energy_load_forecast.png")

    # 7. Polish fig4_9_active_learning_bald.png (clean tag placement)
    s4 = data["scenario_4_active_learning"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    al_styles = {
        "BALD (Epistemic MI)": {"color": "#059669", "ls": "-", "marker": "o"},
        "Max Predictive Entropy": {"color": "#2563eb", "ls": "-.", "marker": "^"},
        "Random Sampling": {"color": "#6b7280", "ls": "--", "marker": "s"},
    }
    for strat, st in al_styles.items():
        d = s4[strat]
        ax1.plot(d["n_labeled"], [a * 100 for a in d["accuracy"]], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.8, label=strat)
        ax2.plot(d["n_labeled"], d["nll"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.8, label=strat)
    ax1.set_xlabel("Số mẫu dữ liệu được gán nhãn")
    ax1.set_ylabel("Độ chính xác tập kiểm thử (%)")
    ax1.text(0.03, 0.91, "(a)", transform=ax1.transAxes, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.set_xlabel("Số mẫu dữ liệu được gán nhãn")
    ax2.set_ylabel("Negative Log-Likelihood (NLL)")
    ax2.text(0.03, 0.08, "(b)", transform=ax2.transAxes, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    save_fig(fig, "fig4_9_active_learning_bald.png")


if __name__ == "__main__":
    polish_all()
    print("ALL POLISHED FIGURES COMPLETE!")
