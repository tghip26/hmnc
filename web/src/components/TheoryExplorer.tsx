"use client";

import React, { useMemo, useState } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import { BookOpen, Sigma, Layers, ShieldAlert } from "lucide-react";

function gaussianPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

export default function TheoryExplorer() {
  const [muQ, setMuQ] = useState(0.85);
  const [sigmaQ, setSigmaQ] = useState(0.75);
  const [priorSigma, setPriorSigma] = useState(1.6);

  // Compute exact Gaussian KL(q || p) & interactive posterior comparison
  const { distData, klPrior, klTrueApprox } = useMemo(() => {
    const pts = [];
    let klTrue = 0;
    const dx = 0.1;
    for (let w = -4.0; w <= 5.0; w += dx) {
      const pTrue =
        0.58 * gaussianPdf(w, 0.8, 0.72) + 0.42 * gaussianPdf(w, 2.85, 0.62);
      const q = gaussianPdf(w, muQ, sigmaQ);
      const prior = gaussianPdf(w, 0, priorSigma);
      if (q > 1e-8 && pTrue > 1e-8) {
        klTrue += q * Math.log(q / pTrue) * dx;
      }
      pts.push({
        w: Number(w.toFixed(2)),
        posterior: Number(pTrue.toFixed(4)),
        variational: Number(q.toFixed(4)),
        prior: Number(prior.toFixed(4)),
      });
    }
    const sp2 = priorSigma * priorSigma;
    const klP =
      Math.log(priorSigma / sigmaQ) +
      (sigmaQ * sigmaQ + muQ * muQ) / (2 * sp2) -
      0.5;
    return {
      distData: pts,
      klPrior: Number(klP.toFixed(4)),
      klTrueApprox: Number(Math.max(0, klTrue).toFixed(4)),
    };
  }, [muQ, sigmaQ, priorSigma]);

  return (
    <div className="space-y-6">
      {/* Banner Header */}
      <div className="rounded-2xl bg-gradient-to-br from-slate-900 via-blue-950 to-slate-900 p-6 md:p-8 text-white shadow-lg border border-slate-800">
        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold uppercase tracking-wider text-blue-300 mb-3">
          <span className="px-2.5 py-1 rounded-full bg-blue-500/20 border border-blue-400/30">
            Trường Đại học Điện lực (EPU)
          </span>
          <span className="px-2.5 py-1 rounded-full bg-emerald-500/20 border border-emerald-400/30 text-emerald-300">
            CNTT007 — Học máy hiện đại (Thạc sĩ)
          </span>
        </div>
        <h1 className="text-2xl md:text-3xl font-bold tracking-tight mb-2">
          Học sâu Bayes (Bayesian Deep Learning) &amp; Định lượng Độ bất định
        </h1>
        <p className="text-slate-300 text-sm md:text-base max-w-4xl leading-relaxed">
          Nền tảng nghiên cứu lý thuyết và thực nghiệm đa kịch bản so sánh 5 mô hình học sâu xác suất
          (Deterministic MLP, MC Dropout, Bayes by Backprop, Last-Layer Laplace, Deep Ensembles)
          tích hợp phòng thí nghiệm chạy trực tiếp trên trình duyệt và cơ sở dữ liệu đám mây Firebase Firestore.
        </p>

        <div className="mt-5 pt-4 border-t border-slate-700/70 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="bg-white/5 rounded-xl p-3 border border-white/10">
            <div className="text-slate-400">Khoa &amp; Lớp học phần</div>
            <div className="font-semibold text-white mt-0.5">
              Khoa Điện toán &amp; Công nghệ số năng lượng
            </div>
            <div className="text-blue-300 mt-0.5">Lớp: CH14.2.CNTT</div>
          </div>
          <div className="bg-white/5 rounded-xl p-3 border border-white/10 sm:col-span-2">
            <div className="text-slate-400">Nhóm học viên thực hiện</div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 mt-1">
              <div>
                <span className="font-semibold text-white">Trương Hoàng Hiệp</span>
                <div className="text-slate-300">26CH0000025</div>
              </div>
              <div>
                <span className="font-semibold text-white">Cao Tiến Lập</span>
                <div className="text-slate-300">26CH0000037</div>
              </div>
              <div>
                <span className="font-semibold text-white">Trần Xuân Trường</span>
                <div className="text-slate-300">26CH0000018</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 4 Core Pillars */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          {
            icon: Sigma,
            title: "Suy luận Hậu nghiệm Bayes",
            desc: "Thay ước lượng điểm θ_MAP bằng phân phối hậu nghiệm p(θ|D) ∝ p(D|θ)p(θ) và tích phân dự đoán biên p(y*|x*,D).",
            formula: "p(y*|x*,D) = ∫ p(y*|x*,θ) p(θ|D) dθ",
          },
          {
            icon: Layers,
            title: "Phân tách Độ bất định",
            desc: "Luật tổng phương sai tách rõ bất định Aleatoric (nhiễu dữ liệu nội tại) và Epistemic (thiếu tri thức mô hình).",
            formula: "Var[y|x,D] = E[σ²_a(x,θ)] + Var[μ(x,θ)]",
          },
          {
            icon: BookOpen,
            title: "Tối ưu hóa Biến phân (ELBO)",
            desc: "Bayes by Backprop dùng thủ thuật tái tham số hóa w = μ + softplus(ρ)⊙ε để cực tiểu hóa khoảng cách KL tới hậu nghiệm.",
            formula: "L(φ) = KL(q_φ(θ)||p(θ)) − E_q[log p(D|θ)]",
          },
          {
            icon: ShieldAlert,
            title: "An toàn AI & Phát hiện OOD",
            desc: "Hiệu chuẩn xác suất (ECE, NLL), dự đoán chọn lọc (Risk–Coverage), cảnh báo OOD cho chẩn đoán y tế và dự báo phụ tải điện.",
            formula: "I[y,θ|x,D] = H[y|x,D] − E_q[H[y|x,θ]]",
          },
        ].map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.title}
              className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm hover:shadow-md transition"
            >
              <div className="w-9 h-9 rounded-lg bg-blue-50 text-blue-700 flex items-center justify-center mb-3">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="font-semibold text-slate-900 text-sm">{card.title}</h3>
              <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{card.desc}</p>
              <div className="mt-3 px-2.5 py-1.5 rounded-lg bg-slate-50 border border-slate-200 font-mono text-[11px] text-slate-800 overflow-x-auto">
                {card.formula}
              </div>
            </div>
          );
        })}
      </div>

      {/* Interactive Variational Inference & KL Explorer */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 md:p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              Mô phỏng Tương tác: Xấp xỉ Biến phân q_φ(θ) &amp; Phân kỳ KL (Mode-Seeking)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Điều chỉnh kỳ vọng μ, độ lệch chuẩn σ của phân phối biến phân q_φ(θ) và tiên nghiệm p(θ)
              để quan sát hành vi tìm cực trị (mode-seeking) của phân kỳ Reverse KL.
            </p>
          </div>
          <div className="flex gap-3 text-xs">
            <div className="px-3 py-1.5 rounded-lg bg-emerald-50 border border-emerald-200">
              <span className="text-emerald-700">KL(q || p_true): </span>
              <span className="font-bold text-emerald-900">{klTrueApprox} nats</span>
            </div>
            <div className="px-3 py-1.5 rounded-lg bg-blue-50 border border-blue-200">
              <span className="text-blue-700">KL(q || prior): </span>
              <span className="font-bold text-blue-900">{klPrior} nats</span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-center">
          <div className="lg:col-span-2 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={distData} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="w" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="posterior"
                  name="Hậu nghiệm đa đỉnh p(θ|D)"
                  stroke="#0f172a"
                  fill="#94a3b8"
                  fillOpacity={0.22}
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="variational"
                  name="Xấp xỉ biến phân q_φ(θ)"
                  stroke="#059669"
                  fill="#10b981"
                  fillOpacity={0.28}
                  strokeWidth={2.2}
                />
                <Area
                  type="monotone"
                  dataKey="prior"
                  name="Tiên nghiệm p(θ)"
                  stroke="#2563eb"
                  fill="none"
                  strokeDasharray="4 4"
                  strokeWidth={1.6}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="space-y-4 bg-slate-50 rounded-xl p-4 border border-slate-200">
            <div>
              <div className="flex justify-between text-xs font-medium mb-1">
                <span>Kỳ vọng biến phân μ_q</span>
                <span className="font-mono text-emerald-700">{muQ.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-1.5}
                max={4.0}
                step={0.05}
                value={muQ}
                onChange={(e) => setMuQ(Number(e.target.value))}
                className="w-full accent-emerald-600"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium mb-1">
                <span>Độ lệch chuẩn biến phân σ_q</span>
                <span className="font-mono text-emerald-700">{sigmaQ.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.25}
                max={2.2}
                step={0.05}
                value={sigmaQ}
                onChange={(e) => setSigmaQ(Number(e.target.value))}
                className="w-full accent-emerald-600"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium mb-1">
                <span>Độ lệch chuẩn tiên nghiệm σ_prior</span>
                <span className="font-mono text-blue-700">{priorSigma.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={3.5}
                step={0.1}
                value={priorSigma}
                onChange={(e) => setPriorSigma(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
            </div>
            <p className="text-[11px] text-slate-600 leading-relaxed pt-2 border-t border-slate-200">
              Nhận xét toán học: Khi cực tiểu hóa <span className="font-mono">KL(q || p)</span>,
              q_φ(θ) có xu hướng tập trung vào một đỉnh (mode-seeking) để tránh gán xác suất cao vào
              vùng p(θ|D) ≈ 0, dẫn tới đánh giá thấp nhẹ phương sai toàn cục so với Deep Ensembles đa cực trị.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
