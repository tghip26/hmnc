"use client";

import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ComposedChart,
  Area,
  ReferenceArea,
} from "recharts";
import { BarChart3, Zap, Activity, ShieldCheck, Sliders } from "lucide-react";

const COLORS: Record<string, string> = {
  "Deterministic MLP": "#334155",
  "MC Dropout": "#2563eb",
  "Bayes by Backprop": "#059669",
  "Laplace Approx.": "#d97706",
  "Deep Ensembles": "#dc2626",
};

const METHODS = Object.keys(COLORS);

/* eslint-disable @typescript-eslint/no-explicit-any */
export default function BenchmarkDashboard() {
  const [data, setData] = useState<any>(null);
  const [subTab, setSubTab] = useState<
    "s1" | "s2" | "s3a" | "s3b" | "s3c" | "s4" | "ablation"
  >("s1");
  const [selectedModelS1, setSelectedModelS1] = useState("Deep Ensembles");

  useEffect(() => {
    fetch("/data/benchmark_results.json")
      .then((r) => r.json())
      .then(setData)
      .catch((err) => console.error("Failed loading benchmark_results.json:", err));
  }, []);

  if (!data) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-10 text-center text-sm text-slate-500">
        Đang tải dữ liệu kết quả thực nghiệm đa kịch bản...
      </div>
    );
  }

  const s1 = data.scenario_1_regression;
  const s2 = data.scenario_2_ood_2d;
  const s3a = data.scenario_3a_digits_shift;
  const s3b = data.scenario_3b_medical_selective;
  const s3c = data.scenario_3c_energy_load;
  const s4 = data.scenario_4_active_learning;
  const abl = data.ablation;

  // Build Recharts datasets
  const s1Curve = s1.grid.x.map((x: number, i: number) => {
    const m = s1.grid.models[selectedModelS1];
    return {
      x,
      y_true: s1.grid.y_true[i],
      mean: m.mean[i],
      band95: [
        Number((m.mean[i] - 1.96 * m.total_std[i]).toFixed(3)),
        Number((m.mean[i] + 1.96 * m.total_std[i]).toFixed(3)),
      ],
      epistemic_det: s1.grid.models["Deterministic MLP"].epistemic_std[i],
      epistemic_mc: s1.grid.models["MC Dropout"].epistemic_std[i],
      epistemic_bbb: s1.grid.models["Bayes by Backprop"].epistemic_std[i],
      epistemic_lap: s1.grid.models["Laplace Approx."].epistemic_std[i],
      epistemic_ens: s1.grid.models["Deep Ensembles"].epistemic_std[i],
    };
  });

  const s2Bar = METHODS.map((m) => ({
    name: m.replace("Deterministic MLP", "Det. MLP").replace("Bayes by Backprop", "BBB"),
    auroc: Number((s2.metrics[m].auroc_entropy * 100).toFixed(1)),
    conf_id: Number((s2.metrics[m].mean_conf_id * 100).toFixed(1)),
    conf_ood: Number((s2.metrics[m].mean_conf_ood * 100).toFixed(1)),
  }));

  const s3aLines = s3a.severities.map((sev: number, idx: number) => {
    const row: Record<string, number> = { severity: sev };
    for (const m of METHODS) {
      row[`nll_${m}`] = Number(s3a.shift_metrics[m][idx].nll.toFixed(3));
      row[`ece_${m}`] = Number(s3a.shift_metrics[m][idx].ece.toFixed(3));
      row[`acc_${m}`] = Number((s3a.shift_metrics[m][idx].accuracy * 100).toFixed(1));
    }
    return row;
  });

  const s3bCurve = s3b.curves["Deep Ensembles"].coverages.map((cov: number, idx: number) => {
    const row: Record<string, number> = { coverage: Number((cov * 100).toFixed(0)) };
    for (const m of METHODS) {
      row[m] = Number((s3b.curves[m].risks[idx] * 100).toFixed(2));
    }
    return row;
  });

  const s3cCurve = s3c.hours.map((h: number, i: number) => ({
    hour: h,
    actual: s3c.actual_mw[i],
    temp: s3c.temperature_c[i],
    det: s3c.series["Deterministic MLP"].mean[i],
    bbb: s3c.series["Bayes by Backprop"].mean[i],
    ens: s3c.series["Deep Ensembles"].mean[i],
    ensBand: [
      Number((s3c.series["Deep Ensembles"].mean[i] - 1.96 * s3c.series["Deep Ensembles"].total_std[i]).toFixed(1)),
      Number((s3c.series["Deep Ensembles"].mean[i] + 1.96 * s3c.series["Deep Ensembles"].total_std[i]).toFixed(1)),
    ],
    ep_ens: s3c.series["Deep Ensembles"].epistemic_std[i],
    ep_bbb: s3c.series["Bayes by Backprop"].epistemic_std[i],
    ep_mc: s3c.series["MC Dropout"].epistemic_std[i],
  }));

  const s4Curve = s4["BALD (Epistemic MI)"].n_labeled.map((n: number, i: number) => ({
    n_labeled: n,
    BALD: Number((s4["BALD (Epistemic MI)"].accuracy[i] * 100).toFixed(2)),
    Entropy: Number((s4["Max Predictive Entropy"].accuracy[i] * 100).toFixed(2)),
    Random: Number((s4["Random Sampling"].accuracy[i] * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-5">
      {/* Sub-tab selector */}
      <div className="flex flex-wrap gap-2 bg-white p-2 rounded-2xl border border-slate-200 shadow-sm">
        {[
          { id: "s1", label: "KB1: Hồi quy & Gap/OOD", icon: Activity },
          { id: "s2", label: "KB2: Phát hiện OOD 2D", icon: ShieldCheck },
          { id: "s3a", label: "KB3A: UCI Digits & Shift", icon: BarChart3 },
          { id: "s3b", label: "KB3B: Y tế & Chọn lọc", icon: ShieldCheck },
          { id: "s3c", label: "KB3C: Phụ tải Điện (EPU)", icon: Zap },
          { id: "s4", label: "KB4: Active Learning BALD", icon: Activity },
          { id: "ablation", label: "Phân tích Cắt bỏ (Ablation)", icon: Sliders },
        ].map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              onClick={() => setSubTab(tab.id as any)}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold transition ${
                subTab === tab.id
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* SCENARIO 1 */}
      {subTab === "s1" && (
        <div className="space-y-4">
          <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h3 className="font-bold text-slate-900">
                  Kịch bản 1: Hồi quy Phi tuyến Dị phương sai, Khoảng trống &amp; Ngoại suy OOD
                </h3>
                <p className="text-xs text-slate-500">
                  So sánh khả năng phình rộng độ bất định Epistemic trong vùng thiếu dữ liệu (-0.4, 0.8) và OOD.
                </p>
              </div>
              <select
                value={selectedModelS1}
                onChange={(e) => setSelectedModelS1(e.target.value)}
                className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium bg-white"
              >
                {METHODS.map((m) => (
                  <option key={m} value={m}>
                    Hiển thị dải 95%: {m}
                  </option>
                ))}
              </select>
            </div>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={s1Curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <ReferenceArea x1={-0.4} x2={0.8} fill="#fef3c7" fillOpacity={0.55} />
                    <ReferenceArea x1={-3.8} x2={-2.5} fill="#fee2e2" fillOpacity={0.4} />
                    <ReferenceArea x1={2.6} x2={3.8} fill="#fee2e2" fillOpacity={0.4} />
                    <XAxis dataKey="x" type="number" domain={[-3.8, 3.8]} tick={{ fontSize: 11 }} />
                    <YAxis domain={[-2.6, 2.8]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Area dataKey="band95" name={`±1.96σ (${selectedModelS1})`} fill={COLORS[selectedModelS1]} fillOpacity={0.22} stroke="none" />
                    <Line dataKey="y_true" name="Hàm thật f(x)" stroke="#0f172a" strokeDasharray="4 4" dot={false} strokeWidth={1.4} />
                    <Line dataKey="mean" name={`Kỳ vọng (${selectedModelS1})`} stroke={COLORS[selectedModelS1]} dot={false} strokeWidth={2.2} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={s1Curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <ReferenceArea x1={-0.4} x2={0.8} fill="#fef3c7" fillOpacity={0.55} />
                    <XAxis dataKey="x" type="number" domain={[-3.8, 3.8]} tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line dataKey="epistemic_det" name="Det. MLP σ_e" stroke={COLORS["Deterministic MLP"]} strokeDasharray="4 4" dot={false} />
                    <Line dataKey="epistemic_mc" name="MC Dropout σ_e" stroke={COLORS["MC Dropout"]} dot={false} />
                    <Line dataKey="epistemic_bbb" name="BBB σ_e" stroke={COLORS["Bayes by Backprop"]} dot={false} strokeWidth={2} />
                    <Line dataKey="epistemic_lap" name="Laplace σ_e" stroke={COLORS["Laplace Approx."]} dot={false} />
                    <Line dataKey="epistemic_ens" name="Deep Ensembles σ_e" stroke={COLORS["Deep Ensembles"]} dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm overflow-x-auto">
            <h4 className="font-bold text-sm mb-3">Bảng định lượng Kịch bản 1 (ID, Khoảng trống Gap, Ngoại suy OOD)</h4>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-700">
                  <th className="py-2 px-3">Mô hình</th>
                  <th className="py-2 px-3">ID RMSE ↓</th>
                  <th className="py-2 px-3">ID NLL ↓</th>
                  <th className="py-2 px-3">ID PICP 95%</th>
                  <th className="py-2 px-3">Gap NLL ↓</th>
                  <th className="py-2 px-3">OOD NLL ↓</th>
                  <th className="py-2 px-3">Tỷ số σ_e (OOD/ID) ↑</th>
                </tr>
              </thead>
              <tbody>
                {METHODS.map((m) => {
                  const r = s1.metrics[m];
                  return (
                    <tr key={m} className="border-b border-slate-100 hover:bg-slate-50">
                      <td className="py-2 px-3 font-semibold">{m}</td>
                      <td className="py-2 px-3 font-mono">{r.id.rmse.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{r.id.nll.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{(r.id.picp_95 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono">{r.gap.nll.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{r.ood.nll.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono font-bold text-emerald-700">
                        {r.epistemic_ratio_ood_id.toFixed(2)}×
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SCENARIO 2 */}
      {subTab === "s2" && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="font-bold text-slate-900">
            Kịch bản 2: Phân loại Phi tuyến 2D (Two Moons) &amp; Phát hiện Dữ liệu Ngoài phân phối (OOD)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={s2Bar}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 105]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="auroc" name="OOD AUROC (% ↑)" fill="#059669" radius={[4, 4, 0, 0]} />
                <Bar dataKey="conf_id" name="Độ tự tin ID (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Bar dataKey="conf_ood" name="Độ tự tin OOD (% ↓ tốt hơn)" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50">
                  <th className="py-2 px-3">Mô hình</th>
                  <th className="py-2 px-3">ID Acc ↑</th>
                  <th className="py-2 px-3">ID NLL ↓</th>
                  <th className="py-2 px-3">ID ECE ↓</th>
                  <th className="py-2 px-3">OOD AUROC (Entropy) ↑</th>
                  <th className="py-2 px-3">OOD AUROC (BALD MI) ↑</th>
                  <th className="py-2 px-3">Conf(OOD) ↓</th>
                </tr>
              </thead>
              <tbody>
                {METHODS.map((m) => {
                  const r = s2.metrics[m];
                  return (
                    <tr key={m} className="border-b border-slate-100">
                      <td className="py-2 px-3 font-semibold">{m}</td>
                      <td className="py-2 px-3 font-mono">{(r.accuracy * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono">{r.nll.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{r.ece.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono font-bold text-emerald-700">{(r.auroc_entropy * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono">{(r.auroc_epistemic * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono text-red-600">{(r.mean_conf_ood * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SCENARIO 3A */}
      {subTab === "s3a" && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="font-bold text-slate-900">
            Kịch bản 3A: UCI Optical Digits (10 lớp) dưới Dịch chuyển Miền (Covariate Shift σ = 0 → 2.5)
          </h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="h-72">
              <div className="text-xs font-semibold text-slate-700 mb-1">Negative Log-Likelihood (NLL ↓) theo cường độ nhiễu</div>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={s3aLines}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="severity" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {METHODS.map((m) => (
                    <Line key={m} dataKey={`nll_${m}`} name={m} stroke={COLORS[m]} strokeWidth={2} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="h-72">
              <div className="text-xs font-semibold text-slate-700 mb-1">Sai số Hiệu chuẩn (ECE ↓) theo cường độ nhiễu</div>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={s3aLines}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="severity" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {METHODS.map((m) => (
                    <Line key={m} dataKey={`ece_${m}`} name={m} stroke={COLORS[m]} strokeWidth={2} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* SCENARIO 3B */}
      {subTab === "s3b" && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="font-bold text-slate-900">
            Kịch bản 3B: Chẩn đoán Ung thư Vú (UCI Breast Cancer) — Dự đoán Chọn lọc (Risk–Coverage)
          </h3>
          <p className="text-xs text-slate-600">
            Từ chối tự động 20% ca lâm sàng có độ bất định cao nhất để chuyển bác sĩ chuyên khoa giúp giảm mạnh tỷ lệ chẩn đoán sai.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={s3bCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="coverage" unit="%" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {METHODS.map((m) => (
                  <Line key={m} dataKey={m} name={m} stroke={COLORS[m]} strokeWidth={2} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50">
                  <th className="py-2 px-3">Mô hình</th>
                  <th className="py-2 px-3">Acc @ 100%</th>
                  <th className="py-2 px-3">Acc @ 80% Coverage ↑</th>
                  <th className="py-2 px-3">NLL ↓</th>
                  <th className="py-2 px-3">ECE ↓</th>
                  <th className="py-2 px-3">AURC ↓</th>
                </tr>
              </thead>
              <tbody>
                {METHODS.map((m) => {
                  const r = s3b.metrics[m];
                  return (
                    <tr key={m} className="border-b border-slate-100">
                      <td className="py-2 px-3 font-semibold">{m}</td>
                      <td className="py-2 px-3 font-mono">{(r.accuracy_100 * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 font-mono font-bold text-emerald-700">{(r.accuracy_80 * 100).toFixed(2)}%</td>
                      <td className="py-2 px-3 font-mono">{r.nll.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{r.ece.toFixed(3)}</td>
                      <td className="py-2 px-3 font-mono">{r.aurc.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SCENARIO 3C: EPU ENERGY */}
      {subTab === "s3c" && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div>
            <h3 className="font-bold text-slate-900">
              Kịch bản 3C (Chuyên ngành Năng lượng — ĐH Điện lực): Dự báo Phụ tải Điện Xác suất dưới Nắng nóng Cực đoan (OOD)
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              Giờ 0–47: Ngày bình thường (22–33°C, ID) | Giờ 48–95: Đợt nắng nóng cực đoan (36–43°C, OOD). Mô hình Bayes phát tín hiệu tăng vọt σ_epistemic để điều độ viên tăng dự phòng quay.
            </p>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={s3cCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <ReferenceArea x1={48} x2={95} fill="#fee2e2" fillOpacity={0.45} />
                <XAxis dataKey="hour" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} unit=" MW" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area dataKey="ensBand" name="Khoảng 95% (Deep Ensembles)" fill="#dc2626" fillOpacity={0.18} stroke="none" />
                <Line dataKey="actual" name="Phụ tải thực tế (MW)" stroke="#0f172a" dot={false} strokeWidth={1.7} />
                <Line dataKey="ens" name="Deep Ensembles" stroke="#dc2626" dot={false} strokeWidth={2} />
                <Line dataKey="bbb" name="Bayes by Backprop" stroke="#059669" dot={false} strokeWidth={1.8} />
                <Line dataKey="det" name="Deterministic MLP" stroke="#64748b" strokeDasharray="4 4" dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50">
                  <th className="py-2 px-3">Mô hình</th>
                  <th className="py-2 px-3">ID RMSE (MW)</th>
                  <th className="py-2 px-3">ID PICP 95%</th>
                  <th className="py-2 px-3">Heatwave RMSE (MW)</th>
                  <th className="py-2 px-3">Heatwave NLL ↓</th>
                  <th className="py-2 px-3">Heatwave PICP 95% ↑</th>
                  <th className="py-2 px-3">σ_epistemic OOD (MW)</th>
                </tr>
              </thead>
              <tbody>
                {METHODS.map((m) => {
                  const r = s3c.metrics[m];
                  return (
                    <tr key={m} className="border-b border-slate-100">
                      <td className="py-2 px-3 font-semibold">{m}</td>
                      <td className="py-2 px-3 font-mono">{r.normal_id.rmse.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono">{(r.normal_id.picp_95 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono">{r.heatwave_ood.rmse.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono">{r.heatwave_ood.nll.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono font-bold text-emerald-700">{(r.heatwave_ood.picp_95 * 100).toFixed(1)}%</td>
                      <td className="py-2 px-3 font-mono text-red-600">{r.epistemic_mw_heatwave.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SCENARIO 4 */}
      {subTab === "s4" && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="font-bold text-slate-900">
            Kịch bản 4: Học Chủ động Bayes (Bayesian Active Learning — BALD vs Max Entropy vs Random)
          </h3>
          <p className="text-xs text-slate-600">
            Ưu tiên gán nhãn các mẫu có Thông tin tương hỗ (BALD Epistemic MI) cao nhất giúp đạt độ chính xác cao với số mẫu gán nhãn ít hơn đáng kể.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={s4Curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="n_labeled" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line dataKey="BALD" name="BALD (Epistemic MI)" stroke="#059669" strokeWidth={2.3} />
                <Line dataKey="Entropy" name="Max Predictive Entropy" stroke="#2563eb" strokeWidth={2} />
                <Line dataKey="Random" name="Random Sampling" stroke="#64748b" strokeDasharray="4 4" strokeWidth={1.8} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ABLATION */}
      {subTab === "ablation" && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <h4 className="font-bold text-xs text-slate-900 mb-2">
              (a) Ảnh hưởng Số mẫu Monte Carlo T (BBB)
            </h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={abl.mc_samples}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="T" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line dataKey="nll" name="NLL Shift" stroke="#059669" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <h4 className="font-bold text-xs text-slate-900 mb-2">
              (b) Ảnh hưởng Trọng số KL β (Cold Posterior)
            </h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={abl.kl_beta}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="beta" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line dataKey="nll_shift" name="NLL Shift" stroke="#2563eb" strokeWidth={2} />
                  <Line dataKey="nll_clean" name="NLL Clean" stroke="#334155" strokeDasharray="4 4" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <h4 className="font-bold text-xs text-slate-900 mb-2">
              (c) Ảnh hưởng Kích thước Ensemble M
            </h4>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={abl.ensemble_size}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="M" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line dataKey="nll_shift" name="NLL Shift" stroke="#dc2626" strokeWidth={2} />
                  <Line dataKey="ece_shift" name="ECE Shift" stroke="#d97706" strokeDasharray="4 4" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
