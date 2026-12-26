"use client";

import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceArea,
  LineChart,
} from "recharts";
import { Play, Save, RotateCcw, PlusCircle, Database, AlertTriangle, CheckCircle2 } from "lucide-react";
import {
  BdlHyperparams,
  BdlMethod,
  DataPoint1D,
  RegressionRunResult,
} from "@/lib/types";
import {
  generateDefault1DDataset,
  runLiveRegressionExperiment,
  trueFunction1D,
} from "@/lib/bdl-engine";
import { addDataset, addExperiment, addPredictionLog } from "@/lib/firebase";

const METHODS: BdlMethod[] = [
  "Bayes by Backprop",
  "Deep Ensembles",
  "MC Dropout",
  "Laplace Approx.",
  "Deterministic MLP",
];

interface Props {
  externalDataset?: DataPoint1D[] | null;
  onSavedNotice?: (msg: string) => void;
}

export default function BdlPlayground({ externalDataset, onSavedNotice }: Props) {
  const [points, setPoints] = useState<DataPoint1D[]>(() => generateDefault1DDataset(38, 1.0, 42));
  const [hp, setHp] = useState<BdlHyperparams>({
    method: "Bayes by Backprop",
    hiddenUnits: 14,
    epochs: 320,
    learningRate: 0.015,
    mcSamples: 50,
    dropoutRate: 0.15,
    klWeight: 0.4,
    priorSigma: 1.0,
    ensembleSize: 6,
  });

  const [result, setResult] = useState<RegressionRunResult | null>(null);
  const [running, setRunning] = useState(false);
  const [probeX, setProbeX] = useState<number>(0.2); // Inside data gap!
  const [expName, setExpName] = useState("Thí nghiệm BDL 1D — Khoảng trống & OOD");
  const [author, setAuthor] = useState("Trương Hoàng Hiệp");
  const [toast, setToast] = useState<string | null>(null);

  useEffect(() => {
    if (externalDataset && externalDataset.length >= 4) {
      setPoints(externalDataset);
    }
  }, [externalDataset]);

  // Initial run on mount
  useEffect(() => {
    const res = runLiveRegressionExperiment(points, hp);
    setResult(res);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const showToast = (msg: string) => {
    setToast(msg);
    onSavedNotice?.(msg);
    setTimeout(() => setToast(null), 3500);
  };

  const handleRun = () => {
    setRunning(true);
    setTimeout(() => {
      const res = runLiveRegressionExperiment(points, hp);
      setResult(res);
      setRunning(false);
    }, 30);
  };

  const handleResetData = (noise = 1.0) => {
    const fresh = generateDefault1DDataset(38, noise, Math.floor(Math.random() * 10000));
    setPoints(fresh);
    setResult(runLiveRegressionExperiment(fresh, hp));
  };

  const handleAddProbePoint = () => {
    const y = Number((trueFunction1D(probeX) + (Math.random() - 0.5) * 0.25).toFixed(3));
    const next = [...points, { x: Number(probeX.toFixed(3)), y }].sort((a, b) => a.x - b.x);
    setPoints(next);
    setResult(runLiveRegressionExperiment(next, hp));
    showToast(`Đã thêm điểm dữ liệu (${probeX.toFixed(2)}, ${y.toFixed(2)}) và cập nhật hậu nghiệm!`);
  };

  const handleSaveExperiment = async () => {
    if (!result) return;
    await addExperiment({
      name: expName.trim() || `Thí nghiệm ${hp.method}`,
      method: hp.method,
      scenario: "Playground 1D Heteroscedastic + Gap + OOD",
      author,
      hyperparams: hp,
      metrics: result.metrics,
      notes: `Số điểm dữ liệu: ${points.length}`,
      createdAt: new Date().toISOString(),
    });
    showToast("Đã lưu phiên thực nghiệm vào cơ sở dữ liệu Firebase Firestore!");
  };

  const handleSaveDataset = async () => {
    await addDataset({
      title: `Dataset 1D (${points.length} mẫu) - ${new Date().toLocaleTimeString("vi-VN")}`,
      taskType: "regression_1d",
      description: "Tập dữ liệu hồi quy phi tuyến dị phương sai có vùng thiếu dữ liệu",
      points1D: points,
      noiseLevel: 1.0,
      createdAt: new Date().toISOString(),
    });
    showToast("Đã lưu tập dữ liệu tùy chỉnh vào collection `datasets`!");
  };

  // Evaluate probe point on current model curve
  const probeEval = result
    ? result.curve.reduce((best, cur) =>
        Math.abs(cur.x - probeX) < Math.abs(best.x - probeX) ? cur : best
      )
    : null;
  const isProbeOod = probeEval
    ? probeEval.epistemicStd > Math.max(0.18, (result?.metrics.epistemicId || 0.05) * 2.1)
    : false;

  const handleLogPrediction = async () => {
    if (!probeEval) return;
    await addPredictionLog({
      experimentName: expName,
      method: hp.method,
      inputX: Number(probeX.toFixed(3)),
      meanPred: probeEval.mean,
      aleatoricStd: probeEval.aleatoricStd,
      epistemicStd: probeEval.epistemicStd,
      totalStd: probeEval.totalStd,
      isOodFlag: isProbeOod,
      createdAt: new Date().toISOString(),
    });
    showToast("Đã ghi nhật ký suy luận Bayes vào collection `predictions`!");
  };

  // Merge scatter points onto chart data for Recharts ComposedChart
  const chartData = result
    ? result.curve.map((c) => ({
        ...c,
        totalBand: [c.lower95, c.upper95] as [number, number],
        aleatoricBand: [c.lowerAleatoric, c.upperAleatoric] as [number, number],
      }))
    : [];

  return (
    <div className="space-y-5">
      {toast && (
        <div className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs font-medium shadow-sm">
          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>{toast}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Control Panel */}
        <div className="lg:col-span-4 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-bold text-slate-900 text-base">Cấu hình Mô hình BDL</h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200">
              Live Engine (TS)
            </span>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1.5">
              Phương pháp Học sâu Bayes
            </label>
            <div className="grid grid-cols-1 gap-1.5">
              {METHODS.map((m) => (
                <button
                  key={m}
                  onClick={() => setHp({ ...hp, method: m })}
                  className={`text-left px-3 py-2 rounded-lg text-xs font-medium border transition ${
                    hp.method === m
                      ? "bg-blue-600 text-white border-blue-600 shadow-sm"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <div className="flex justify-between text-[11px] font-medium mb-1">
                <span>Số nút ẩn H</span>
                <span className="font-mono">{hp.hiddenUnits}</span>
              </div>
              <input
                type="range"
                min={8}
                max={24}
                step={2}
                value={hp.hiddenUnits}
                onChange={(e) => setHp({ ...hp, hiddenUnits: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
            </div>
            <div>
              <div className="flex justify-between text-[11px] font-medium mb-1">
                <span>Epochs</span>
                <span className="font-mono">{hp.epochs}</span>
              </div>
              <input
                type="range"
                min={120}
                max={600}
                step={40}
                value={hp.epochs}
                onChange={(e) => setHp({ ...hp, epochs: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
            </div>

            {(hp.method === "MC Dropout" || hp.method === "Bayes by Backprop") && (
              <div>
                <div className="flex justify-between text-[11px] font-medium mb-1">
                  <span>Mẫu MC (T)</span>
                  <span className="font-mono">{hp.mcSamples}</span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={120}
                  step={10}
                  value={hp.mcSamples}
                  onChange={(e) => setHp({ ...hp, mcSamples: Number(e.target.value) })}
                  className="w-full accent-blue-600"
                />
              </div>
            )}

            {hp.method === "MC Dropout" && (
              <div>
                <div className="flex justify-between text-[11px] font-medium mb-1">
                  <span>Dropout p</span>
                  <span className="font-mono">{hp.dropoutRate.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.4}
                  step={0.05}
                  value={hp.dropoutRate}
                  onChange={(e) => setHp({ ...hp, dropoutRate: Number(e.target.value) })}
                  className="w-full accent-blue-600"
                />
              </div>
            )}

            {hp.method === "Bayes by Backprop" && (
              <>
                <div>
                  <div className="flex justify-between text-[11px] font-medium mb-1">
                    <span>Trọng số KL β</span>
                    <span className="font-mono">{hp.klWeight.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={1.5}
                    step={0.05}
                    value={hp.klWeight}
                    onChange={(e) => setHp({ ...hp, klWeight: Number(e.target.value) })}
                    className="w-full accent-emerald-600"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-[11px] font-medium mb-1">
                    <span>Prior σ_p</span>
                    <span className="font-mono">{hp.priorSigma.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.1}
                    value={hp.priorSigma}
                    onChange={(e) => setHp({ ...hp, priorSigma: Number(e.target.value) })}
                    className="w-full accent-emerald-600"
                  />
                </div>
              </>
            )}

            {hp.method === "Laplace Approx." && (
              <div className="col-span-2">
                <div className="flex justify-between text-[11px] font-medium mb-1">
                  <span>Độ lệch chuẩn tiên nghiệm σ_p (τ = 1/σ_p²)</span>
                  <span className="font-mono">{hp.priorSigma.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.4}
                  max={2.5}
                  step={0.1}
                  value={hp.priorSigma}
                  onChange={(e) => setHp({ ...hp, priorSigma: Number(e.target.value) })}
                  className="w-full accent-amber-600"
                />
              </div>
            )}

            {hp.method === "Deep Ensembles" && (
              <div className="col-span-2">
                <div className="flex justify-between text-[11px] font-medium mb-1">
                  <span>Số thành viên Ensemble (M)</span>
                  <span className="font-mono">{hp.ensembleSize}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={10}
                  step={1}
                  value={hp.ensembleSize}
                  onChange={(e) => setHp({ ...hp, ensembleSize: Number(e.target.value) })}
                  className="w-full accent-red-600"
                />
              </div>
            )}
          </div>

          <div className="flex gap-2 pt-2">
            <button
              onClick={handleRun}
              disabled={running}
              className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shadow-sm transition disabled:opacity-60"
            >
              <Play className="w-4 h-4" />
              {running ? "Đang huấn luyện..." : "Huấn luyện & Suy luận"}
            </button>
            <button
              onClick={() => handleResetData(1.0)}
              title="Tạo lại bộ dữ liệu mẫu"
              className="px-3 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium transition"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          {/* Save to Firebase Firestore */}
          <div className="pt-3 border-t border-slate-200 space-y-2">
            <div className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-amber-600" />
              Lưu trữ Firebase Firestore
            </div>
            <input
              type="text"
              value={expName}
              onChange={(e) => setExpName(e.target.value)}
              placeholder="Tên phiên thực nghiệm..."
              className="w-full px-3 py-1.5 rounded-lg border border-slate-300 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <select
              value={author}
              onChange={(e) => setAuthor(e.target.value)}
              className="w-full px-3 py-1.5 rounded-lg border border-slate-300 text-xs bg-white"
            >
              <option value="Trương Hoàng Hiệp">Trương Hoàng Hiệp (26CH0000025)</option>
              <option value="Cao Tiến Lập">Cao Tiến Lập (26CH0000037)</option>
              <option value="Trần Xuân Trường">Trần Xuân Trường (26CH0000018)</option>
            </select>
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={handleSaveExperiment}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-medium"
              >
                <Save className="w-3.5 h-3.5" /> Lưu thí nghiệm
              </button>
              <button
                onClick={handleSaveDataset}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-900 text-white text-xs font-medium"
              >
                <Database className="w-3.5 h-3.5" /> Lưu Dataset
              </button>
            </div>
          </div>
        </div>

        {/* Interactive Visualization Panel */}
        <div className="lg:col-span-8 space-y-4">
          {/* Metric cards */}
          {result && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-white rounded-xl border border-slate-200 p-3 shadow-sm">
                <div className="text-[11px] text-slate-500">RMSE (In-Dist)</div>
                <div className="text-lg font-bold text-slate-900 font-mono">
                  {result.metrics.rmseId.toFixed(3)}
                </div>
                <div className="text-[10px] text-slate-500">NLL: {result.metrics.nllId.toFixed(3)}</div>
              </div>
              <div className="bg-white rounded-xl border border-slate-200 p-3 shadow-sm">
                <div className="text-[11px] text-slate-500">Bao phủ 95% (PICP)</div>
                <div className="text-lg font-bold text-blue-700 font-mono">
                  {(result.metrics.picp95 * 100).toFixed(1)}%
                </div>
                <div className="text-[10px] text-slate-500">Mục tiêu chuẩn: ~95%</div>
              </div>
              <div className="bg-white rounded-xl border border-slate-200 p-3 shadow-sm">
                <div className="text-[11px] text-slate-500">Tỷ số Epistemic OOD/ID</div>
                <div className="text-lg font-bold text-emerald-700 font-mono">
                  {result.metrics.epistemicRatioOodId}×
                </div>
                <div className="text-[10px] text-slate-500">
                  Gap σ_e: {result.metrics.epistemicGap.toFixed(3)}
                </div>
              </div>
              <div className="bg-white rounded-xl border border-slate-200 p-3 shadow-sm">
                <div className="text-[11px] text-slate-500">Thời gian huấn luyện</div>
                <div className="text-lg font-bold text-slate-900 font-mono">
                  {result.metrics.trainTimeMs} ms
                </div>
                <div className="text-[10px] text-slate-500">Số điểm: {points.length} mẫu</div>
              </div>
            </div>
          )}

          {/* Main Uncertainty Chart */}
          <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="font-bold text-sm text-slate-900">
                  Dự đoán Hậu nghiệm &amp; Phân tách Độ bất định ({hp.method})
                </h3>
                <p className="text-[11px] text-slate-500">
                  Vùng vàng: khoảng trống dữ liệu (-0.4, 0.8) | Vùng đỏ nhạt: ngoại suy OOD (&lt;-2.5 hoặc &gt;2.6)
                </p>
              </div>
              <div className="flex items-center gap-3 text-[11px]">
                <span className="flex items-center gap-1">
                  <span className="w-3 h-2 rounded bg-blue-500/30 inline-block border border-blue-500" />
                  ±1.96σ tổng
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-3 h-2 rounded bg-emerald-500/40 inline-block" />
                  ±1.96σ aleatoric
                </span>
              </div>
            </div>

            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 8, right: 14, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <ReferenceArea x1={-0.4} x2={0.8} fill="#fef3c7" fillOpacity={0.55} />
                  <ReferenceArea x1={-3.8} x2={-2.5} fill="#fee2e2" fillOpacity={0.45} />
                  <ReferenceArea x1={2.6} x2={3.8} fill="#fee2e2" fillOpacity={0.45} />
                  <XAxis dataKey="x" type="number" domain={[-3.8, 3.8]} tick={{ fontSize: 11 }} />
                  <YAxis domain={[-2.6, 2.8]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Area
                    type="monotone"
                    dataKey="totalBand"
                    name="Khoảng 95% Tổng"
                    stroke="none"
                    fill="#3b82f6"
                    fillOpacity={0.22}
                  />
                  <Area
                    type="monotone"
                    dataKey="aleatoricBand"
                    name="Khoảng 95% Aleatoric"
                    stroke="none"
                    fill="#10b981"
                    fillOpacity={0.32}
                  />
                  <Line
                    type="monotone"
                    dataKey="yTrue"
                    name="Hàm thật f(x)"
                    stroke="#0f172a"
                    strokeDasharray="4 4"
                    dot={false}
                    strokeWidth={1.4}
                  />
                  <Line
                    type="monotone"
                    dataKey="mean"
                    name="Kỳ vọng dự đoán μ(x)"
                    stroke="#1d4ed8"
                    dot={false}
                    strokeWidth={2.3}
                  />
                  <Scatter data={points} dataKey="y" name="Dữ liệu quan sát" fill="#0f172a" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Interactive OOD Probe + Loss Curve */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="font-bold text-xs text-slate-900">
                  Kiểm thử điểm đầu vào &amp; Cảnh báo OOD
                </h4>
                {isProbeOod ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-red-100 text-red-700">
                    <AlertTriangle className="w-3 h-3" /> Cảnh báo OOD / Thiếu dữ liệu
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 text-emerald-700">
                    <CheckCircle2 className="w-3 h-3" /> Trong phân phối (ID)
                  </span>
                )}
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span>Điểm truy vấn x*</span>
                  <span className="font-mono font-bold text-blue-700">{probeX.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-3.6}
                  max={3.6}
                  step={0.1}
                  value={probeX}
                  onChange={(e) => setProbeX(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </div>
              {probeEval && (
                <div className="grid grid-cols-3 gap-2 text-center bg-slate-50 p-2.5 rounded-xl border border-slate-200 text-xs">
                  <div>
                    <div className="text-[10px] text-slate-500">Kỳ vọng μ(x*)</div>
                    <div className="font-mono font-bold">{probeEval.mean.toFixed(3)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">σ_aleatoric</div>
                    <div className="font-mono font-bold text-emerald-700">
                      {probeEval.aleatoricStd.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">σ_epistemic</div>
                    <div className="font-mono font-bold text-red-600">
                      {probeEval.epistemicStd.toFixed(3)}
                    </div>
                  </div>
                </div>
              )}
              <div className="grid grid-cols-2 gap-2">
                <button
                  onClick={handleAddProbePoint}
                  className="flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-blue-50 hover:bg-blue-100 text-blue-800 border border-blue-200 text-[11px] font-semibold"
                >
                  <PlusCircle className="w-3.5 h-3.5" /> Thêm mẫu tại x*
                </button>
                <button
                  onClick={handleLogPrediction}
                  className="flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-amber-50 hover:bg-amber-100 text-amber-900 border border-amber-200 text-[11px] font-semibold"
                >
                  <Database className="w-3.5 h-3.5" /> Ghi log Firestore
                </button>
              </div>
            </div>

            <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
              <h4 className="font-bold text-xs text-slate-900 mb-2">
                Hội tụ hàm mục tiêu (NLL / Negative ELBO)
              </h4>
              <div className="h-40">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={result?.lossHistory || []} margin={{ top: 5, right: 8, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Line
                      type="monotone"
                      dataKey="loss"
                      name="Loss / -ELBO"
                      stroke="#2563eb"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
