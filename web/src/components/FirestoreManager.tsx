"use client";

import React, { useEffect, useState } from "react";
import {
  Database,
  Trash2,
  UploadCloud,
  CheckCircle2,
  Settings2,
  Play,
  AlertTriangle,
  RefreshCw,
} from "lucide-react";
import {
  addDataset,
  addExperiment,
  clearRuntimeFirebaseConfig,
  FirebaseConfigInput,
  getFirebaseStatus,
  removeDataset,
  removeExperiment,
  removePredictionLog,
  saveRuntimeFirebaseConfig,
  subscribeDatasets,
  subscribeExperiments,
  subscribePredictions,
} from "@/lib/firebase";
import {
  DataPoint1D,
  DatasetRecord,
  ExperimentRecord,
  PredictionLogRecord,
} from "@/lib/types";
import { generateDefault1DDataset } from "@/lib/bdl-engine";

interface Props {
  onLoadDatasetToPlayground: (pts: DataPoint1D[]) => void;
}

export default function FirestoreManager({ onLoadDatasetToPlayground }: Props) {
  const [status, setStatus] = useState(getFirebaseStatus());
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [predictions, setPredictions] = useState<PredictionLogRecord[]>([]);
  const [dbError, setDbError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [showConfig, setShowConfig] = useState(false);

  const [cfg, setCfg] = useState<FirebaseConfigInput>({
    apiKey: "",
    authDomain: "",
    projectId: "",
    storageBucket: "",
    messagingSenderId: "",
    appId: "",
  });

  useEffect(() => {
    setStatus(getFirebaseStatus());
    const unsub1 = subscribeExperiments(setExperiments, setDbError);
    const unsub2 = subscribeDatasets(setDatasets, setDbError);
    const unsub3 = subscribePredictions(setPredictions, setDbError);
    return () => {
      unsub1();
      unsub2();
      unsub3();
    };
  }, [status.connected, status.projectId]);

  const flash = (msg: string) => {
    setNotice(msg);
    setTimeout(() => setNotice(null), 4000);
  };

  const handleConnectFirebase = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cfg.apiKey || !cfg.projectId) return;
    const ok = await saveRuntimeFirebaseConfig({
      ...cfg,
      authDomain: cfg.authDomain || `${cfg.projectId}.firebaseapp.com`,
      storageBucket: cfg.storageBucket || `${cfg.projectId}.firebasestorage.app`,
    });
    if (ok) {
      setDbError(null);
      setStatus(getFirebaseStatus());
      setShowConfig(false);
      flash(`Đã kết nối thành công với Firebase Cloud Firestore (${cfg.projectId})!`);
    }
  };

  const handleDisconnect = async () => {
    await clearRuntimeFirebaseConfig();
    setStatus(getFirebaseStatus());
    flash("Đã ngắt kết nối cấu hình runtime.");
  };

  const handleSeedBenchmarks = async () => {
    try {
      const res = await fetch("/data/benchmark_results.json");
      const json = await res.json();
      const s1 = json.scenario_1_regression.metrics;
      for (const method of Object.keys(s1)) {
        const m = s1[method];
        await addExperiment({
          name: `Benchmark Chuẩn KB1 — ${method}`,
          method: method as ExperimentRecord["method"],
          scenario: "Kịch bản 1: Hồi quy dị phương sai + Gap + OOD",
          author: "Nhóm CH14.2.CNTT (EPU)",
          hyperparams: { hiddenUnits: 32, epochs: 900 },
          metrics: {
            rmseId: Number(m.id.rmse.toFixed(4)),
            nllId: Number(m.id.nll.toFixed(4)),
            picp95: Number(m.id.picp_95.toFixed(4)),
            epistemicRatioOodId: Number(m.epistemic_ratio_ood_id.toFixed(2)),
          },
          notes: "Đồng bộ từ bộ thực nghiệm Python chuẩn",
          createdAt: new Date().toISOString(),
        });
      }
      await addDataset({
        title: "EPU Benchmark 1D Heteroscedastic (76 mẫu)",
        taskType: "regression_1d",
        description: "Hai cụm dữ liệu có khoảng trống (-0.4, 0.8) và vùng ngoại suy OOD",
        points1D: generateDefault1DDataset(38, 1.0, 42),
        noiseLevel: 1.0,
        createdAt: new Date().toISOString(),
      });
      flash("Đã đồng bộ 5 bản ghi thực nghiệm chuẩn và 1 tập dữ liệu vào cơ sở dữ liệu!");
    } catch (err) {
      setDbError(String(err));
    }
  };

  return (
    <div className="space-y-5">
      {/* Status Banner */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <div
            className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${
              status.connected
                ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                : "bg-amber-50 text-amber-700 border border-amber-200"
            }`}
          >
            <Database className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-bold text-slate-900 text-base">
                Quản lý Cơ sở dữ liệu Firebase Cloud Firestore
              </h2>
              {status.connected ? (
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-800">
                  Live Firestore ({status.projectId})
                </span>
              ) : (
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-100 text-amber-800">
                  Chế độ Bộ nhớ Cục bộ (Chưa gắn Firebase Key)
                </span>
              )}
            </div>
            <p className="text-xs text-slate-600 mt-1">
              Quản lý thời gian thực 3 collection: <code className="bg-slate-100 px-1 rounded">experiments</code>,{" "}
              <code className="bg-slate-100 px-1 rounded">datasets</code> và{" "}
              <code className="bg-slate-100 px-1 rounded">predictions</code> thông qua Firebase SDK v11.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            onClick={handleSeedBenchmarks}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shadow-sm"
          >
            <UploadCloud className="w-4 h-4" /> Đồng bộ Benchmark vào DB
          </button>
          <button
            onClick={() => setShowConfig(!showConfig)}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-semibold"
          >
            <Settings2 className="w-4 h-4" /> Cấu hình Firebase
          </button>
        </div>
      </div>

      {notice && (
        <div className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs font-medium">
          <CheckCircle2 className="w-4 h-4 text-emerald-600" />
          <span>{notice}</span>
        </div>
      )}

      {dbError && (
        <div className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-red-50 border border-red-200 text-red-900 text-xs">
          <AlertTriangle className="w-4 h-4 text-red-600" />
          <span>Lỗi Firestore: {dbError}</span>
        </div>
      )}

      {/* Runtime Firebase Configuration Panel */}
      {showConfig && (
        <form
          onSubmit={handleConnectFirebase}
          className="bg-slate-900 text-white rounded-2xl p-5 space-y-3 border border-slate-700"
        >
          <div className="flex items-center justify-between">
            <h3 className="font-bold text-sm">Kết nối nhanh Firebase Project (Client Web SDK)</h3>
            {status.source === "runtime" && (
              <button
                type="button"
                onClick={handleDisconnect}
                className="text-xs text-red-300 hover:underline"
              >
                Ngắt kết nối runtime
              </button>
            )}
          </div>
          <p className="text-xs text-slate-300">
            Khi triển khai trên Vercel, khuyến nghị cấu hình biến môi trường{" "}
            <code className="text-blue-300">NEXT_PUBLIC_FIREBASE_*</code>. Bạn cũng có thể nhập trực tiếp thông số dự án Firebase tại đây để kiểm thử ngay:
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <input
              required
              placeholder="apiKey (AIza...)"
              value={cfg.apiKey}
              onChange={(e) => setCfg({ ...cfg, apiKey: e.target.value })}
              className="px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-white"
            />
            <input
              required
              placeholder="projectId (vd: epu-bdl-lab)"
              value={cfg.projectId}
              onChange={(e) => setCfg({ ...cfg, projectId: e.target.value })}
              className="px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-white"
            />
            <input
              placeholder="appId (1:...:web:...)"
              value={cfg.appId}
              onChange={(e) => setCfg({ ...cfg, appId: e.target.value })}
              className="px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-white"
            />
          </div>
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Lưu &amp; Kết nối Firestore
          </button>
        </form>
      )}

      {/* Collection 1: Experiments */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-bold text-sm text-slate-900">
            1. Collection <code className="text-blue-700">experiments</code> ({experiments.length} bản ghi)
          </h3>
        </div>
        {experiments.length === 0 ? (
          <div className="text-xs text-slate-500 py-6 text-center bg-slate-50 rounded-xl border border-dashed border-slate-200">
            Chưa có phiên thực nghiệm nào. Nhấn &ldquo;Đồng bộ Benchmark vào DB&rdquo; hoặc lưu từ Phòng thí nghiệm BDL.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50">
                  <th className="py-2 px-3">Tên phiên thực nghiệm</th>
                  <th className="py-2 px-3">Mô hình</th>
                  <th className="py-2 px-3">Học viên</th>
                  <th className="py-2 px-3">RMSE</th>
                  <th className="py-2 px-3">NLL</th>
                  <th className="py-2 px-3">PICP 95%</th>
                  <th className="py-2 px-3">OOD/ID σ_e</th>
                  <th className="py-2 px-3 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp) => (
                  <tr key={exp.id} className="border-b border-slate-100 hover:bg-slate-50">
                    <td className="py-2 px-3 font-medium text-slate-900">{exp.name}</td>
                    <td className="py-2 px-3">
                      <span className="px-2 py-0.5 rounded bg-blue-50 text-blue-800 font-medium">
                        {exp.method}
                      </span>
                    </td>
                    <td className="py-2 px-3 text-slate-600">{exp.author}</td>
                    <td className="py-2 px-3 font-mono">{exp.metrics?.rmseId?.toFixed(3) ?? "—"}</td>
                    <td className="py-2 px-3 font-mono">{exp.metrics?.nllId?.toFixed(3) ?? "—"}</td>
                    <td className="py-2 px-3 font-mono">
                      {exp.metrics?.picp95 != null ? `${(exp.metrics.picp95 * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td className="py-2 px-3 font-mono font-bold text-emerald-700">
                      {exp.metrics?.epistemicRatioOodId != null ? `${exp.metrics.epistemicRatioOodId}×` : "—"}
                    </td>
                    <td className="py-2 px-3 text-right">
                      <button
                        onClick={() => removeExperiment(exp.id)}
                        className="p-1 text-slate-400 hover:text-red-600"
                        title="Xóa bản ghi"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Collection 2 & 3 side-by-side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <h3 className="font-bold text-sm text-slate-900 mb-3">
            2. Collection <code className="text-emerald-700">datasets</code> ({datasets.length})
          </h3>
          {datasets.length === 0 ? (
            <div className="text-xs text-slate-500 py-5 text-center bg-slate-50 rounded-xl border border-dashed border-slate-200">
              Chưa có tập dữ liệu nào được lưu.
            </div>
          ) : (
            <div className="space-y-2">
              {datasets.map((ds) => (
                <div
                  key={ds.id}
                  className="flex items-center justify-between p-3 rounded-xl bg-slate-50 border border-slate-200"
                >
                  <div>
                    <div className="text-xs font-semibold text-slate-900">{ds.title}</div>
                    <div className="text-[11px] text-slate-500">
                      {ds.points1D?.length || 0} điểm • {ds.description}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {ds.points1D && (
                      <button
                        onClick={() => onLoadDatasetToPlayground(ds.points1D!)}
                        className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-blue-600 text-white text-[11px] font-medium"
                      >
                        <Play className="w-3 h-3" /> Nạp
                      </button>
                    )}
                    <button
                      onClick={() => removeDataset(ds.id)}
                      className="p-1.5 text-slate-400 hover:text-red-600"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <h3 className="font-bold text-sm text-slate-900 mb-3">
            3. Collection <code className="text-amber-700">predictions</code> ({predictions.length})
          </h3>
          {predictions.length === 0 ? (
            <div className="text-xs text-slate-500 py-5 text-center bg-slate-50 rounded-xl border border-dashed border-slate-200">
              Chưa có nhật ký suy luận nào. Dùng thanh kiểm thử x* trong Phòng thí nghiệm BDL để ghi log.
            </div>
          ) : (
            <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
              {predictions.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between p-2.5 rounded-xl bg-slate-50 border border-slate-200 text-xs"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-bold">x*={p.inputX}</span>
                      <span className="text-slate-600">{p.method}</span>
                      {p.isOodFlag ? (
                        <span className="px-1.5 py-0.5 rounded bg-red-100 text-red-700 text-[10px] font-semibold">
                          OOD ALERT
                        </span>
                      ) : (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-700 text-[10px] font-semibold">
                          ID
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                      μ={p.meanPred.toFixed(3)} | σ_a={p.aleatoricStd.toFixed(3)} | σ_e={p.epistemicStd.toFixed(3)}
                    </div>
                  </div>
                  <button
                    onClick={() => removePredictionLog(p.id)}
                    className="p-1 text-slate-400 hover:text-red-600"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
