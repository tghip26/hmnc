"use client";

import React, { useState } from "react";
import { BookOpen, FlaskConical, BarChart3, Database } from "lucide-react";
import TheoryExplorer from "@/components/TheoryExplorer";
import BdlPlayground from "@/components/BdlPlayground";
import BenchmarkDashboard from "@/components/BenchmarkDashboard";
import FirestoreManager from "@/components/FirestoreManager";
import { DataPoint1D } from "@/lib/types";

type TabId = "overview" | "playground" | "benchmarks" | "firestore";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [loadedDataset, setLoadedDataset] = useState<DataPoint1D[] | null>(null);

  const handleLoadDataset = (pts: DataPoint1D[]) => {
    setLoadedDataset(pts);
    setActiveTab("playground");
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-slate-900 text-white font-serif font-bold flex items-center justify-center text-sm shadow-sm">
              EPU
            </div>
            <div>
              <div className="font-bold text-slate-900 text-sm leading-tight">
                Bayesian Deep Learning Lab
              </div>
              <div className="text-[11px] text-slate-500">
                CNTT007 • CH14.2.CNTT • ĐH Điện lực
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 overflow-x-auto">
            {[
              { id: "overview", label: "Tổng quan & Lý thuyết", icon: BookOpen },
              { id: "playground", label: "Phòng thí nghiệm BDL", icon: FlaskConical },
              { id: "benchmarks", label: "Kết quả 4 Kịch bản", icon: BarChart3 },
              { id: "firestore", label: "CSDL Firebase", icon: Database },
            ].map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id as TabId)}
                  className={`flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition ${
                    active
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "overview" && <TheoryExplorer />}
        {activeTab === "playground" && <BdlPlayground externalDataset={loadedDataset} />}
        {activeTab === "benchmarks" && <BenchmarkDashboard />}
        {activeTab === "firestore" && (
          <FirestoreManager onLoadDatasetToPlayground={handleLoadDataset} />
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <div>
            Trường Đại học Điện lực — Khoa Điện toán và Công nghệ số năng lượng (Lớp CH14.2.CNTT)
          </div>
          <div>
            Trương Hoàng Hiệp • Cao Tiến Lập • Trần Xuân Trường — Vercel + Firebase Firestore
          </div>
        </div>
      </footer>
    </div>
  );
}
