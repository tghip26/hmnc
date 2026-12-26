# Học sâu Bayes (Bayesian Deep Learning) — Nghiên cứu & Hệ thống Thực nghiệm

**Trường Đại học Điện lực (EPU)** — *Khoa Điện toán và Công nghệ số năng lượng*  
**Học phần:** CNTT007 – Học máy hiện đại (Trình độ Thạc sĩ)  
**Lớp:** CH14.2.CNTT  
**Nhóm học viên thực hiện:**
- **Trương Hoàng Hiệp** — Mã học viên: `26CH0000025`
- **Cao Tiến Lập** — Mã học viên: `26CH0000037`
- **Trần Xuân Trường** — Mã học viên: `26CH0000018`

---

## Cấu trúc dự án

```text
HocMayNC/
├── experiments/                    # Hệ thống thực nghiệm khoa học bằng Python (NumPy/SciPy)
│   ├── bdl_models.py               # Cài đặt từ đầu 5 mô hình BDL (đạo hàm giải tích kiểm chứng < 1e-7)
│   ├── run_experiments.py          # Chạy 4 kịch bản + bài toán phụ tải điện + Ablation, xuất JSON & 16 hình 300 DPI
│   ├── results/benchmark_results.json
│   └── requirements.txt
├── web/                            # Ứng dụng Web Next.js + TypeScript + Tailwind + Firebase Firestore (Deploy Vercel)
│   ├── src/lib/bdl-engine.ts       # Engine huấn luyện & suy luận BDL thời gian thực trên trình duyệt
│   ├── src/lib/firebase.ts         # Kết nối Cloud Firestore (CRUD realtime cho experiments, datasets, predictions)
│   ├── src/components/             # TheoryExplorer, BdlPlayground, BenchmarkDashboard, FirestoreManager
│   ├── firestore.rules             # Quy tắc bảo mật Firestore
│   └── .env.example                # Mẫu biến môi trường Firebase
└── report/                         # Báo cáo Thạc sĩ 60 trang chuẩn Trường Đại học Điện lực
    ├── figures/                    # 16 biểu đồ khoa học 300 DPI (không chứa tiêu đề trong ảnh)
    ├── generate_report.py          # Mã nguồn sinh báo cáo chuẩn EPU
    └── BaoCao_ChuyenDe_HocSauBayes_EPU.docx
```

## 1. Chạy lại toàn bộ thực nghiệm Python

```bash
pip install -r experiments/requirements.txt
python experiments/bdl_models.py          # Kiểm chứng đạo hàm giải tích (< 1e-7)
python experiments/run_experiments.py     # Chạy toàn bộ 4 kịch bản + Ablation
```

## 2. Chạy ứng dụng Web cục bộ & Cấu hình Firebase Firestore

```bash
cd web
cp .env.example .env.local
# Điền thông số Firebase Project (NEXT_PUBLIC_FIREBASE_*) vào .env.local
npm install
npm run dev
```

## 3. Triển khai lên Vercel

1. Đẩy mã nguồn lên GitHub Repository.
2. Trong Vercel Dashboard → **Import Project** → chọn thư mục gốc (Root Directory) là `web`.
3. Thêm các biến môi trường `NEXT_PUBLIC_FIREBASE_*` từ Firebase Console → **Deploy**.
