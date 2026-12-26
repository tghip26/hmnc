import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Học sâu Bayes (BDL) — Phòng thí nghiệm Thực nghiệm | Trường Đại học Điện lực",
  description:
    "Hệ thống nghiên cứu và thực nghiệm Học sâu Bayes (Bayesian Deep Learning) — Học phần CNTT007, Lớp CH14.2.CNTT, Khoa Điện toán và Công nghệ số năng lượng, Trường Đại học Điện lực.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi">
      <body className="antialiased min-h-screen bg-slate-50 text-slate-900">
        {children}
      </body>
    </html>
  );
}
