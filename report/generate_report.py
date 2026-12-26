"""
Master Builder for EPU Master's Seminar Report (~60 pages):
"Chuyên đề 1: Học sâu Bayes (Bayesian Deep Learning)"
Trường Đại học Điện lực - Khoa Điện toán và Công nghệ số năng lượng - Lớp CH14.2.CNTT.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

REPORT_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPORT_DIR.parent
FIGURES_DIR = REPORT_DIR / "figures"
RESULTS_JSON = ROOT_DIR / "experiments" / "results" / "benchmark_results.json"
OUT_DOCX = REPORT_DIR / "BaoCao_ChuyenDe_HocSauBayes_EPU.docx"

sys.path.insert(0, str(REPORT_DIR))

from epu_styles import (
    configure_epu_document,
    set_cover_page_border,
    add_new_section,
    add_chapter,
    add_body,
    add_epu_table,
    add_toc_field,
    _set_run_font,
    _set_table_borders_none,
    _set_cell_no_shading,
    _set_cell_margins,
)
from chapters_1_2 import build_intro_and_ch1_ch2
from chapters_3_4 import build_ch3_ch4_and_backmatter


def add_centered_line(doc, text: str, size_pt: float = 14, bold: bool = False, italic: bool = False, sb: float = 0, sa: float = 4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    r = p.add_run(text)
    _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
    return p


def build_cover_page(doc, is_sub_cover: bool = False) -> None:
    add_centered_line(doc, "BỘ CÔNG THƯƠNG", size_pt=14, bold=True, sb=0, sa=2)
    add_centered_line(doc, "TRƯỜNG ĐẠI HỌC ĐIỆN LỰC", size_pt=15, bold=True, sb=0, sa=2)
    add_centered_line(doc, "KHOA ĐIỆN TOÁN VÀ CÔNG NGHỆ SỐ NĂNG LƯỢNG", size_pt=13, bold=True, sb=0, sa=4)
    add_centered_line(doc, "───────────── o0o ─────────────", size_pt=12, bold=False, sb=0, sa=26)

    add_centered_line(doc, "BÁO CÁO CHUYÊN ĐỀ THẠC SĨ", size_pt=17.5, bold=True, sb=8, sa=4)
    add_centered_line(doc, "HỌC PHẦN: CNTT007 – HỌC MÁY HIỆN ĐẠI", size_pt=13.5, bold=True, sb=0, sa=22)

    add_centered_line(doc, "CHUYÊN ĐỀ 1:", size_pt=13.5, bold=True, sb=4, sa=4)
    add_centered_line(
        doc,
        "HỌC SÂU BAYES (BAYESIAN DEEP LEARNING):\nNỀN TẢNG TOÁN HỌC, THUẬT TOÁN SUY LUẬN VÀ\nHỆ THỐNG THỰC NGHIỆM ĐỊNH LƯỢNG ĐỘ BẤT ĐỊNH",
        size_pt=15.5,
        bold=True,
        sb=0,
        sa=28,
    )

    # Borderless uncolored clean info table
    rows = [
        ("Trình độ đào tạo:", "Thạc sĩ"),
        ("Lớp học phần:", "CH14.2.CNTT"),
        ("Khoa quản lý:", "Khoa Điện toán và Công nghệ số năng lượng"),
        ("Nhóm học viên thực hiện:", "1. Trương Hoàng Hiệp – MSV: 26CH0000025\n2. Cao Tiến Lập – MSV: 26CH0000037\n3. Trần Xuân Trường – MSV: 26CH0000018"),
    ]
    if is_sub_cover:
        rows.append(("Giảng viên phụ trách:", ".................................................................."))

    tbl = doc.add_table(rows=len(rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders_none(tbl)
    col_w = [Cm(5.0), Cm(10.2)]
    for i, (k, v) in enumerate(rows):
        row = tbl.rows[i]
        for j, txt in enumerate((k, v)):
            c = row.cells[j]
            c.width = col_w[j]
            _set_cell_no_shading(c)
            _set_cell_margins(c, top=55, bottom=55, left=50, right=50)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.3
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(txt)
            _set_run_font(r, size_pt=12.5, bold=(j == 0))

    spacer_pt = 60 if not is_sub_cover else 32
    add_centered_line(doc, "HÀ NỘI, THÁNG 12 NĂM 2026", size_pt=13.5, bold=True, sb=spacer_pt, sa=0)


def build_front_matter(doc) -> None:
    # 1. LỜI CAM ĐOAN
    add_chapter(doc, "", "LỜI CAM ĐOAN", page_break=False)
    add_body(
        doc,
        "Nhóm học viên lớp CH14.2.CNTT, Khoa Điện toán và Công nghệ số năng lượng, Trường Đại học Điện lực gồm Trương Hoàng Hiệp (Mã học viên: 26CH0000025), Cao Tiến Lập (Mã học viên: 26CH0000037) và Trần Xuân Trường (Mã học viên: 26CH0000018) xin cam đoan rằng toàn bộ nội dung nghiên cứu lý thuyết, mã nguồn cài đặt các thuật toán Học sâu Bayes, kết quả thực nghiệm đa kịch bản và sản phẩm ứng dụng Web tích hợp Firebase Firestore trong báo cáo chuyên đề học phần CNTT007 – Học máy hiện đại này là công trình nghiên cứu nghiêm túc, trung thực do chính nhóm thực hiện.",
    )
    add_body(
        doc,
        "Mọi số liệu định lượng, biểu đồ khoa học và bảng so sánh trình bày trong báo cáo đều được sinh trực tiếp từ hệ thống thực nghiệm tự cài đặt có thể tái lập hoàn toàn. Các định lý, khái niệm và kết quả từ các bài báo khoa học quốc tế tham khảo đều được trích dẫn đầy đủ, trung thực và rõ nguồn gốc theo đúng chuẩn mực đạo đức nghiên cứu khoa học.",
    )
    p_sig = doc.add_paragraph()
    p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sig.paragraph_format.space_before = Pt(24)
    p_sig.paragraph_format.space_after = Pt(4)
    r_sig = p_sig.add_run("Hà Nội, tháng 12 năm 2026\nĐại diện nhóm học viên thực hiện\n\n\nTrương Hoàng Hiệp  –  Cao Tiến Lập  –  Trần Xuân Trường")
    _set_run_font(r_sig, size_pt=13, italic=True)

    # 2. LỜI CẢM ƠN
    add_chapter(doc, "", "LỜI CẢM ƠN", page_break=True)
    add_body(
        doc,
        "Để hoàn thành báo cáo chuyên đề Thạc sĩ học phần CNTT007 – Học máy hiện đại với đề tài \"Học sâu Bayes (Bayesian Deep Learning): Nền tảng toán học, thuật toán suy luận và hệ thống thực nghiệm định lượng độ bất định\", nhóm học viên xin bày tỏ lòng biết ơn sâu sắc tới Quý Thầy, Cô giảng viên phụ trách học phần cũng như tập thể lãnh đạo, giảng viên Khoa Điện toán và Công nghệ số năng lượng và Phòng Đào tạo Sau đại học, Trường Đại học Điện lực đã tận tình truyền đạt những kiến thức nền tảng hiện đại, định hướng phương pháp tư duy khoa học và tạo điều kiện học tập tốt nhất cho học viên cao học lớp CH14.2.CNTT.",
    )
    add_body(
        doc,
        "Nhóm cũng xin gửi lời cảm ơn chân thành tới các anh chị học viên cùng lớp đã tích cực trao đổi chuyên môn, đóng góp nhiều góc nhìn thực tiễn quý báu trong quá trình thiết kế kịch bản thực nghiệm dự báo phụ tải điện xác suất và hoàn thiện giao diện sản phẩm ứng dụng trực tuyến.",
    )
    add_body(
        doc,
        "Mặc dù nhóm đã dành nhiều tâm huyết nghiên cứu sâu cả về nền tảng toán học lẫn triển khai thực nghiệm và hệ thống phần mềm, báo cáo chắc chắn khó tránh khỏi những thiếu sót nhất định. Nhóm rất mong nhận được những ý kiến nhận xét, góp ý quý báu từ Quý Thầy, Cô để tiếp tục hoàn thiện công trình theo hướng phát triển thành luận văn Thạc sĩ chất lượng cao.",
    )
    p_thx = doc.add_paragraph()
    p_thx.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_thx.paragraph_format.space_before = Pt(20)
    r_thx = p_thx.add_run("Xin trân trọng cảm ơn!\nNhóm học viên lớp CH14.2.CNTT")
    _set_run_font(r_thx, size_pt=13, italic=True)

    # 3. MỤC LỤC (Genuine Word TOC Field)
    add_chapter(doc, "", "MỤC LỤC", page_break=True)
    add_toc_field(doc)

    # 4. DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT
    add_chapter(doc, "", "DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT", page_break=True)
    abbr_rows = [
        ["AI", "Artificial Intelligence", "Trí tuệ nhân tạo"],
        ["AUROC", "Area Under the ROC Curve", "Diện tích dưới đường cong ROC"],
        ["AUPR", "Area Under Precision–Recall Curve", "Diện tích dưới đường cong Precision–Recall"],
        ["AURC", "Area Under Risk–Coverage Curve", "Diện tích dưới đường cong Rủi ro–Bao phủ"],
        ["BALD", "Bayesian Active Learning by Disagreement", "Học chủ động Bayes theo mức độ bất đồng"],
        ["BBB", "Bayes by Backprop", "Thuật toán suy luận biến phân Bayes theo lan truyền ngược"],
        ["BDL", "Bayesian Deep Learning", "Học sâu Bayes"],
        ["BMA", "Bayesian Model Averaging", "Lấy trung bình mô hình Bayes"],
        ["BNN", "Bayesian Neural Network", "Mạng nơ-ron Bayes"],
        ["CI/CD", "Continuous Integration / Deployment", "Tích hợp liên tục / Triển khai liên tục"],
        ["CRUD", "Create, Read, Update, Delete", "Các thao tác cơ sở dữ liệu: Tạo, Đọc, Cập nhật, Xóa"],
        ["DGP", "Deep Gaussian Process", "Quá trình Gauss sâu"],
        ["ECE", "Expected Calibration Error", "Sai số hiệu chuẩn kỳ vọng"],
        ["ELBO", "Evidence Lower Bound", "Cận dưới bằng chứng biến phân"],
        ["EPU", "Electric Power University", "Trường Đại học Điện lực"],
        ["GGN", "Generalized Gauss–Newton", "Ma trận xấp xỉ Gauss–Newton tổng quát"],
        ["HMC", "Hamiltonian Monte Carlo", "Phương pháp lấy mẫu Monte Carlo Hamilton"],
        ["ID", "In-Distribution", "Dữ liệu nằm trong phân phối huấn luyện"],
        ["KL / D_KL", "Kullback–Leibler Divergence", "Phân kỳ Kullback–Leibler"],
        ["LRT", "Local Reparameterization Trick", "Thủ thuật tái tham số hóa cục bộ"],
        ["MAP", "Maximum A Posteriori", "Ước lượng hậu nghiệm cực đại"],
        ["MC Dropout", "Monte Carlo Dropout", "Kỹ thuật Dropout suy luận Monte Carlo"],
        ["MCE", "Maximum Calibration Error", "Sai số hiệu chuẩn cực đại"],
        ["MCMC", "Markov Chain Monte Carlo", "Chuỗi Markov Monte Carlo"],
        ["MI", "Mutual Information", "Thông tin tương hỗ"],
        ["MLE", "Maximum Likelihood Estimation", "Ước lượng hợp lý cực đại"],
        ["MLP", "Multi-Layer Perceptron", "Mạng nơ-ron truyền thẳng nhiều lớp"],
        ["MPIW", "Mean Prediction Interval Width", "Độ rộng trung bình khoảng dự đoán"],
        ["NLL", "Negative Log-Likelihood", "Hàm mất mát hợp lý âm"],
        ["OOD", "Out-of-Distribution", "Dữ liệu nằm ngoài phân phối huấn luyện"],
        ["PICP", "Prediction Interval Coverage Probability", "Xác suất bao phủ khoảng dự đoán"],
        ["RMSE", "Root Mean Squared Error", "Căn bậc hai sai số toàn phương trung bình"],
        ["SGLD", "Stochastic Gradient Langevin Dynamics", "Động lực học Langevin gradient ngẫu nhiên"],
        ["SWAG", "Stochastic Weight Averaging – Gaussian", "Trung bình trọng số ngẫu nhiên Gauss"],
        ["UQ", "Uncertainty Quantification", "Định lượng độ bất định"],
        ["VI", "Variational Inference", "Suy luận biến phân"],
    ]
    add_epu_table(
        doc,
        "Bảng danh mục các ký hiệu và chữ viết tắt sử dụng trong báo cáo",
        ["Ký hiệu / Viết tắt", "Tiếng Anh đầy đủ", "Nghĩa tiếng Việt"],
        abbr_rows,
        col_widths_cm=[3.2, 6.2, 6.1],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=10.0,
    )

    # 5. DANH MỤC CÁC BẢNG BIỂU
    add_chapter(doc, "", "DANH MỤC CÁC BẢNG BIỂU", page_break=True)
    table_list = [
        ["Bảng 1.1", "So sánh đặc trưng giữa Bất định ngẫu nhiên (Aleatoric) và Bất định nhận thức (Epistemic)"],
        ["Bảng 2.1", "So sánh toàn diện về nền tảng toán học, chi phí tính toán và đặc tính của 5 mô hình nghiên cứu"],
        ["Bảng 2.2", "Tổng hợp hệ thống thước đo định lượng được sử dụng trong toàn bộ quy trình thực nghiệm"],
        ["Bảng 3.1", "Tổng hợp công nghệ và vai trò từng thành phần trong kiến trúc hệ thống"],
        ["Bảng 3.2", "Kết quả kiểm chứng độ chính xác đạo hàm giải tích so với sai phân hữu hạn (ε = 10⁻⁶)"],
        ["Bảng 3.3", "Thiết kế chi tiết các kịch bản thực nghiệm trong chuyên đề"],
        ["Bảng 3.4", "Đặc tả cấu trúc các Collection và chỉ mục trong Firebase Cloud Firestore"],
        ["Bảng 4.1", "Kết quả định lượng Kịch bản 1 trên ba vùng: Trong phân phối (ID), Khoảng trống (Gap) và Ngoại suy (OOD)"],
        ["Bảng 4.2", "Kết quả phân loại ID và phát hiện OOD trên bài toán 2D Two Moons (kiến trúc ReLU)"],
        ["Bảng 4.3", "So sánh hiệu năng và độ hiệu chuẩn trên UCI Optical Digits tại 3 mức dịch chuyển miền"],
        ["Bảng 4.4", "Kết quả chẩn đoán y tế và Dự đoán Chọn lọc trên tập UCI Breast Cancer Wisconsin"],
        ["Bảng 4.5", "Kết quả dự báo phụ tải điện xác suất trong điều kiện bình thường và đợt nắng nóng cực đoan"],
        ["Bảng 4.6", "Tiến trình tăng độ chính xác (%) và NLL cuối cùng của 3 chiến lược Học chủ động"],
        ["Bảng 4.7", "Tổng hợp kết quả nghiên cứu cắt bỏ các siêu tham số then chốt trong Học sâu Bayes"],
        ["Bảng 4.8", "Ma trận tổng hợp đánh đổi và khuyến nghị lựa chọn phương pháp Học sâu Bayes"],
    ]
    add_epu_table(
        doc,
        "Danh mục các bảng biểu trong báo cáo",
        ["Số hiệu", "Tên bảng biểu"],
        table_list,
        col_widths_cm=[2.6, 12.9],
        col_aligns=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_size=11.0,
    )

    # 6. DANH MỤC CÁC HÌNH VẼ
    add_chapter(doc, "", "DANH MỤC CÁC HÌNH VẼ", page_break=True)
    fig_list = [
        ["Hình 1.1", "Minh họa sự phân tách giữa bất định ngẫu nhiên (Aleatoric) và bất định nhận thức (Epistemic)"],
        ["Hình 2.1", "Hành vi xấp xỉ hậu nghiệm đa đỉnh của Suy luận Biến phân, Laplace và tiến trình tối ưu ELBO"],
        ["Hình 2.2", "Đồ thị tính toán so sánh lấy mẫu trực tiếp và Thủ thuật tái tham số hóa (Reparameterization Trick)"],
        ["Hình 2.3", "Sơ đồ so sánh cơ chế biểu diễn tham số và suy luận dự đoán của 5 mô hình Học sâu Bayes"],
        ["Hình 3.1", "Kiến trúc tổng thể ba tầng của hệ thống thực nghiệm Học sâu Bayes (Python – Next.js/Vercel – Firebase)"],
        ["Hình 3.2", "Thiết kế lược đồ cơ sở dữ liệu NoSQL gồm ba collection trên Firebase Cloud Firestore"],
        ["Hình 4.1", "Dự đoán hồi quy dị phương sai kèm dải tin cậy ±2σ trên vùng ID, khoảng trống và ngoại suy OOD"],
        ["Hình 4.2", "Phân tách định lượng thành phần σ_epistemic(x) và σ_aleatoric(x) trong Kịch bản 1"],
        ["Hình 4.3", "Bản đồ Entropy dự đoán 2D trên tập Two Moons và so sánh độ tự tin trên ID so với OOD"],
        ["Hình 4.4", "Đường cong ROC phát hiện OOD và phân bố mật độ Entropy trên tập mẫu ID/OOD"],
        ["Hình 4.5", "Đánh giá độ bền vững Accuracy, NLL, ECE và Entropy trên UCI Digits dưới dịch chuyển miền"],
        ["Hình 4.6", "Biểu đồ độ tin cậy (Reliability Diagrams) trên UCI Optical Digits ở mức dịch chuyển σ = 1,5"],
        ["Hình 4.7", "Đường cong Rủi ro–Bao phủ và Độ chính xác chọn lọc trên tập y tế UCI Breast Cancer"],
        ["Hình 4.8", "Dự báo phụ tải điện xác suất (MW) và tín hiệu cảnh báo σ_epistemic trong đợt nắng nóng cực đoan"],
        ["Hình 4.9", "So sánh hiệu quả Học chủ động Bayes (BALD, Max Entropy, Random) trên UCI Optical Digits"],
        ["Hình 4.10", "Kết quả nghiên cứu cắt bỏ ảnh hưởng của số mẫu Monte Carlo T, trọng số KL β và kích thước Ensemble M"],
    ]
    add_epu_table(
        doc,
        "Danh mục các hình vẽ trong báo cáo",
        ["Số hiệu", "Tên hình vẽ"],
        fig_list,
        col_widths_cm=[2.6, 12.9],
        col_aligns=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_size=11.0,
    )


def main() -> None:
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    doc = configure_epu_document()

    # Section 1: Cover page & Sub-cover page (unnumbered, double black border)
    set_cover_page_border(doc.sections[0])
    build_cover_page(doc, is_sub_cover=False)
    doc.add_page_break()
    build_cover_page(doc, is_sub_cover=True)

    # Section 2: Front matter (Roman numerals i, ii, iii...)
    add_new_section(doc, page_num_fmt="lowerRoman", start_at=1)
    build_front_matter(doc)

    # Section 3: Main body, References & Appendices (Arabic numerals 1, 2, 3...)
    add_new_section(doc, page_num_fmt="decimal", start_at=1)
    build_intro_and_ch1_ch2(doc, FIGURES_DIR)
    build_ch3_ch4_and_backmatter(doc, FIGURES_DIR, results)

    doc.save(str(OUT_DOCX))
    print(f"Successfully generated EPU Master's Report: {OUT_DOCX}")


if __name__ == "__main__":
    main()
