"""
Mở đầu, Chương 1 và Chương 2 cho Báo cáo Chuyên đề Thạc sĩ
Chuyên đề 1: Học sâu Bayes (Bayesian Deep Learning)
Trường Đại học Điện lực (EPU) - Khoa Điện toán và Công nghệ số năng lượng.
"""

from __future__ import annotations
from pathlib import Path
from docx.enum.text import WD_ALIGN_PARAGRAPH
from epu_styles import (
    add_chapter,
    add_h2,
    add_h3,
    add_body,
    add_bullet,
    add_equation,
    add_algorithm_box,
    add_epu_table,
    add_epu_figure,
)


def build_intro_and_ch1_ch2(doc, figures_dir: Path) -> None:
    # =========================================================================
    # MỞ ĐẦU
    # =========================================================================
    add_chapter(doc, "", "MỞ ĐẦU", page_break=False)

    add_h2(doc, "1. Lý do chọn đề tài và bối cảnh nghiên cứu")
    add_body(
        doc,
        "Trong thập kỷ vừa qua, Học sâu (Deep Learning) đã tạo ra những bước đột phá mang tính cách mạng trong hầu hết các lĩnh vực của trí tuệ nhân tạo như thị giác máy tính, xử lý ngôn ngữ tự nhiên, nhận dạng tiếng nói, dự báo chuỗi thời gian và điều khiển tối ưu. Các kiến trúc mạng nơ-ron sâu hiện đại với hàng triệu tới hàng tỷ tham số đạt được độ chính xác vượt trội, thậm chí ngang bằng hoặc vượt con người trên nhiều bộ dữ liệu chuẩn (benchmark). Tuy nhiên, khi đưa các mô hình học sâu từ phòng thí nghiệm vào những hệ thống thực tế có mức độ rủi ro cao như chẩn đoán y khoa, điều khiển phương tiện tự hành, dự báo phụ tải và vận hành an toàn lưới điện quốc gia, một hạn chế cố hữu mang tính nền tảng đã bộc lộ rõ nét: mạng nơ-ron sâu truyền thống không biết khi nào chính nó không biết.",
    )
    add_body(
        doc,
        "Về mặt bản chất toán học, các mô hình học sâu thông thường được huấn luyện theo nguyên lý Ước lượng hợp lý cực đại (Maximum Likelihood Estimation – MLE) hoặc Ước lượng hậu nghiệm cực đại (Maximum A Posteriori – MAP). Kết quả huấn luyện chỉ trả về một bộ trọng số điểm duy nhất θ_MAP trong không gian tham số có số chiều rất lớn, bỏ qua hoàn toàn cấu trúc phân phối xác suất hậu nghiệm trên tập các giả thuyết phù hợp với dữ liệu quan sát. Hệ quả trực tiếp là mạng nơ-ron tất định thường xuyên rơi vào trạng thái quá tự tin (overconfidence), đặc biệt khi đối mặt với dữ liệu nằm ngoài phân phối huấn luyện (Out-of-Distribution – OOD), dữ liệu bị nhiễu hoặc chịu tác động của dịch chuyển miền (covariate shift / dataset shift). Nhiều nghiên cứu thực nghiệm uy tín, điển hình như Guo và cộng sự (2017) hay Ovadia và cộng sự (2019), đã chứng minh rằng các mạng nơ-ron sâu hiện đại tuy có độ chính xác phân loại cao hơn nhưng lại bị mất hiệu chuẩn xác suất nghiêm trọng hơn so với các thế hệ mạng nhỏ trước đây.",
    )
    add_body(
        doc,
        "Trong bối cảnh đặc thù của ngành năng lượng và lưới điện thông minh — lĩnh vực mũi nhọn tại Trường Đại học Điện lực và Khoa Điện toán và Công nghệ số năng lượng — bài toán định lượng độ bất định (Uncertainty Quantification – UQ) mang ý nghĩa kinh tế và kỹ thuật sống còn. Khi dự báo phụ tải điện trong điều kiện thời tiết cực đoan như các đợt nắng nóng kỷ lục chưa từng xuất hiện trong lịch sử dữ liệu huấn luyện, một mô hình chỉ đưa ra con số dự báo điểm (point forecast) mà không cung cấp khoảng tin cậy và cảnh báo độ bất định nhận thức có thể khiến trung tâm điều độ đánh giá thấp nhu cầu công suất đỉnh, dẫn tới thiếu hụt dự phòng quay, sụt áp hoặc sa thải phụ tải diện rộng. Tương tự, trong chẩn đoán hình ảnh y khoa, khả năng tự động đánh dấu các ca lâm sàng có độ bất định cao để chuyển sang bác sĩ chuyên khoa xem xét là điều kiện tiên quyết để triển khai trí tuệ nhân tạo an toàn.",
    )
    add_body(
        doc,
        "Học sâu Bayes (Bayesian Deep Learning – BDL) ra đời như một cầu nối thống nhất giữa năng lực biểu diễn phi tuyến mạnh mẽ của mạng nơ-ron sâu với khung lý thuyết suy luận xác suất chặt chẽ của thống kê Bayes. Bằng cách đặt phân phối tiên nghiệm lên không gian trọng số và tính tích phân trung bình trên phân phối hậu nghiệm, Học sâu Bayes cho phép mô hình không chỉ đưa ra dự đoán chính xác mà còn định lượng và phân tách rõ ràng hai nguồn bất định khác nhau về bản chất: bất định ngẫu nhiên (Aleatoric Uncertainty) xuất phát từ nhiễu nội tại của dữ liệu và bất định nhận thức (Epistemic Uncertainty) phát sinh do sự thiếu hụt thông tin hoặc dữ liệu huấn luyện. Xuất phát từ giá trị khoa học sâu sắc và tính cấp thiết thực tiễn đó, nhóm học viên lựa chọn Chuyên đề 1: \"Học sâu Bayes (Bayesian Deep Learning): Nền tảng toán học, thuật toán suy luận và hệ thống thực nghiệm định lượng độ bất định\" cho học phần CNTT007 – Học máy hiện đại.",
    )

    add_h2(doc, "2. Mục tiêu và câu hỏi nghiên cứu")
    add_body(
        doc,
        "Chuyên đề hướng tới hoàn thành trọn vẹn các mục tiêu năng lực ở trình độ Thạc sĩ, kết hợp hài hòa giữa chiều sâu lý thuyết toán học và sản phẩm thực nghiệm hoàn chỉnh:",
    )
    add_bullet(
        doc,
        "Đọc hiểu, tổng hợp có hệ thống và phản biện hơn 25 công trình khoa học quốc tế kinh điển và cập nhật nhất về Học sâu Bayes (từ MacKay 1992, Neal 1996, Blundell và cộng sự 2015, Gal & Ghahramani 2016, Lakshminarayanan và cộng sự 2017 đến Wilson & Izmailov 2020, Wenzel và cộng sự 2020, Daxberger và cộng sự 2021).",
        bold_prefix="Mục tiêu lý thuyết: ",
    )
    add_bullet(
        doc,
        "Phân tích và chứng minh tường minh nền tảng toán học của bài toán suy luận hậu nghiệm trong mạng nơ-ron sâu, bao gồm cận dưới biến phân ELBO, thủ thuật tái tham số hóa cục bộ (Local Reparameterization Trick), sự tương đương giữa MC Dropout và Quá trình Gauss sâu, xấp xỉ Laplace với ma trận Generalized Gauss-Newton (GGN) và diễn giải Bayes đa cực trị của Deep Ensembles.",
        bold_prefix="Mục tiêu toán học và thuật toán: ",
    )
    add_bullet(
        doc,
        "Tự cài đặt toàn bộ 5 mô hình chuẩn hóa từ đầu bằng Python/NumPy/SciPy (kiểm chứng đạo hàm giải tích với sai số < 10⁻⁷), xây dựng bộ thực nghiệm đa kịch bản toàn diện (hồi quy dị phương sai có khoảng trống & OOD, phân loại 2D OOD, hiệu chuẩn dưới dịch chuyển miền UCI Digits, dự đoán chọn lọc y tế UCI Breast Cancer, dự báo phụ tải điện trong nắng nóng cực đoan và học chủ động BALD) cùng nghiên cứu cắt bỏ (ablation study).",
        bold_prefix="Mục tiêu thực nghiệm khoa học: ",
    )
    add_bullet(
        doc,
        "Thiết kế và triển khai hoàn chỉnh ứng dụng Web tương tác (Next.js + TypeScript) trên nền tảng Vercel tích hợp phòng thí nghiệm BDL chạy trực tiếp trên trình duyệt, bảng điều khiển trực quan hóa 4 kịch bản thực nghiệm và hệ thống quản lý cơ sở dữ liệu đám mây thời gian thực bằng Firebase Cloud Firestore.",
        bold_prefix="Mục tiêu sản phẩm công nghệ: ",
    )

    add_h2(doc, "3. Đối tượng, phạm vi và phương pháp nghiên cứu")
    add_body(
        doc,
        "Đối tượng nghiên cứu của báo cáo là các phương pháp suy luận Bayes xấp xỉ áp dụng cho mạng nơ-ron truyền thẳng nhiều lớp (Multi-Layer Perceptron – MLP) trong cả hai bài toán học có giám sát cơ bản: hồi quy dị phương sai (heteroscedastic regression) và phân loại đa lớp (multi-class classification). Năm phương pháp đại diện cho toàn phổ nghiên cứu hiện đại được đặt trên cùng một hệ quy chiếu kiến trúc, bộ tối ưu và quy trình đánh giá gồm: (1) Deterministic MLP làm chuẩn so sánh cơ sở (baseline), (2) Monte Carlo Dropout, (3) Bayes by Backprop (Mean-Field Variational Inference), (4) Last-Layer Laplace Approximation và (5) Deep Ensembles.",
    )
    add_body(
        doc,
        "Phương pháp nghiên cứu kết hợp giữa suy diễn toán học lý thuyết (chứng minh biến đổi công thức, phân tích độ phức tạp tính toán và hội tụ), lập trình thực nghiệm đối chứng độc lập (tự cài đặt từ nguyên lý đầu tiên thay vì gọi hộp đen nhằm kiểm soát tuyệt đối hành vi thuật toán và xác minh gradient giải tích), cùng phương pháp kỹ nghệ phần mềm hiện đại để đóng gói sản phẩm thành hệ thống web thực nghiệm trực tuyến phục vụ giảng dạy và nghiên cứu lâu dài.",
    )

    add_h2(doc, "4. Bố cục của báo cáo")
    add_body(
        doc,
        "Ngoài phần Mở đầu, Kết luận, Tài liệu tham khảo và Phụ lục, nội dung chính của báo cáo được tổ chức chặt chẽ thành bốn chương như sau:",
    )
    add_bullet(doc, "Tổng quan về Học sâu Bayes, phân tích hạn chế của Học sâu tất định, phân loại bản chất độ bất định Aleatoric – Epistemic, ứng dụng thực tiễn và các thách thức mở.", bold_prefix="Chương 1: ")
    add_bullet(doc, "Trình bày hệ thống nền tảng toán học, chứng minh chi tiết các thuật toán huấn luyện và suy luận (Variational Inference / Bayes by Backprop, MC Dropout, Laplace Approximation, Deep Ensembles, MCMC/SGLD/SWAG) cùng các thước đo hiệu chuẩn và phát hiện bất thường.", bold_prefix="Chương 2: ")
    add_bullet(doc, "Thiết kế hệ thống thực nghiệm đa kịch bản, mô-đun toán học Python được kiểm chứng gradient, kiến trúc ứng dụng Web tương tác Next.js/TypeScript trên Vercel và thiết kế cơ sở dữ liệu NoSQL trên Firebase Cloud Firestore.", bold_prefix="Chương 3: ")
    add_bullet(doc, "Trình bày chi tiết kết quả thực nghiệm định lượng trên toàn bộ 4 kịch bản, bài toán chuyên ngành dự báo phụ tải điện, nghiên cứu cắt bỏ (ablation study), thảo luận so sánh đa chiều và đánh giá sản phẩm triển khai thực tế.", bold_prefix="Chương 4: ")

    # =========================================================================
    # CHƯƠNG 1: TỔNG QUAN VỀ HỌC SÂU BAYES VÀ ĐỊNH LƯỢNG ĐỘ BẤT ĐỊNH
    # =========================================================================
    add_chapter(doc, "CHƯƠNG 1", "TỔNG QUAN VỀ HỌC SÂU BAYES VÀ ĐỊNH LƯỢNG ĐỘ BẤT ĐỊNH", page_break=True)

    add_h2(doc, "1.1. Hạn chế cố hữu của Học sâu tất định (Deterministic Deep Learning)")
    add_body(
        doc,
        "Một mạng nơ-ron sâu truyền thống định nghĩa một ánh xạ phi tuyến tất định f_θ : X → Y được tham số hóa bởi vector trọng số θ ∈ R^P. Quá trình huấn luyện trên tập dữ liệu quan sát D = {(x_i, y_i)}_{i=1}^N thường tìm một ước lượng điểm duy nhất thông qua bài toán tối ưu hóa rủi ro thực nghiệm có điều chuẩn:",
    )
    add_equation(doc, "θ_MAP = argmin_θ [ −∑_{i=1}^N log p(y_i | x_i, θ) + λ · R(θ) ]", "1.1")
    add_body(
        doc,
        "Trong công thức (1.1), số hạng đầu tiên là độ mất mát hợp lý âm (Negative Log-Likelihood – NLL), tương ứng với hàm mất mát bình phương sai số (MSE) trong hồi quy đồng phương sai hoặc hàm mất mát Cross-Entropy trong phân loại; số hạng thứ hai λ·R(θ) đóng vai trò điều chuẩn (thường là chuẩn L2: λ‖θ‖_2^2). Dù công thức này mang lại hiệu quả tính toán rất cao nhờ thuật toán lan truyền ngược (Backpropagation) và các biến thể hạ gradient ngẫu nhiên như Adam hay SGD với động lượng, nó ẩn chứa bốn khuyết điểm mang tính hệ thống khi triển khai vào thực tế:",
    )
    add_bullet(
        doc,
        "Trong bài toán phân loại đa lớp sử dụng hàm Softmax, xác suất dự đoán p(y = c | x, θ) = exp(z_c) / ∑_k exp(z_k) thường bị hiểu nhầm là mức độ tin cậy thực sự của mô hình. Thực tế, như Guo và cộng sự (2017) đã chỉ ra trong nghiên cứu kinh điển về hiệu chuẩn mạng nơ-ron hiện đại, việc tối thiểu hóa Cross-Entropy kết hợp với dung lượng mạng lớn và chuẩn hóa theo lô (Batch Normalization) đẩy biên độ các giá trị logit z_c lên rất lớn ngay cả khi phân loại sai. Kết quả là mạng dự đoán sai nhưng vẫn báo độ tự tin tới 95–99%.",
        bold_prefix="Hiện tượng quá tự tin và sai lệch hiệu chuẩn (Overconfidence & Miscalibration): ",
    )
    add_bullet(
        doc,
        "Hein, Andriushchenko và Bitterwolf (2019) đã chứng minh một định lý toán học gây chấn động đối với các mạng nơ-ron sử dụng hàm kích hoạt tuyến tính từng mảnh như ReLU hay Leaky-ReLU: với hầu như mọi hướng v ∈ R^d, khi điểm đầu vào dịch chuyển ra xa vô hạn theo tia α·v (α → ∞), hàm logit trở thành một hàm tuyến tính thuần túy theo α, kéo theo xác suất Softmax tiến tiệm cận về đúng 1.0 (100% tự tin) trên các vùng không gian hoàn toàn trống rỗng và nằm ngoài phân phối huấn luyện. Đây là lý do căn bản khiến mạng tất định cực kỳ nguy hiểm trước dữ liệu OOD.",
        bold_prefix="Bất lực trước dữ liệu ngoài phân phối (OOD) và Định lý Hein và cộng sự (2019): ",
    )
    add_bullet(
        doc,
        "Hầu hết các hệ thống học máy thực tế đều vi phạm giả định phân phối đồng nhất độc lập (i.i.d.) giữa tập huấn luyện và môi trường vận hành. Cảm biến bị lão hóa, điều kiện thời tiết biến đổi cực đoan hay thay đổi thói quen tiêu thụ điện đều gây ra dịch chuyển phân phối đầu vào p_test(x) ≠ p_train(x). Nghiên cứu quy mô lớn của Ovadia và cộng sự (2019) tại hội nghị NeurIPS đã khẳng định rằng hiệu năng hiệu chuẩn của mạng tất định suy sụp nhanh chóng nhất ngay khi cường độ dịch chuyển miền tăng lên.",
        bold_prefix="Suy sụp dưới dịch chuyển miền (Dataset Shift): ",
    )
    add_bullet(
        doc,
        "Ước lượng điểm θ_MAP không lưu giữ bất kỳ thông tin nào về độ cong của cảnh quan hàm mất mát quanh cực tiểu, cũng như bỏ qua thực tế rằng trong mạng nơ-ron quá tham số hóa (over-parameterized), tồn tại vô số bộ trọng số khác nhau cùng giải thích tốt dữ liệu huấn luyện D nhưng lại đưa ra những dự đoán trái ngược nhau hoàn toàn trên các vùng dữ liệu chưa quan sát.",
        bold_prefix="Bỏ qua bất định mô hình trong không gian giả thuyết đa cực trị: ",
    )

    add_h2(doc, "1.2. Khái niệm và tiến trình phát triển của Học sâu Bayes")
    add_body(
        doc,
        "Học sâu Bayes (Bayesian Deep Learning – BDL) tiếp cận bài toán học máy từ góc nhìn xác suất toàn diện bằng cách xem bộ tham số θ của mạng nơ-ron không phải là một hằng số chưa biết cần ước lượng điểm, mà là một biến ngẫu nhiên tuân theo phân phối tiên nghiệm p(θ). Khi quan sát tập dữ liệu D, tri thức về tham số được cập nhật chặt chẽ thông qua Định lý Bayes thành phân phối hậu nghiệm p(θ | D). Thay vì dự đoán bằng một bộ trọng số duy nhất, dự đoán cho điểm mới x* được thực hiện bằng phép lấy trung bình mô hình Bayes (Bayesian Model Averaging – BMA) — lấy tích phân trên toàn bộ không gian tham số có trọng số theo xác suất hậu nghiệm.",
    )
    add_body(
        doc,
        "Lịch sử phát triển của Học sâu Bayes có thể được khái quát thành bốn giai đoạn cột mốc quan trọng, phản ánh quá trình vượt qua rào cản tính toán để đưa lý thuyết Bayes từ các mạng nhỏ vài chục nơ-ron tới kỷ nguyên học sâu quy mô lớn:",
    )
    add_bullet(
        doc,
        "David MacKay (1992) đặt nền móng hiện đại với khung \"Khung Bằng chứng Bayes\" (Bayesian Evidence Framework) và Xấp xỉ Laplace cho mạng nơ-ron, cho phép tự động điều chỉnh siêu tham số điều chuẩn mà không cần tập thẩm định. Tiếp đó, Radford Neal (1996) trong luận án tiến sĩ kinh điển đã áp dụng phương pháp Hamiltonian Monte Carlo (HMC) cho mạng nơ-ron Bayes và chứng minh kết quả lý thuyết sâu sắc rằng một mạng nơ-ron Bayes một lớp ẩn có độ rộng tiến tới vô hạn sẽ hội tụ về một Quá trình Gauss (Gaussian Process – GP). Hinton và van Camp (1993) đề xuất nguyên lý độ dài mô tả tối thiểu (MDL), chính là tiền thân trực tiếp của suy luận biến phân trong mạng nơ-ron.",
        bold_prefix="Giai đoạn nền tảng (1992–1999): ",
    )
    add_bullet(
        doc,
        "Do HMC có chi phí tính toán quá lớn trên tập dữ liệu hàng trăm nghìn mẫu, Welling và Teh (2011) đề xuất Stochastic Gradient Langevin Dynamics (SGLD) kết hợp lấy mẫu MCMC với mini-batch SGD. Graves (2011) trình bày phương pháp suy luận biến phân thực hành cho mạng nơ-ron. Đột phá thực sự mở ra kỷ nguyên BDL hiện đại đến từ công trình của Blundell và cộng sự (2015) tại Google DeepMind với thuật toán Bayes by Backprop kết hợp thủ thuật tái tham số hóa và tiên nghiệm hỗn hợp tỷ lệ, ngay sau đó được cải thiện phương sai gradient đáng kể bởi Local Reparameterization Trick của Kingma, Salimans và Welling (2015).",
        bold_prefix="Giai đoạn mở rộng quy mô bằng Suy luận Biến phân & SGLD (2011–2015): ",
    )
    add_bullet(
        doc,
        "Gal và Ghahramani (2016) chứng minh rằng kỹ thuật Dropout quen thuộc, khi duy trì cả ở pha kiểm thử (MC Dropout), tương đương toán học với suy luận biến phân trong Quá trình Gauss sâu, giúp cộng đồng dễ dàng áp dụng BDL lên mọi kiến trúc có sẵn mà không cần sửa đổi hàm mất mát phức tạp. Kendall và Gal (2017) chuẩn hóa khung phân tách độ bất định Aleatoric và Epistemic cho thị giác máy tính. Song song đó, Lakshminarayanan và cộng sự (2017) giới thiệu Deep Ensembles — một phương pháp phi-Bayes về hình thức nhưng đạt chất lượng hiệu chuẩn và phát hiện OOD xuất sắc nhất thực nghiệm, tạo ra chuẩn mực so sánh quan trọng cho toàn lĩnh vực.",
        bold_prefix="Giai đoạn phổ cập thực tiễn & Chuẩn hóa định lượng bất định (2016–2019): ",
    )
    add_bullet(
        doc,
        "Maddox và cộng sự (2019) phát triển SWAG (Stochastic Weight Averaging-Gaussian) ước lượng phân phối hậu nghiệm trực tiếp từ quỹ đạo tối ưu SGD. Wilson và Izmailov (2020) thống nhất góc nhìn lý thuyết khi chứng minh Deep Ensembles thực chất thực hiện xấp xỉ tích phân BMA đa cực trị hiệu quả hơn các phương pháp biến phân đơn cực trị. Wenzel và cộng sự (2020) phát hiện và phân tích sâu \"Hiệu ứng Hậu nghiệm Lạnh\" (Cold Posterior Effect). Daxberger và cộng sự (2021) tái sinh Xấp xỉ Laplace hiện đại (Laplace Redux) với biến thể Last-Layer Laplace cực kỳ gọn nhẹ, hiệu chuẩn mạnh và triển khai dễ dàng trên các mô hình tiền huấn luyện lớn (LLM, ViT).",
        bold_prefix="Giai đoạn thống nhất lý thuyết & BDL hậu xử lý hiện đại (2019–nay): ",
    )

    add_h2(doc, "1.3. Phân loại bản chất độ bất định: Aleatoric và Epistemic")
    add_body(
        doc,
        "Một trong những đóng góp khoa học giá trị nhất của Học sâu Bayes là khả năng không chỉ đưa ra một con số bất định tổng hợp, mà còn phân rã rõ ràng hai nguồn gốc vật lý và thống kê hoàn toàn khác nhau của sự không chắc chắn, như Der Kiureghian & Ditlevsen (2009) và Kendall & Gal (2017) đã hệ thống hóa:",
    )
    add_h3(doc, "1.3.1. Bất định ngẫu nhiên (Aleatoric Uncertainty)")
    add_body(
        doc,
        "Bất định ngẫu nhiên (bắt nguồn từ từ tiếng Latinh \"alea\" nghĩa là xúc xắc) phản ánh tính ngẫu nhiên nội tại không thể loại bỏ (irreducible uncertainty) nằm ngay trong quá trình sinh dữ liệu hoặc sai số đo lường của cảm biến. Ví dụ: nhiễu nhiệt trong cảm biến đo dòng điện, sai số làm tròn lượng tử hóa hình ảnh, sự chồng lấn tự nhiên giữa hai lớp mẫu có đặc trưng giống hệt nhau, hoặc dao động ngẫu nhiên trong hành vi bật/tắt thiết bị điện của hàng triệu hộ gia đình tại cùng một điều kiện nhiệt độ. Ngay cả khi thu thập lượng dữ liệu huấn luyện tiến tới vô hạn (N → ∞), bất định Aleatoric vẫn không giảm về không.",
    )
    add_body(
        doc,
        "Bất định Aleatoric tiếp tục được chia thành hai dạng: (i) Bất định đồng phương sai (Homoscedastic Aleatoric Uncertainty), trong đó phương sai nhiễu σ² là hằng số không phụ thuộc vào đầu vào x; và (ii) Bất định dị phương sai (Heteroscedastic Aleatoric Uncertainty), trong đó phương sai nhiễu σ²_a(x) biến thiên như một hàm của chính đầu vào x. Trong thực tế kỹ thuật (như dự báo phụ tải điện giờ cao điểm nắng nóng hay thị giác máy tính ở vùng biên vật thể mờ), mô hình hóa dị phương sai là bắt buộc và được thực hiện bằng cách thiết kế mạng dự đoán đồng thời cả kỳ vọng μ(x) và log-phương sai log σ²_a(x).",
    )

    add_h3(doc, "1.3.2. Bất định nhận thức (Epistemic Uncertainty)")
    add_body(
        doc,
        "Bất định nhận thức (từ tiếng Hy Lạp \"episteme\" nghĩa là tri thức) phản ánh sự thiếu hiểu biết của chính mô hình về hàm mục tiêu thật do sự hữu hạn của tập dữ liệu huấn luyện D hoặc do vùng không gian đầu vào x* nằm xa các mẫu đã quan sát (vùng khoảng trống in-between gap hoặc vùng ngoại suy OOD). Khác với bất định Aleatoric, bất định Epistemic có tính khả quy (reducible uncertainty): khi ta thu thập và gán nhãn thêm dữ liệu tại vùng thiếu thông tin đó, phân phối hậu nghiệm p(θ | D) sẽ co hẹp lại xung quanh tham số thật và phương sai nhận thức giảm dần về không.",
    )
    add_body(
        doc,
        "Chính bất định Epistemic là tín hiệu vàng cho ba bài toán trọng yếu của AI tin cậy: (1) Phát hiện dữ liệu ngoài phân phối (OOD Detection), (2) Dự đoán chọn lọc và cơ chế từ chối an toàn (Selective Prediction / Abstention), và (3) Học chủ động (Active Learning), nơi hệ thống tự động chọn các mẫu có bất định Epistemic lớn nhất (tránh chọn các mẫu chỉ có nhiễu Aleatoric vô ích) để yêu cầu chuyên gia gán nhãn.",
    )

    add_epu_figure(
        doc,
        figures_dir / "fig1_1_uncertainty_taxonomy.png",
        "Hình 1.1. Minh họa sự phân tách giữa bất định ngẫu nhiên (Aleatoric) và bất định nhận thức (Epistemic) trên bài toán hồi quy phi tuyến có vùng nhiễu dị phương sai, khoảng trống dữ liệu và vùng ngoại suy ngoài phân phối.",
        width_cm=14.6,
    )

    add_body(
        doc,
        "Về mặt toán học, theo Luật Tổng Phương sai (Law of Total Variance), tổng phương sai dự đoán của một biến đầu ra liên tục y* tại x* dưới phân phối hậu nghiệm p(θ | D) được phân tách chính xác thành tổng của hai thành phần trực giao:",
    )
    add_equation(
        doc,
        "Var[y* | x*, D] = E_{p(θ|D)}[ σ²_a(x*, θ) ]  +  Var_{p(θ|D)}[ μ(x*, θ) ]",
        "1.2",
    )
    add_body(
        doc,
        "Trong đó số hạng thứ nhất E_{p(θ|D)}[σ²_a(x*, θ)] biểu diễn bất định Aleatoric trung bình trên các bộ trọng số hậu nghiệm, còn số hạng thứ hai Var_{p(θ|D)}[μ(x*, θ)] đo mức độ bất đồng giữa các giả thuyết mô hình khác nhau rút ra từ hậu nghiệm, chính là bất định Epistemic. Tương tự, đối với bài toán phân loại rời rạc có K lớp, Lý thuyết Thông tin cho phép phân tách tổng Entropy dự đoán thành tổng của bất định Aleatoric (Entropy kỳ vọng) và bất định Epistemic (Thông tin tương hỗ – Mutual Information / BALD):",
    )
    add_equation(
        doc,
        "I[y*, θ | x*, D] = H[ E_{p(θ|D)}[p(y* | x*, θ)] ]  −  E_{p(θ|D)}[ H[p(y* | x*, θ)] ]",
        "1.3",
    )

    add_epu_table(
        doc,
        "Bảng 1.1. So sánh đặc trưng giữa Bất định ngẫu nhiên (Aleatoric) và Bất định nhận thức (Epistemic)",
        ["Tiêu chí so sánh", "Bất định ngẫu nhiên (Aleatoric)", "Bất định nhận thức (Epistemic)"],
        [
            ["Nguồn gốc bản chất", "Nhiễu đo lường, tính ngẫu nhiên nội tại của hệ thống vật lý hoặc chồng lấn nhãn dữ liệu.", "Thiếu dữ liệu huấn luyện, khoảng trống không gian đặc trưng hoặc mẫu ngoài phân phối (OOD)."],
            ["Khả năng giảm khi thêm dữ liệu", "Không thể giảm (Irreducible) ngay cả khi N → ∞.", "Giảm dần về 0 (Reducible) khi bổ sung mẫu huấn luyện tại vùng thiếu thông tin."],
            ["Biểu diễn toán học (Hồi quy)", "Kỳ vọng phương sai đầu ra: E_{p(θ|D)}[σ²_a(x, θ)].", "Phương sai của các hàm kỳ vọng: Var_{p(θ|D)}[μ(x, θ)]."],
            ["Biểu diễn toán học (Phân loại)", "Entropy có điều kiện kỳ vọng: E_{p(θ|D)}[H[p(y|x, θ)]].", "Thông tin tương hỗ (BALD): I[y, θ | x, D]."],
            ["Cách mô hình hóa trong BDL", "Đầu ra dị phương sai (mạng dự đoán cả μ(x) và log σ²_a(x)).", "Đặt phân phối hậu nghiệm lên trọng số p(θ | D) (VI, MC Dropout, Laplace, Ensembles)."],
            ["Giá trị ứng dụng trọng tâm", "Xác định biên dao động an toàn tối thiểu; giảm trọng số mẫu nhiễu khi huấn luyện.", "Phát hiện OOD, từ chối dự đoán rủi ro cao, Học chủ động (Active Learning), thám hiểm RL."],
        ],
        col_widths_cm=[3.5, 6.0, 6.0],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_size=10.5,
    )

    add_h2(doc, "1.4. Các lĩnh vực ứng dụng trọng yếu của Học sâu Bayes")
    add_body(
        doc,
        "Trong thực tiễn kỹ thuật hiện đại, Học sâu Bayes ngày càng đóng vai trò hạt nhân trong các hệ thống yêu cầu độ tin cậy cao (Safety-Critical AI Systems), nổi bật trên bốn nhóm ứng dụng sau:",
    )
    add_bullet(
        doc,
        "Trong vận hành hệ thống điện hiện đại tích hợp tỷ trọng cao năng lượng tái tạo (điện mặt trời, điện gió), dự báo phụ tải và công suất phát mang tính bất định kép rất lớn. Học sâu Bayes cho phép xây dựng hệ thống dự báo phụ tải xác suất (Probabilistic Load Forecasting), tách biệt nhiễu thời tiết/tiêu dùng hàng ngày với bất định mô hình khi xảy ra hiện tượng thời tiết cực đoan hoặc sự cố lưới điện, hỗ trợ trực tiếp bài toán tối ưu phân bổ dự phòng quay (Spinning Reserve) và điều độ kinh tế (Unit Commitment).",
        bold_prefix="Hệ thống năng lượng và Lưới điện thông minh (Smart Grid): ",
    )
    add_bullet(
        doc,
        "Trong chẩn đoán ung thư vú, phân đoạn khối u não MRI hay sàng lọc bệnh võng mạc tiểu đường, chi phí của một ca âm tính giả là vô cùng lớn. BDL cho phép triển khai cơ chế \"Dự đoán có quyền từ chối\" (Selective Prediction): mô hình tự động xử lý các ca có độ bất định thấp và chuyển 10–20% ca bất định cao nhất cho bác sĩ chuyên khoa hội chẩn, nâng độ chính xác lâm sàng lên trên 99%.",
        bold_prefix="Y tế và Chẩn đoán lâm sàng hỗ trợ quyết định: ",
    )
    add_bullet(
        doc,
        "Xe tự hành hoạt động trong môi trường mở luôn xuất hiện các tình huống hiếm gặp (long-tail events) như thời tiết sương mù dày đặc, vật thể lạ trên đường cao tốc hay biển báo bị che khuất. Phân tách bất định Epistemic giúp hệ thống nhận thức kịp thời chuyển sang trạng thái giảm tốc an toàn hoặc bàn giao quyền điều khiển cho người lái.",
        bold_prefix="Xe tự hành và Hệ thống Robot nhận thức: ",
    )
    add_bullet(
        doc,
        "Trong các lĩnh vực mà chi phí gán nhãn dữ liệu cực kỳ đắt đỏ (khám phá thuốc mới, mô phỏng vật liệu, kiểm tra không phá hủy thiết bị điện cao áp), Học chủ động Bayes sử dụng tiêu chí BALD (Bayesian Active Learning by Disagreement) để chọn lọc những mẫu giàu thông tin nhất, cắt giảm 40–60% số lượng thí nghiệm hoặc chi phí gán nhãn cần thiết.",
        bold_prefix="Học chủ động (Active Learning) và Tối ưu hóa Bayes: ",
    )

    add_h2(doc, "1.5. Các thách thức mở trong nghiên cứu Học sâu Bayes hiện nay")
    add_body(
        doc,
        "Mặc dù nền tảng lý thuyết đã phát triển mạnh mẽ, Học sâu Bayes vẫn đang đối diện với nhiều bài toán nghiên cứu mở mang tính thời sự cao. Thứ nhất là bài toán mở rộng quy mô và độ trễ suy luận: các phương pháp lấy mẫu Monte Carlo đòi hỏi chạy truyền xuôi T lần (thường T = 30 đến 100), làm tăng chi phí tính toán và bộ nhớ trong các ứng dụng thời gian thực. Thứ hai là việc lựa chọn phân phối tiên nghiệm p(θ) có ý nghĩa trong không gian hàm số: một tiên nghiệm Gauss đẳng hướng N(0, I) đặt lên trọng số chưa chắc đã tạo ra phân phối tiên nghiệm mong muốn trên không gian hàm đầu ra f(x) (Fortuin, 2022). Thứ ba là Hiệu ứng Hậu nghiệm Lạnh (Cold Posterior Effect) được Wenzel và cộng sự (2020) phát hiện, cho thấy việc hạ nhiệt độ hậu nghiệm p(θ | D)^(1/T) với T < 1 (tương đương giảm trọng số KL β < 1 trong ELBO) thường cải thiện hiệu năng thực nghiệm so với hậu nghiệm Bayes chuẩn β = 1. Cuối cùng là sự đánh đổi tinh tế giữa độ chính xác dự đoán, chất lượng hiệu chuẩn xác suất và khả năng phát hiện OOD trên các mạng ReLU — tất cả những vấn đề này sẽ được phân tích sâu cả về mặt toán học ở Chương 2 lẫn kiểm chứng định lượng ở Chương 4.",
    )

    # =========================================================================
    # CHƯƠNG 2: NỀN TẢNG TOÁN HỌC, THUẬT TOÁN HUẤN LUYỆN VÀ SUY LUẬN
    # =========================================================================
    add_chapter(
        doc,
        "CHƯƠNG 2",
        "NỀN TẢNG TOÁN HỌC, THUẬT TOÁN HUẤN LUYỆN VÀ SUY LUẬN TRONG HỌC SÂU BAYES",
        page_break=True,
    )

    add_h2(doc, "2.1. Công thức hóa bài toán Mạng Nơ-ron Bayes (BNN)")
    add_body(
        doc,
        "Xét tập dữ liệu huấn luyện có giám sát D = {(x_i, y_i)}_{i=1}^N với x_i ∈ R^d và đầu ra y_i ∈ R (hồi quy) hoặc y_i ∈ {1, ..., K} (phân loại K lớp). Một Mạng Nơ-ron Bayes (Bayesian Neural Network – BNN) có L lớp được xác định bởi tập hợp trọng số và độ lệch θ = {(W_l, b_l)}_{l=1}^L ∈ R^P. Ba thành phần cấu trúc của mô hình xác suất Bayes bao gồm:",
    )
    add_bullet(doc, "Phân phối tiên nghiệm p(θ) mã hóa niềm tin ban đầu về phân bố trọng số trước khi quan sát dữ liệu, phổ biến nhất là phân phối chuẩn đẳng hướng p(θ) = N(θ | 0, σ²_p I) hoặc tiên nghiệm hỗn hợp tỷ lệ hai thành phần Gauss.", bold_prefix="(1) Phân phối tiên nghiệm (Prior): ")
    add_bullet(doc, "Hàm hợp lý p(D | θ) = ∏_{i=1}^N p(y_i | x_i, θ) giả định các mẫu dữ liệu độc lập có điều kiện khi biết θ. Với hồi quy dị phương sai, p(y | x, θ) = N(y | μ_θ(x), σ²_{a,θ}(x)); với phân loại đa lớp, p(y | x, θ) = Cat(y | Softmax(f_θ(x))).", bold_prefix="(2) Hàm hợp lý (Likelihood): ")
    add_bullet(doc, "Phân phối hậu nghiệm p(θ | D) được suy ra trực tiếp từ Định lý Bayes:", bold_prefix="(3) Phân phối hậu nghiệm (Posterior): ")

    add_equation(doc, "p(θ | D) = [ p(D | θ) · p(θ) ] / p(D) = [ p(D | θ) · p(θ) ] / ∫ p(D | θ') p(θ') dθ'", "2.1")
    add_body(
        doc,
        "Khi cần dự đoán cho một điểm dữ liệu mới x*, phân phối dự đoán hậu nghiệm (Posterior Predictive Distribution) được tính bằng phép tích phân trung bình trên mọi cấu hình trọng số có thể theo xác suất hậu nghiệm:",
    )
    add_equation(doc, "p(y* | x*, D) = ∫ p(y* | x*, θ) · p(θ | D) dθ", "2.2")
    add_body(
        doc,
        "Tuy nhiên, trong mạng nơ-ron sâu, tích phân bằng chứng biên p(D) = ∫ p(D | θ)p(θ)dθ ở mẫu số công thức (2.1) và tích phân dự đoán ở công thức (2.2) là hoàn toàn bất khả giải tích (intractable). Nguyên nhân do ba yếu tố: (i) số chiều P của không gian tham số có thể lên tới hàng chục nghìn đến hàng tỷ, khiến mọi phương pháp tích phân số lưới đều bùng nổ theo lời nguyền số chiều; (ii) ánh xạ f_θ(x) chứa chuỗi hợp hàm phi tuyến nhiều lớp nên không tồn tại cặp tiên nghiệm–hợp lý liên hợp (conjugate prior); và (iii) tính đối xứng hoán vị nơ-ron tạo ra hàng triệu cực trị hậu nghiệm tương đương (multimodality). Toàn bộ các thuật toán Học sâu Bayes hiện đại đều xoay quanh việc xây dựng những phương pháp xấp xỉ hiệu quả cho hai tích phân (2.1) và (2.2).",
    )

    add_h2(doc, "2.2. Suy luận Biến phân (Variational Inference) và thuật toán Bayes by Backprop")

    add_h3(doc, "2.2.1. Xây dựng cận dưới bằng chứng ELBO và phân kỳ KL")
    add_body(
        doc,
        "Ý tưởng cốt lõi của Suy luận Biến phân (Variational Inference – VI) là chuyển bài toán tính tích phân bất khả giải tích sang bài toán tối ưu hóa. Ta đưa vào một họ phân phối xấp xỉ dễ tính toán q_φ(θ) được tham số hóa bởi vector tham số biến phân φ, và tìm φ* sao cho q_φ(θ) gần với phân phối hậu nghiệm thật p(θ | D) nhất theo thước đo phân kỳ Kullback–Leibler (KL):",
    )
    add_equation(doc, "φ* = argmin_φ D_KL( q_φ(θ) ‖ p(θ | D) ) = argmin_φ ∫ q_φ(θ) · log [ q_φ(θ) / p(θ | D) ] dθ", "2.3")
    add_body(
        doc,
        "Khai triển phân kỳ KL bằng cách thay thế p(θ | D) = p(D, θ) / p(D) = p(D | θ)p(θ) / p(D), ta thu được đồng nhất thức cơ bản của Suy luận Biến phân:",
    )
    add_equation(
        doc,
        "D_KL(q_φ(θ) ‖ p(θ | D)) = E_{q_φ}[log q_φ(θ) − log p(θ) − log p(D | θ)] + log p(D)",
        "2.4",
    )
    add_body(
        doc,
        "Chuyển vế và sắp xếp lại, ta biểu diễn được log-bằng chứng log p(D) như sau:",
    )
    add_equation(
        doc,
        "log p(D) = ELBO(φ) + D_KL( q_φ(θ) ‖ p(θ | D) )",
        "2.5",
    )
    add_body(
        doc,
        "Trong đó Cận dưới Bằng chứng (Evidence Lower Bound – ELBO) được định nghĩa là:",
    )
    add_equation(
        doc,
        "ELBO(φ) = E_{q_φ(θ)}[ log p(D | θ) ] − D_KL( q_φ(θ) ‖ p(θ) )",
        "2.6",
    )
    add_body(
        doc,
        "Vì phân kỳ KL luôn không âm (D_KL ≥ 0 theo bất đẳng thức Gibbs) và log p(D) là một hằng số không phụ thuộc vào φ, việc cực tiểu hóa D_KL(q_φ(θ) ‖ p(θ | D)) tương đương tuyệt đối với việc cực đại hóa ELBO(φ), hay cực tiểu hóa hàm mục tiêu năng lượng tự do biến phân F(D, φ) = −ELBO(φ):",
    )
    add_equation(
        doc,
        "F(D, φ) = D_KL( q_φ(θ) ‖ p(θ) ) − E_{q_φ(θ)}[ log p(D | θ) ]",
        "2.7",
    )
    add_body(
        doc,
        "Phương trình (2.7) thể hiện một sự cân bằng triết học sâu sắc giữa hai lực đối nghịch (nguyên lý Dao cạo Occam tự động): số hạng thứ hai −E_q[log p(D | θ)] là chi phí khớp dữ liệu (data-dependent likelihood cost) thúc đẩy mô hình giải thích chính xác dữ liệu quan sát; số hạng thứ nhất D_KL(q_φ(θ) ‖ p(θ)) là chi phí độ phức tạp (complexity cost) phạt mạnh những trọng số lệch xa phân phối tiên nghiệm p(θ) hoặc có phương sai co quá hẹp, từ đó ngăn chặn hiệu quả hiện tượng quá khớp (overfitting). Đáng chú ý, vì ta tối thiểu hóa Reverse KL là D_KL(q ‖ p), phân phối xấp xỉ q_φ có tính chất tìm cực trị cục bộ (mode-seeking): tại những vùng p(θ | D) ≈ 0, q_φ(θ) bắt buộc phải tiến về 0 để tránh tỷ số q/p bùng nổ tới vô cùng, dẫn tới xu hướng bám chặt vào một cực trị trội của hậu nghiệm đa đỉnh như minh họa ở Hình 2.1.",
    )

    add_epu_figure(
        doc,
        figures_dir / "fig2_1_variational_vi_elbo.png",
        "Hình 2.1. (a) So sánh hành vi xấp xỉ hậu nghiệm đa đỉnh của Suy luận Biến phân (mode-seeking), Xấp xỉ Laplace và ước lượng điểm MAP; (b) Quá trình cực đại hóa cận dưới biến phân ELBO làm thu hẹp khoảng cách KL tới log-bằng chứng.",
        width_cm=14.8,
    )

    add_h3(doc, "2.2.2. Giả định Mean-Field và Công thức đóng của KL Gauss")
    add_body(
        doc,
        "Trong thuật toán Bayes by Backprop (Blundell và cộng sự, 2015), họ phân phối biến phân phổ biến nhất là Xấp xỉ Trường trung bình Gauss (Mean-Field Gaussian Variational Family), giả định các trọng số độc lập có điều kiện với tham số φ = {(μ_k, ρ_k)}_{k=1}^P:",
    )
    add_equation(
        doc,
        "q_φ(θ) = ∏_{k=1}^P N(θ_k | μ_k, σ²_k),   với   σ_k = softplus(ρ_k) = log(1 + exp(ρ_k))",
        "2.8",
    )
    add_body(
        doc,
        "Việc tham số hóa độ lệch chuẩn thông qua hàm softplus(ρ_k) đảm bảo σ_k > 0 trên toàn bộ miền thực ρ_k ∈ (−∞, +∞) mà không cần ràng buộc hộp khi tối ưu bằng gradient descent. Khi tiên nghiệm là phân phối chuẩn đẳng hướng p(θ_k) = N(0, σ²_p), phân kỳ KL giữa q_φ và p có công thức đóng giải tích chính xác:",
    )
    add_equation(
        doc,
        "D_KL(q_φ(θ) ‖ p(θ)) = ∑_{k=1}^P [ log(σ_p / σ_k) + (σ²_k + μ²_k) / (2 σ²_p) − 1/2 ]",
        "2.9",
    )
    add_body(
        doc,
        "Từ công thức (2.9), đạo hàm giải tích của thành phần KL theo từng tham số biến phân (μ_k, ρ_k) thu được ngay lập tức:",
    )
    add_equation(
        doc,
        "∂D_KL / ∂μ_k = μ_k / σ²_p;     ∂D_KL / ∂ρ_k = (σ_k / σ²_p − 1 / σ_k) · sigmoid(ρ_k)",
        "2.10",
    )
    add_body(
        doc,
        "Ngoài tiên nghiệm Gauss đơn, Blundell và cộng sự (2015) còn đề xuất Tiên nghiệm Hỗn hợp Tỷ lệ (Scale Mixture Prior) p(θ_k) = π·N(0, σ²_1) + (1 − π)·N(0, σ²_2) với σ_1 > σ_2 ≪ 1 (đỉnh nhọn tại 0 kết hợp đuôi dày, giống phân phối spike-and-slab) nhằm khuyến khích tính thưa trọng số. Trong trường hợp tiên nghiệm hỗn hợp, số hạng KL được ước lượng không chệch bằng Monte Carlo: D_KL ≈ (1/S) ∑_s [log q_φ(θ^(s)) − log p(θ^(s))].",
    )

    add_h3(doc, "2.2.3. Thủ thuật Tái tham số hóa và Tái tham số hóa Cục bộ (Local Reparameterization Trick)")
    add_body(
        doc,
        "Thách thức kỹ thuật lớn nhất khi cực tiểu hóa F(D, φ) bằng lan truyền ngược là đạo hàm của kỳ vọng ∇_φ E_{q_φ(θ)}[f(θ)] không thể đi xuyên qua nút lấy mẫu ngẫu nhiên θ ~ q_φ(θ). Nếu sử dụng bộ ước lượng Score-Function (REINFORCE), phương sai của gradient quá lớn khiến mạng nơ-ron không thể hội tụ. Thủ thuật Tái tham số hóa (Reparameterization Trick – Kingma & Welling, 2014; Blundell và cộng sự, 2015) giải quyết triệt để vấn đề này bằng cách tách nguồn nhiễu ngẫu nhiên ra thành biến phụ độc lập ε ~ N(0, I) và biểu diễn trọng số như một phép biến đổi khả vi tất định:",
    )
    add_equation(doc, "θ = g(φ, ε) = μ + softplus(ρ) ⊙ ε,   với   ε ~ N(0, I)", "2.11")
    add_body(
        doc,
        "Nhờ phép biến đổi (2.11), bổ đề đạo hàm của Blundell và cộng sự (2015) cho phép đưa toán tử đạo hàm vào bên trong dấu kỳ vọng, từ đó áp dụng trực tiếp thuật toán lan truyền ngược chuẩn:",
    )
    add_equation(
        doc,
        "∂F / ∂μ = ∂f / ∂θ + ∂D_KL / ∂μ;     ∂F / ∂ρ = (∂f / ∂θ) ⊙ ε · sigmoid(ρ) + ∂D_KL / ∂ρ",
        "2.12",
    )
    add_body(
        doc,
        "Tuy nhiên, nếu dùng chung một mẫu trọng số θ^(s) cho toàn bộ mini-batch gồm B mẫu dữ liệu, các gradient giữa các mẫu trong cùng lô bị tương quan mạnh, làm phương sai của bộ ước lượng gradient tỷ lệ bậc nhất theo kích thước lô. Kingma, Salimans và Welling (2015) đã đề xuất Thủ thuật Tái tham số hóa Cục bộ (Local Reparameterization Trick – LRT), chuyển phép lấy mẫu từ không gian ma trận trọng số W ∈ R^{D_in × D_out} sang không gian tiền kích hoạt đầu ra Z = A·W + b ∈ R^{B × D_out}. Do các phần tử W_{ij} ~ N(μ_{ij}, σ²_{ij}) độc lập Gauss, phân phối có điều kiện của tiền kích hoạt Z_{mj} cho mẫu thứ m trong mini-batch là phân phối chuẩn chính xác:",
    )
    add_equation(
        doc,
        "Z_{mj} | A_m ~ N( γ_{mj}, δ²_{mj} ),   với   γ_{mj} = ∑_i A_{mi} μ_{ij} + μ_{b,j},   δ²_{mj} = ∑_i A²_{mi} σ²_{ij} + σ²_{b,j}",
        "2.13",
    )
    add_body(
        doc,
        "Khi đó ta lấy mẫu độc lập cho từng mẫu trong mini-batch: Z_{mj} = γ_{mj} + δ_{mj} · ε_{mj} với ε_{mj} ~ N(0, 1). Chứng minh toán học của Kingma và cộng sự (2015) khẳng định phương sai của bộ ước lượng gradient theo LRT giảm theo tỷ lệ O(1/B) so với lấy mẫu trọng số toàn cục, đồng thời giảm mạnh số lượng số ngẫu nhiên cần sinh từ O(D_in · D_out) xuống chỉ còn O(B · D_out). Đây chính là kỹ thuật được nhóm học viên cài đặt tường minh (với đạo hàm giải tích chính xác) trong mô-đun BayesByBackpropNet ở Chương 3.",
    )

    add_epu_figure(
        doc,
        figures_dir / "fig2_2_reparam_trick.png",
        "Hình 2.2. Đồ thị tính toán so sánh (a) Lấy mẫu trọng số trực tiếp làm gián đoạn luồng đạo hàm ngược và (b) Thủ thuật tái tham số hóa tách nhiễu ε độc lập cho phép lan truyền ngược giải tích tới tham số biến phân (μ, ρ).",
        width_cm=14.6,
    )

    add_h3(doc, "2.2.4. Huấn luyện theo Mini-batch, KL Annealing và Hiệu ứng Cold Posterior")
    add_body(
        doc,
        "Khi huấn luyện trên tập dữ liệu gồm N mẫu chia thành M mini-batch (mỗi lô cỡ B), để hàm mất mát toàn tập là tổng trung bình đúng tỷ lệ trên M lô, số hạng KL phải được chia theo hệ số chuẩn hóa 1/N (khi mất mát dữ liệu tính trung bình trên từng mẫu) hoặc 1/M (theo Graves, 2011). Hơn nữa, trong giai đoạn đầu huấn luyện, nếu áp đặt toàn bộ lực phạt KL ngay lập tức, trọng số có xu hướng bị kéo sập về tiên nghiệm 0 trước khi mạng kịp học đặc trưng dữ liệu (hiện tượng posterior collapse). Do đó, thực hành chuẩn sử dụng lịch tăng dần KL (KL Warmup / Annealing) kết hợp hệ số điều chỉnh β (liên hệ trực tiếp với nhiệt độ hậu nghiệm T = β trong Cold Posterior Effect – Wenzel và cộng sự, 2020):",
    )
    add_equation(
        doc,
        "L_batch(φ; t) = (1/B) ∑_{i∈B} [ −log p(y_i | x_i, θ) ] + (β · α_t / N) · D_KL(q_φ(θ) ‖ p(θ))",
        "2.14",
    )
    add_body(
        doc,
        "Trong đó α_t = min(1, t / T_warmup) tăng tuyến tính từ 0 đến 1 trong T_warmup epoch đầu tiên. Thuật toán 2.1 trình bày đầy đủ quy trình huấn luyện và suy luận của Bayes by Backprop sử dụng Local Reparameterization Trick.",
    )

    add_algorithm_box(
        doc,
        "Thuật toán 2.1. Huấn luyện và Suy luận Bayes by Backprop với Local Reparameterization Trick",
        [
            "Đầu vào: Tập dữ liệu D = {(x_i, y_i)}_{i=1}^N; kiến trúc mạng L lớp; tiên nghiệm σ_p; trọng số KL β; số epoch E; tốc độ học η; số mẫu suy luận Monte Carlo T.",
            "Khởi tạo: Với mỗi lớp l = 1..L, khởi tạo μ_W^(l) theo Xavier/He, μ_b^(l) = 0, ρ_W^(l) = −3.0, ρ_b^(l) = −3.0.",
            "1. Giai đoạn Huấn luyện (với epoch t = 1..E):",
            "   a) Tính hệ số KL warmup: α_t ← min(1.0, t / T_warmup); đặt hệ số phạt γ_KL ← (β · α_t) / N.",
            "   b) Xáo trộn D và lặp qua từng mini-batch B_k có kích thước B:",
            "      – Truyền xuôi LRT: với mỗi lớp l, tính σ_W = softplus(ρ_W), σ_b = softplus(ρ_b); tính kỳ vọng tiền kích hoạt Γ = A·μ_W + μ_b và phương sai Δ² = (A⊙A)·(σ_W⊙σ_W) + σ_b²; lấy mẫu ε ~ N(0, I) và tính Z = Γ + Δ ⊙ ε.",
            "      – Tính độ mất mát dữ liệu L_data (Heteroscedastic Gaussian NLL cho hồi quy hoặc Cross-Entropy cho phân loại) và tổng KL giải tích theo công thức (2.9).",
            "      – Lan truyền ngược giải tích tính (∂L_data/∂μ, ∂L_data/∂ρ) qua đường tái tham số hóa và cộng thêm γ_KL · (∂D_KL/∂μ, ∂D_KL/∂ρ) theo công thức (2.10).",
            "      – Cập nhật toàn bộ tham số φ = {μ, ρ} bằng bộ tối ưu Adam với tốc độ học η.",
            "2. Giai đoạn Suy luận Hậu nghiệm tại điểm x* (với s = 1..T):",
            "   a) Lấy mẫu độc lập bộ trọng số toàn cục θ^(s) = μ + softplus(ρ) ⊙ ε^(s), ε^(s) ~ N(0, I).",
            "   b) Chạy truyền xuôi để thu được (μ_s(x*), σ²_{a,s}(x*)) (hồi quy) hoặc p_s(y|x*) (phân loại).",
            "   c) Trả về kỳ vọng dự đoán và phân tách Aleatoric / Epistemic theo công thức (1.2) và (1.3).",
        ],
    )

    add_h2(doc, "2.3. Monte Carlo Dropout dưới góc nhìn Xấp xỉ Biến phân")
    add_body(
        doc,
        "Dropout (Srivastava và cộng sự, 2014) vốn được phát minh như một kỹ thuật điều chuẩn ngẫu nhiên tắt các nút ẩn với xác suất p trong quá trình huấn luyện để chống quá khớp. Một bước ngoặt lý thuyết quan trọng xảy ra khi Gal và Ghahramani (2016) tại ICML chứng minh rằng mạng nơ-ron sâu được huấn luyện bằng Dropout kết hợp suy giảm trọng số L2 (Weight Decay) chính là một phép xấp xỉ biến phân cho Quá trình Gauss Sâu (Deep Gaussian Process – DGP).",
    )
    add_body(
        doc,
        "Cụ thể, xét họ phân phối biến phân q_φ(W_l) đặt lên ma trận trọng số W_l ∈ R^{K_{l-1} × K_l} của lớp thứ l được định nghĩa thông qua biến ngẫu nhiên Bernoulli z_{l,j} ~ Bernoulli(1 − p_l):",
    )
    add_equation(
        doc,
        "W_l = M_l · diag(z_l),   với   z_{l,j} ~ Bernoulli(1 − p_l),   j = 1, ..., K_{l-1}",
        "2.15",
    )
    add_body(
        doc,
        "Trong đó M_l là ma trận tham số biến phân cần học. Khi xấp xỉ phân phối nhị phân này bằng hỗn hợp hai phân phối Gauss có phương sai nhỏ quanh 0 và M_l, Gal và Ghahramani (2016) chứng minh rằng phân kỳ KL giữa q_φ(W_l) và tiên nghiệm chuẩn p(W_l) xấp xỉ chính xác với chuẩn Frobenius bình phương của ma trận tham số:",
    )
    add_equation(
        doc,
        "D_KL( q_φ(W_l) ‖ p(W_l) ) ≈ [ (1 − p_l) · l² / 2 ] · ‖M_l‖²_F + const",
        "2.16",
    )
    add_body(
        doc,
        "Thay (2.16) vào hàm mục tiêu biến phân ELBO (2.7) và lấy một mẫu Monte Carlo cho mỗi bước cập nhật mini-batch, hàm mất mát biến phân trở nên đồng nhất tuyệt đối với hàm mất mát học sâu truyền thống có Dropout và L2 Weight Decay với hệ số điều chuẩn λ = (1 − p)l² / (2Nτ). Điểm khác biệt mang tính bản chất nằm ở pha suy luận (test time): thay vì tắt Dropout và nhân trọng số với (1 − p) như chuẩn thống kê điểm thông thường, Monte Carlo Dropout giữ nguyên mặt nạ Dropout ngẫu nhiên bật trong T lần truyền xuôi độc lập để ước lượng tích phân dự đoán hậu nghiệm (2.2):",
    )
    add_equation(
        doc,
        "p̂(y* | x*, D) ≈ (1/T) ∑_{t=1}^T p(y* | x*, Ŵ^(t)),   với   Ŵ^(t) ~ q_φ(W)",
        "2.17",
    )
    add_body(
        doc,
        "Ưu điểm lớn nhất của MC Dropout là tính đơn giản vượt trội: không làm tăng số lượng tham số mạng (so với tăng gấp đôi tham số ở Bayes by Backprop), tương thích trực tiếp với mọi kiến trúc CNN, RNN hay Transformer hiện có và giữ nguyên tốc độ huấn luyện. Tuy vậy, nghiên cứu lý thuyết sau đó (Osband, 2016; Folgoc và cộng sự, 2021) chỉ ra một nhược điểm tinh tế của MC Dropout: phương sai của phân phối biến phân q_φ phụ thuộc cứng vào tỷ lệ dropout p cố định thay vì co hẹp tự động khi kích thước dữ liệu N tăng lên, dẫn tới nguy cơ đánh giá chưa chuẩn độ bất định Epistemic trong các vùng ngoại suy xa hoặc đòi hỏi tinh chỉnh kỹ tỷ lệ p và hệ số weight decay.",
    )

    add_algorithm_box(
        doc,
        "Thuật toán 2.2. Huấn luyện và Suy luận Monte Carlo Dropout (Gal & Ghahramani, 2016)",
        [
            "Đầu vào: Tập dữ liệu D; kiến trúc mạng L lớp; tỷ lệ Dropout p ∈ (0, 1); hệ số suy giảm trọng số λ; số lần truyền xuôi kiểm thử T.",
            "1. Giai đoạn Huấn luyện:",
            "   a) Tối thiểu hóa hàm mất mát L(M) = (1/N) ∑_i L_data(y_i, f(x_i; M, z_i)) + (λ/2) ∑_l ‖M_l‖²_F bằng Adam, trong đó mặt nạ Inverted Dropout z_{l,j} ~ Bernoulli(1−p)/(1−p) được lấy mẫu mới cho từng lớp ẩn ở mỗi bước.",
            "2. Giai đoạn Suy luận Monte Carlo tại điểm đầu vào x*:",
            "   a) Vẫn kích hoạt chế độ Dropout (không tắt mặt nạ ngẫu nhiên).",
            "   b) Thực hiện T lần truyền xuôi độc lập với các mặt nạ z^(1), ..., z^(T) để thu tập đầu ra {μ_t(x*), σ²_{a,t}(x*)}_{t=1}^T (hồi quy) hoặc {p_t(y|x*)}_{t=1}^T (phân loại).",
            "   c) Hồi quy: μ̂ = (1/T)∑_t μ_t; σ²_a = (1/T)∑_t σ²_{a,t}; σ²_e = (1/T)∑_t (μ_t − μ̂)²; σ²_total = σ²_a + σ²_e.",
            "   d) Phân loại: p̄ = (1/T)∑_t p_t; H_total = H[p̄]; H_aleatoric = (1/T)∑_t H[p_t]; BALD = H_total − H_aleatoric.",
        ],
    )

    add_h2(doc, "2.4. Xấp xỉ Laplace (Laplace Approximation) và Last-Layer Laplace")
    add_body(
        doc,
        "Khác với Suy luận Biến phân phải sửa đổi toàn bộ quá trình huấn luyện, Xấp xỉ Laplace (MacKay, 1992; Ritter và cộng sự, 2018; Daxberger và cộng sự, 2021) là một phương pháp Bayes hậu xử lý (post-hoc Bayesian inference) mạnh mẽ. Ý tưởng xuất phát từ phép khai triển Taylor bậc hai của log-hậu nghiệm chưa chuẩn hóa L(θ) = log p(D | θ) + log p(θ) xung quanh điểm cực đại hậu nghiệm θ_MAP (nơi gradient bậc nhất triệt tiêu: ∇L(θ_MAP) = 0):",
    )
    add_equation(
        doc,
        "L(θ) ≈ L(θ_MAP) − (1/2) (θ − θ_MAP)^T H (θ − θ_MAP),   với   H = −∇²_θ L(θ)|_{θ=θ_MAP}",
        "2.18",
    )
    add_body(
        doc,
        "Lấy hàm mũ hai vế của (2.18) và chuẩn hóa, ta nhận được xấp xỉ Gauss cục bộ cho phân phối hậu nghiệm xung quanh θ_MAP:",
    )
    add_equation(
        doc,
        "p(θ | D) ≈ q_Laplace(θ) = N( θ | θ_MAP, Σ ),   với   Σ = H⁻¹",
        "2.19",
    )
    add_body(
        doc,
        "Trong mạng nơ-ron sâu, hai trở ngại lớn cản trở việc áp dụng trực tiếp công thức (2.19) lên toàn bộ mạng: (i) ma trận Hessian toàn phần có kích thước P × P (quá lớn để lưu trữ và nghịch đảo) và (ii) do hàm mất mát mạng nơ-ron phi lồi, Hessian thật tại θ_MAP có thể có trị riêng âm (không xác định dương), khiến ma trận hiệp phương sai Σ không hợp lệ. Để khắc phục đồng thời cả hai vấn đề, Daxberger và cộng sự (2021) đã chuẩn hóa kiến trúc Last-Layer Laplace Approximation kết hợp xấp xỉ ma trận Generalized Gauss-Newton (GGN).",
    )
    add_body(
        doc,
        "Cụ thể, ta giữ cố định bộ trích xuất đặc trưng φ(x) ∈ R^D (đầu ra của lớp ẩn cuối cùng, có bổ sung thành phần hằng số 1 cho bias) và chỉ thực hiện suy luận Bayes chính xác trên ma trận trọng số lớp cuối W_L. Với tiên nghiệm Gauss đẳng hướng độ chính xác τ = 1/σ²_p, ma trận GGN Hessian được chứng minh luôn xác định dương tuyệt đối và có dạng giải tích cực kỳ gọn nhẹ:",
    )
    add_equation(
        doc,
        "H_reg = ∑_{i=1}^N [ 1 / σ²_a(x_i) ] · φ(x_i) φ(x_i)^T + τ · I_D   (Hồi quy dị phương sai)",
        "2.20",
    )
    add_equation(
        doc,
        "H_cls^(k,c) = ∑_{i=1}^N ( p_{ik} δ_{kc} − p_{ik} p_{ic} ) · φ(x_i) φ(x_i)^T + τ δ_{kc} I_D   (Phân loại K lớp)",
        "2.21",
    )
    add_body(
        doc,
        "Trong công thức (2.21), p_{ik} = Softmax(f(x_i))_k và δ_{kc} là ký hiệu Kronecker. Ma trận hiệp phương sai hậu nghiệm Σ = H⁻¹ chỉ có kích thước D × D (hồi quy) hoặc (KD) × (KD) (phân loại), dễ dàng tính nghịch đảo chính xác trong vài mili-giây. Đặc biệt, trong bài toán hồi quy, tích phân dự đoán hậu nghiệm (2.2) có nghiệm đóng chính xác không cần lấy mẫu Monte Carlo:",
    )
    add_equation(
        doc,
        "σ²_epistemic(x*) = φ(x*)^T Σ φ(x*);     σ²_total(x*) = σ²_a(x*) + φ(x*)^T Σ φ(x*)",
        "2.22",
    )
    add_body(
        doc,
        "Còn trong bài toán phân loại đa lớp, ta có thể lấy mẫu hiệu quả từ phân phối hậu nghiệm lớp cuối W_L^(s) ~ N(W_{L,MAP}, Σ) bằng phân rã Cholesky L·L^T = Σ (chỉ cần truyền xuôi qua bộ trích xuất đặc trưng φ(x*) đúng MỘT lần duy nhất!) hoặc áp dụng xấp xỉ Probit của MacKay (1992). Công trình của Kristiadi, Hein và Hennig (2020) tại ICML thậm chí đã chứng minh về mặt lý thuyết rằng chỉ cần áp dụng Laplace lên duy nhất lớp cuối (Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks) là đã đủ để phá vỡ tình trạng tự tin tuyệt đối 100% trên dữ liệu OOD của mạng ReLU!",
    )

    add_algorithm_box(
        doc,
        "Thuật toán 2.3. Last-Layer Laplace Approximation với Ma trận GGN Hessian",
        [
            "Đầu vào: Mạng nơ-ron đã huấn luyện MAP đạt θ_MAP; tập dữ liệu huấn luyện D; độ chính xác tiên nghiệm τ > 0.",
            "1. Trích xuất ma trận đặc trưng mở rộng Φ = [φ(x_1), ..., φ(x_N)]^T ∈ R^{N×D} (có cột 1 cho bias) từ lớp ẩn cuối.",
            "2. Xây dựng ma trận GGN Hessian H:",
            "   – Nếu Hồi quy: tính trọng số nghịch đảo phương sai w_i = 1 / σ²_a(x_i), sau đó tính H ← Φ^T diag(w) Φ + τ I_D.",
            "   – Nếu Phân loại K lớp: tính xác suất P = Softmax(Φ W_{L,MAP}), xây dựng ma trận khối (KD × KD) theo công thức (2.21) và cộng τ I_{KD}.",
            "3. Tính ma trận hiệp phương sai hậu nghiệm Σ ← H⁻¹ (và phân rã Cholesky L sao cho L L^T = Σ cho bài toán phân loại).",
            "4. Suy luận tại điểm mới x*: trích xuất φ* = φ(x*) đúng 1 lần:",
            "   – Hồi quy: trả về công thức đóng μ(x*) = φ*^T w_MAP, σ²_e(x*) = φ*^T Σ φ*, σ²_total = σ²_a(x*) + σ²_e(x*).",
            "   – Phân loại: sinh S mẫu trọng số lớp cuối w^(s) = w_MAP + L ε^(s), tính p_s = Softmax(φ*^T W^(s)) và tổng hợp xác suất, Entropy, BALD.",
        ],
    )

    add_h2(doc, "2.5. Tổ hợp Sâu (Deep Ensembles) dưới góc nhìn Suy luận Bayes Đa cực trị")
    add_body(
        doc,
        "Lakshminarayanan, Pritzel và Blundell (2017) đề xuất phương pháp Deep Ensembles cực kỳ đơn giản nhưng hiệu quả đáng kinh ngạc: huấn luyện độc lập M mạng nơ-ron có cùng kiến trúc (thường M = 5 đến 10) với các hạt giống khởi tạo trọng số ngẫu nhiên khác nhau và thứ tự xáo trộn mini-batch khác nhau, tối ưu hóa theo hàm hợp lý chuẩn (Proper Scoring Rule như Heteroscedastic Gaussian NLL hoặc Cross-Entropy). Tại thời điểm dự đoán, đầu ra là phân phối hỗn hợp đều của M thành viên:",
    )
    add_equation(
        doc,
        "p_ens(y* | x*) = (1/M) ∑_{m=1}^M p(y* | x*, θ_m)",
        "2.23",
    )
    add_body(
        doc,
        "Đối với bài toán hồi quy dị phương sai, mỗi thành viên m trả về một phân phối chuẩn N(μ_m(x*), σ²_{a,m}(x*)). Khớp hai mô-men đầu tiên của hỗn hợp Gauss (2.23) cho ra công thức kỳ vọng và phân tách phương sai chính xác hoàn toàn khớp với Luật Tổng Phương sai (1.2):",
    )
    add_equation(
        doc,
        "μ_ens(x*) = (1/M) ∑_{m=1}^M μ_m(x*);     σ²_total(x*) = (1/M) ∑_{m=1}^M σ²_{a,m}(x*) + (1/M) ∑_{m=1}^M (μ_m(x*) − μ_ens(x*))²",
        "2.24",
    )
    add_body(
        doc,
        "Trong nhiều năm, Deep Ensembles từng bị xem là một đối thủ \"phi-Bayes\" (non-Bayesian baseline). Tuy nhiên, hai công trình lý thuyết đột phá của Fort, Hu và Lakshminarayanan (2019) cùng Wilson và Izmailov (2020) tại NeurIPS đã thay đổi hoàn toàn nhận thức này. Bằng cách khảo sát hình học cảnh quan hàm mất mát (loss landscape), Fort và cộng sự (2019) chỉ ra rằng các phương pháp đơn cực trị như Mean-Field VI, MC Dropout hay Laplace chỉ lấy mẫu cục bộ xung quanh MỘT bồn hút duy nhất (single basin of attraction), khiến các hàm mẫu tạo ra có độ đa dạng chức năng thấp. Trái lại, mỗi thành viên trong Deep Ensembles nhờ khởi tạo ngẫu nhiên độc lập sẽ hội tụ vào một bồn hút cực trị khác biệt hoàn toàn trong không gian hậu nghiệm đa đỉnh. Wilson và Izmailov (2020) chứng minh rằng xét về chất lượng xấp xỉ tích phân BMA (2.2), trung bình hóa trên M cực trị đa dạng của Deep Ensembles thực chất là một dạng suy luận Bayes đa cực trị hiệu quả hơn hẳn so với việc tích phân cực kỳ chính xác nhưng chỉ trong một đỉnh duy nhất.",
    )

    add_algorithm_box(
        doc,
        "Thuật toán 2.4. Huấn luyện và Suy luận Tổ hợp Sâu (Deep Ensembles)",
        [
            "Đầu vào: Tập dữ liệu D; số thành viên M; kiến trúc mạng; hàm mất mát Proper Scoring Rule (Heteroscedastic NLL hoặc Cross-Entropy) kèm điều chuẩn L2.",
            "1. Giai đoạn Huấn luyện (có thể song song hóa hoàn toàn trên M tiến trình):",
            "   – Với m = 1..M: khởi tạo ngẫu nhiên độc lập trọng số θ_m^(0) với seed_m; huấn luyện mô hình θ_m trên D với thứ tự xáo trộn lô ngẫu nhiên độc lập.",
            "2. Giai đoạn Suy luận tại điểm x*:",
            "   – Tính dự đoán từ cả M thành viên {θ_1, ..., θ_M}.",
            "   – Tổng hợp phân phối hỗn hợp theo công thức (2.23) và phân tách Aleatoric / Epistemic theo (2.24) (hồi quy) hoặc (1.3) (phân loại).",
        ],
    )

    add_h2(doc, "2.6. Phương pháp Lấy mẫu MCMC (HMC, SGLD, SWAG) và So sánh Tổng hợp")
    add_body(
        doc,
        "Bên cạnh các phương pháp biến phân, Laplace và Ensembles, nhánh phương pháp lấy mẫu Markov Chain Monte Carlo (MCMC) đóng vai trò chuẩn vàng tiệm cận (asymptotically exact) cho Học sâu Bayes. Hamiltonian Monte Carlo (HMC – Neal, 1996) mô phỏng động lực học Hamilton trong không gian pha mở rộng (θ, r) bằng bước tích phân leapfrog, giúp di chuyển xa trong không gian nhiều chiều với tỷ lệ chấp nhận cao nhưng đòi hỏi tính gradient trên toàn bộ tập dữ liệu nên khó mở rộng. Để khắc phục, Stochastic Gradient Langevin Dynamics (SGLD – Welling & Teh, 2011) tiêm nhiễu Gauss có tỷ lệ theo tốc độ học giảm dần ε_t vào bước cập nhật mini-batch SGD:",
    )
    add_equation(
        doc,
        "θ_{t+1} = θ_t + (ε_t / 2) · [ ∇ log p(θ_t) + (N/B) ∑_{i∈B_t} ∇ log p(y_i | x_i, θ_t) ] + η_t,   η_t ~ N(0, ε_t I)",
        "2.25",
    )
    add_body(
        doc,
        "Gần đây hơn, SWAG (Maddox và cộng sự, 2019) tận dụng chính quỹ đạo các điểm trọng số ở cuối giai đoạn huấn luyện SGD với tốc độ học hằng số cao để ước lượng trung bình θ_SWA và ma trận hiệp phương sai hạng thấp cộng đường chéo (diagonal + low-rank covariance), tạo nên cầu nối hiệu quả giữa SGLD và Xấp xỉ Laplace. Hình 2.3 và Bảng 2.1 tổng hợp cấu trúc biểu diễn, cơ chế suy luận, độ phức tạp và ưu nhược điểm của toàn bộ các phương pháp trọng tâm trong báo cáo.",
    )

    add_epu_figure(
        doc,
        figures_dir / "fig2_3_bdl_methods_comparison_diagram.png",
        "Hình 2.3. Sơ đồ so sánh cơ chế biểu diễn tham số và suy luận dự đoán của 5 mô hình được khảo sát thực nghiệm trong chuyên đề.",
        width_cm=15.0,
    )

    add_epu_table(
        doc,
        "Bảng 2.1. So sánh toàn diện về nền tảng toán học, chi phí tính toán và đặc tính của 5 mô hình nghiên cứu",
        ["Tiêu chí", "Deterministic MLP", "MC Dropout", "Bayes by Backprop", "Last-Layer Laplace", "Deep Ensembles"],
        [
            ["Xấp xỉ hậu nghiệm", "Điểm δ(θ − θ_MAP)", "Biến phân Bernoulli (xấp xỉ DGP)", "Biến phân Gauss Mean-Field q(μ, σ)", "Gauss cục bộ N(θ_MAP, H⁻¹) lớp cuối", "Hỗn hợp M cực trị đa dạng"],
            ["Số lượng tham số", "1 × P", "1 × P", "2 × P (μ và ρ)", "1 × P + O(D²)", "M × P"],
            ["Chi phí huấn luyện", "1 × (Cơ sở)", "~1.1–1.2 ×", "~1.5–2.0 ×", "1 × + 1 lượt duyệt GGN", "M × (song song được)"],
            ["Chi phí suy luận", "1 ×", "T × truyền xuôi", "T × truyền xuôi", "1 × trích đặc trưng + đóng/MC lớp cuối", "M × truyền xuôi"],
            ["Tính chất đa cực trị", "Đơn cực trị", "Đơn cực trị", "Đơn cực trị (mode-seeking)", "Đơn cực trị cục bộ", "Đa cực trị (Multimodal)"],
            ["Đo bất định Epistemic", "Không (σ_e = 0)", "Có (qua mẫu mặt nạ)", "Có (qua phân phối trọng số)", "Có (GGN công thức đóng/MC)", "Có (bất đồng giữa M mạng)"],
            ["Ưu điểm nổi bật", "Nhanh nhất, đơn giản nhất", "Dễ tích hợp, không tăng tham số", "Chặt chẽ toán học, KL tường minh", "Hậu xử lý, hiệu chuẩn xuất sắc, siêu nhanh", "Độ chính xác và NLL/OOD rất mạnh"],
            ["Hạn chế chính", "Quá tự tin cực độ, sụp đổ trên OOD", "Nhạy với tỷ lệ p, phương sai không co theo N", "Khó tối ưu trên mạng rất sâu, nhạy β", "Phụ thuộc chất lượng đặc trưng lớp áp chót", "Tốn bộ nhớ và chi phí huấn luyện gấp M lần"],
        ],
        col_widths_cm=[2.6, 2.3, 2.5, 2.7, 2.7, 2.7],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.JUSTIFY] * 5,
        font_size=9.5,
    )

    add_h2(doc, "2.7. Cơ sở toán học các thước đo đánh giá chất lượng Độ bất định và Hiệu chuẩn")
    add_body(
        doc,
        "Khác với học máy truyền thống chỉ tập trung vào độ chính xác (Accuracy) hay sai số bình phương trung bình (RMSE), việc đánh giá mô hình Học sâu Bayes đòi hỏi một hệ thống thước đo xác suất chặt chẽ bao phủ bốn khía cạnh: quy tắc chấm điểm chuẩn (Proper Scoring Rules), độ hiệu chuẩn xác suất (Calibration), phát hiện ngoài phân phối (OOD Detection) và ra quyết định chọn lọc (Selective Prediction).",
    )
    add_bullet(
        doc,
        "Một quy tắc chấm điểm S(p, y) gọi là chuẩn nghiêm ngặt (Strictly Proper Scoring Rule) nếu kỳ vọng của nó đạt cực trị duy nhất khi và chỉ khi phân phối dự đoán p trùng khớp tuyệt đối với phân phối sinh dữ liệu thật p*. Hai thước đo kinh điển là Negative Log-Likelihood (NLL) và Brier Score. Trong hồi quy Gauss: NLL = (1/N) ∑ [0.5 log(2π σ²_i) + (y_i − μ_i)² / (2 σ²_i)], phạt cực nặng khi mô hình sai lệch lớn nhưng lại báo phương sai σ²_i quá nhỏ (quá tự tin). Trong phân loại K lớp: Brier = (1/N) ∑_i ∑_{k=1}^K (p_{ik} − 1[y_i = k])², nhạy cảm với toàn bộ vector xác suất và ổn định số học hơn NLL.",
        bold_prefix="1. Quy tắc chấm điểm chuẩn (NLL và Brier Score): ",
    )
    add_bullet(
        doc,
        "Một mô hình phân loại được gọi là hiệu chuẩn hoàn hảo nếu trong tập các mẫu có độ tự tin dự đoán p̂ = α, tỷ lệ phân loại đúng thực tế cũng bằng đúng α. Chia khoảng độ tự tin [0, 1] thành B khoảng (bins) B_1, ..., B_B, Sai số Hiệu chuẩn Kỳ vọng (Expected Calibration Error – ECE) và Sai số Hiệu chuẩn Cực đại (MCE) được định nghĩa như sau:",
        bold_prefix="2. Hiệu chuẩn xác suất (ECE, MCE và Biểu đồ Độ tin cậy): ",
    )
    add_equation(
        doc,
        "ECE = ∑_{b=1}^B (|B_b| / N) · | acc(B_b) − conf(B_b) |;     MCE = max_{b=1..B} | acc(B_b) − conf(B_b) |",
        "2.26",
    )
    add_bullet(
        doc,
        "Đối với bài toán hồi quy xác suất, chất lượng khoảng dự đoán mức tin cậy (1 − α) = 95% (tức μ̂ ± 1.96 σ_total) được đánh giá đồng thời bằng hai chỉ số: Tỷ lệ bao phủ khoảng dự đoán (Prediction Interval Coverage Probability – PICP, mục tiêu tiệm cận sát 95%) và Độ rộng trung bình khoảng dự đoán (Mean Prediction Interval Width – MPIW, càng hẹp càng sắc nét khi vẫn bảo đảm PICP ≥ 95%):",
        bold_prefix="3. Thước đo khoảng dự đoán hồi quy (PICP và MPIW): ",
    )
    add_equation(
        doc,
        "PICP = (1/N) ∑_{i=1}^N 1[ y_i ∈ [L_i, U_i] ];     MPIW = (1/N) ∑_{i=1}^N (U_i − L_i)",
        "2.27",
    )
    add_bullet(
        doc,
        "Đặt bài toán phân loại nhị phân phân biệt mẫu ID (nhãn 0) với mẫu OOD (nhãn 1) dựa trên điểm số bất định u(x) (như Entropy dự đoán H[y|x,D] hoặc Epistemic BALD I[y,θ|x,D]), chất lượng phát hiện OOD được đo bất biến ngưỡng bằng diện tích dưới đường cong ROC (AUROC) và diện tích dưới đường cong Precision–Recall (AUPR). Cuối cùng, trong Dự đoán Chọn lọc (Selective Prediction), sắp xếp tập kiểm thử theo thứ tự tăng dần của độ bất định u(x) và giữ lại tỷ lệ bao phủ c ∈ (0, 1], ta vẽ đường cong Risk–Coverage đo rủi ro sai lỗi R(c) theo c và tổng hợp thành Diện tích dưới đường cong Rủi ro–Bao phủ (AURC = ∫ R(c) dc, giá trị càng nhỏ càng tốt).",
        bold_prefix="4. Phát hiện OOD (AUROC/AUPR) và Dự đoán Chọn lọc (Risk–Coverage / AURC): ",
    )

    add_epu_table(
        doc,
        "Bảng 2.2. Tổng hợp hệ thống thước đo định lượng được sử dụng trong toàn bộ quy trình thực nghiệm",
        ["Nhóm đánh giá", "Thước đo", "Hướng tối ưu", "Ý nghĩa đánh giá trong Học sâu Bayes"],
        [
            ["Hồi quy xác suất", "RMSE / MAE", "Càng nhỏ càng tốt (↓)", "Đánh giá độ chính xác của kỳ vọng dự đoán μ(x)."],
            ["Hồi quy xác suất", "Gaussian NLL", "Càng nhỏ càng tốt (↓)", "Đánh giá đồng thời sai số kỳ vọng và chất lượng phương sai dự đoán; phạt nặng quá tự tin."],
            ["Hồi quy xác suất", "PICP 95% & MPIW", "PICP ≈ 95%, MPIW ↓", "Kiểm chứng độ trung thực và độ sắc nét của khoảng tin cậy 95%."],
            ["Hồi quy xác suất", "Tỷ số σ_e (OOD/ID)", "Càng lớn càng tốt (↑)", "Đo mức độ khuếch đại bất định nhận thức khi chuyển từ vùng ID sang vùng Gap/OOD."],
            ["Phân loại & Hiệu chuẩn", "Accuracy / NLL / Brier", "Acc ↑, NLL ↓, Brier ↓", "Độ chính xác phân loại và điểm số xác suất chuẩn (Proper Scoring Rules)."],
            ["Phân loại & Hiệu chuẩn", "ECE / MCE", "Càng nhỏ càng tốt (↓)", "Đo sai lệch giữa độ tự tin dự đoán và độ chính xác thực nghiệm."],
            ["An toàn & Học chủ động", "OOD AUROC / AURC", "AUROC ↑, AURC ↓", "Khả năng tách biệt mẫu lạ OOD và giảm lỗi khi từ chối các mẫu bất định cao."],
        ],
        col_widths_cm=[3.2, 3.0, 2.8, 6.5],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_size=10.0,
    )
