# Dự đoán ghi trước khi có kết quả

Tệp này được commit trước khi ba job dưới đây trả kết quả. Mục đích: người đọc kiểm được điều gì được đoán trước và điều gì được viết sau.
Ghi lúc 28/12/2026, khoảng 10:10 (giờ Việt Nam). Lúc đó chưa có run nào của ba job trong kho.

Hai dự đoán cũ hơn (MedCPT-CE hơn BERT trên BioASQ, OHSUMED, TREC-CT; mức hơn lớn hơn trên OHSUMED và TREC-CT) và tiêu chí chính của
thí nghiệm dạy thêm cũng được đặt ra trước khi chạy, nhưng chỉ nằm trong ghi chú làm việc, không có dấu thời gian để kiểm.

## 1. `tune_msmarco`: lợi thế đến từ tiền huấn luyện hay từ dữ liệu xếp hạng (RQ2)

BERT và PubMedBERT cùng học MS MARCO bằng một công thức, 3 seed. Thước đo chính: nDCG@10 trung bình trên sáu bộ y sinh.

- Bước 1 = PubMedBERT + MS MARCO trừ BERT + MS MARCO: tác động của tiền huấn luyện y sinh.
- Bước 2 = MedCPT-CE trừ PubMedBERT + MS MARCO: tác động của toàn bộ cách dạy xếp hạng của MedCPT (nguồn, lượng, loại nhãn, bài sai).
- Cách đọc: bước nào có KTC 95% không chứa 0 thì được coi là có đóng góp. Nếu cả hai, nói cả hai và so độ lớn.
- Điều kiện để tin: hai mô hình học MS MARCO tốt ngang nhau (MRR@10 trên 500 truy vấn giữ lại), và BERT tự huấn luyện không kém xa checkpoint công khai.
- Chúng tôi đoán: bước 2 lớn hơn bước 1; bước 2 âm trên TREC-COVID, NQ và FiQA.

## 2. `tune_neg`: vì sao MedCPT-CE yếu ở đầu danh sách (RQ3)

Bài báo MedCPT cho biết reranker học với bài sai ở hạng 50–200 của bộ truy hồi, tức không được dạy phân biệt các bài đứng đầu.
Dạy thêm MedCPT-CE bằng cùng câu hỏi FiQA và cùng bài đúng, chỉ khác bài sai: hạng BM25 1–50 (gần) hoặc 51–100 (xa), 3 seed.

- Thước đo chính: TREC-COVID, nhánh gần trừ nhánh xa.
- Nếu nguyên nhân là thiếu bài sai gần: nhánh gần tăng nhiều hơn nhánh xa, và giảm số bài bão hòa nhiều hơn.
- Nếu nguyên nhân là loại dữ liệu (lượt bấm thay vì hỏi đáp): hai nhánh tăng như nhau.
- Chúng tôi đoán: nhánh gần tăng nhiều hơn.

## 3. `ce_clin`: vì sao MedCPT-CE thắng trên OHSUMED và TREC-CT

Rút gọn truy vấn bằng luật, giữ ứng viên và nhãn.

- OHSUMED, chỉ giữ nhu cầu thông tin (bỏ mô tả bệnh nhân): nếu mô hình tổng quát thua vì bị phần mô tả làm nhiễu, chúng phải tăng nhiều hơn MedCPT-CE và khoảng cách hẹp lại.
- TREC-CT, chỉ giữ câu đầu, hoặc chỉ giữ thuật ngữ MeSH: nếu MedCPT-CE thắng nhờ đọc được cả hồ sơ dài, khoảng cách phải hẹp lại khi hồ sơ bị rút ngắn; nếu nhờ hiểu thuật ngữ, khoảng cách phải còn khi chỉ có thuật ngữ.
- Chúng tôi đoán: khoảng cách còn khi chỉ có thuật ngữ.

Đã kiểm và **không** được ủng hộ trước khi ghi tệp này: trên TREC-CT, lợi thế của MedCPT-CE không lớn hơn ở những hồ sơ không nêu tên bệnh của thử nghiệm đúng.
