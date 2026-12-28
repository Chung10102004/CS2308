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

---

# Bổ sung lúc 14:55 ngày 28/12/2026, trước khi chạy lại thí nghiệm 1

**Kết quả của thí nghiệm 2** (đã có): dự đoán không được xác nhận. Nhánh gần tăng 9,3 điểm trên TREC-COVID, nhánh xa tăng 7,8; hiệu 1,5 [−0,8; 3,7].

**Kết quả của thí nghiệm 3** (đã có): dự đoán "khoảng cách còn khi chỉ có thuật ngữ" sai trên TREC-CT với hai mô hình bge.

**Thí nghiệm 1, lần chạy đầu: không dùng được.** Ba trong sáu mô hình chạy xong (BERT seed 1; PubMedBERT seed 0 và 2), ba mô hình hết bộ nhớ GPU.
Điều kiện tin cậy ghi ở trên không đạt: BERT tự huấn luyện chỉ được 22,2 trên sáu bộ y sinh, checkpoint công khai được 56,2; PubMedBERT được 37,1 và 41,2. Cả ba thua BM25.
Nguyên nhân tìm được: công thức lấy bài sai từ 50 bài đứng đầu BM25. Trong dữ liệu đó, bài đúng trùng từ với truy vấn ít hơn bài sai (0,62 so với 0,65),
nên mô hình học cách hạ điểm bài trùng từ.

**Lần chạy thứ hai** đổi đúng một điều về dữ liệu: dùng bộ ba chính thức của MS MARCO (`triples.train.small`, bài sai lấy từ BM25 top-1000; bài đúng trùng từ 0,67, bài sai 0,47),
tức một bài sai cho mỗi bài đúng. 256.000 cặp, 64 cặp mỗi bước; số đoạn văn mỗi bước (128), tốc độ học, số seed và thước đo giữ nguyên.
Tôi chọn công thức này vì nó là công thức chuẩn, không thử nhiều công thức rồi chọn. Tôi đã thấy điểm test của lần đầu khi quyết định đổi.

- Cách đọc, điều kiện tin cậy và dự đoán của thí nghiệm 1 giữ nguyên như đã ghi.
- Nếu lần này BERT tự huấn luyện vẫn kém xa checkpoint công khai, báo cáo sẽ nói rằng RQ2 không trả lời được bằng cách này.
- Kết quả lần đầu được giữ (`msmarco_top50_*`) và được báo cáo trong phụ lục.

---

# Bổ sung lúc 17:48 ngày 28/12/2026, trước khi chạy `tune_label`

**Chạy lại bản "chỉ thuật ngữ" của thí nghiệm 3** với bộ khớp MeSH đầy đủ (bộ đầu bỏ sót các từ như "cancer"): kết luận không đổi, khoảng cách lệch tối đa 1,4 điểm.

**Thí nghiệm 4, `tune_label`: điều gì làm cả năm nhánh tinh chỉnh tăng trên TREC-COVID.** Năm nhánh đó đều học nhãn hỏi–đáp trên ứng viên BM25, nên hai yếu tố chưa tách được.
Hai nhánh mới, mỗi nhánh bỏ một yếu tố; cùng số nhóm (5.000), siêu tham số và 3 seed như các nhánh cũ:

- `nfcite`: NFCorpus train, nhãn là liên kết trích dẫn (không phải câu trả lời), bài sai rút từ BM25 top-100. So với `finq`. Không chấm trên test của NFCorpus.
- `finrand`: FiQA, đúng các câu hỏi và bài đúng của `finnear` và `finfar`, bài sai rút ngẫu nhiên ngoài BM25 top-100.

Thước đo chính: thay đổi nDCG@10 trên TREC-COVID so với bản gốc, từng nhánh (Holm trên hai phép thử). Thước đo phụ: `nfcite` trừ `finq`, `finrand` trừ `finfar`.

- Chỉ `finrand` tăng: nhãn hỏi–đáp là yếu tố cần, ứng viên BM25 thì không.
- Chỉ `nfcite` tăng: ngược lại.
- Cả hai tăng: không yếu tố nào là cần; điều chung còn lại là được học lại từ nhãn liên quan do người tạo, thay cho lượt bấm.
- Không nhánh nào tăng: cần cả hai.
- Chúng tôi đoán: `finrand` tăng gần bằng `finfar`; `nfcite` tăng ít hơn `finq`.

Giới hạn biết trước: `nfcite` khác `finq` cả về lĩnh vực và dạng truy vấn (tiêu đề bài viết). Hai nhánh BioASQ cũ cho thấy hai điều đó không ngăn được mức tăng, nhưng phép so này không sạch bằng `finrand` với `finfar`.
Lúc ghi, chúng tôi đã biết thành phần top-10 trên TREC-COVID: phần lớn chỗ mà MedCPT-CE mất so với bge-reranker-v2-m3 thuộc về bài không trả lời hoặc chưa chấm, không phải bài trả lời một phần.

---

# Kết quả thí nghiệm 4, ghi lúc 20:55 ngày 28/12/2026

| Nhánh | Thay đổi trên TREC-COVID | Từng seed | p (Holm, hai phép thử) |
|---|---|---|---|
| `nfcite` | +5,8 [2,1; 9,5] | 76,9; 74,9; 73,9 (bản gốc 69,4) | 0,007 |
| `finrand` | −5,2 [−27,3; 16,9] | 74,2; 53,9; 64,6 | 0,48 |

- Theo cách đọc ghi trước ("chỉ `nfcite` tăng"): nhãn hỏi–đáp không phải yếu tố cần. Phần còn lại, rằng ứng viên BM25 là yếu tố cần, chưa kết luận được: `finrand` dao động quá lớn giữa các seed, và `finfar` trừ `finrand` là 13,0 [−9,4; 35,5].
- Dự đoán "`finrand` tăng gần bằng `finfar`": không được xác nhận.
- Dự đoán "`nfcite` tăng ít hơn `finq`": đúng hướng, chưa có ý nghĩa (−3,2 [−7,2; 0,8]).
- Quan sát thêm, không ghi trước: hàm mất mát 25 bước đầu của `finrand` là 0,02–0,03, so với 0,9–4,5 ở sáu nhánh kia; bài sai ngẫu nhiên quá dễ nên gần như không còn gì để học.

---

# Kết quả thí nghiệm 1 (lần chạy thứ hai), ghi khoảng 21:25 ngày 28/12/2026

Năm trong sáu mô hình chạy xong. BERT seed 0 học xong nhưng hỏng ở bước đo mốc tham chiếu, do lỗi mã, trước khi chấm. Vì vậy BERT có hai seed (1, 2), PubMedBERT có ba.

- Điều kiện tin cậy đạt: BERT tự huấn luyện được 56,3 trên sáu bộ y sinh, checkpoint công khai 56,2; MRR@10 trên tập giữ lại là 0,31 cho cả hai loại mô hình.
- Bước 1 (tiền huấn luyện): +3,2 [1,9; 4,5]. Bước 2 (cách huấn luyện xếp hạng của MedCPT): +0,6 [−0,7; 1,9].
- Dự đoán "bước 2 lớn hơn bước 1": **sai**. Dự đoán "bước 2 âm trên TREC-COVID, NQ và FiQA": đúng, cả ba có ý nghĩa sau hiệu chỉnh.
- Quan sát thêm, không ghi trước: bỏ TREC-COVID, mỗi bước thêm 2,6 điểm.

# Bổ sung khoảng 21:25 ngày 28/12/2026, khi `tune_msfull` đã gửi lên Kaggle nhưng còn chờ GPU

Một người phản biện phát hiện bộ từ vựng của MedCPT-CE trùng khít bản PubMedBERT học cả toàn văn (`abstract-fulltext`), trong khi hai mốc ở thí nghiệm 1 dùng bản chỉ học tóm tắt (`abstract`).
`tune_msfull` lặp lại bước 1 với đúng bản đó, cùng quy trình, một seed (0) vì quota GPU trong tuần sắp hết. Đây là phép kiểm độ vững, không thay kết quả chính.

- Cách đọc: so nDCG@10 của mô hình này với ba seed của PubMedBERT (bản tóm tắt) và với MedCPT-CE. Kết luận về bước 2 đứng vững nếu, so với mô hình này, MedCPT-CE vẫn kém trên TREC-COVID, NQ và FiQA, vẫn hơn trên SciFact, và chênh lệch trung bình trên sáu bộ y sinh vẫn dưới 2 điểm.
- Chúng tôi đoán: kết luận đứng vững; hai bản PubMedBERT lệch nhau dưới 1,5 điểm trên trung bình y sinh.

---

# Kết quả phép kiểm điểm khởi đầu (`tune_msfull`), ghi lúc 00:16 ngày 29/12/2026

Chạy xong một seed, chấm được tám trong chín bộ; SciDocs và hai bản truy vấn khác của TREC-COVID bị bỏ vì hết giờ GPU.

| So với PubMedBERT toàn văn | TREC-COVID | NQ | FiQA | SciFact | TB sáu bộ y sinh |
|---|---|---|---|---|---|
| MedCPT-CE hơn (kém) | −9,6 | −12,2 | −6,7 | +6,4 | −0,1 [−1,4; 1,3] |

- Cả năm điều kiện ghi trước đều đạt, nên kết luận về bước 2 đứng vững.
- Dự đoán "hai bản PubMedBERT lệch nhau dưới 1,5 điểm trên trung bình y sinh": đúng (0,7 [−0,3; 1,7]).
- Quan sát thêm, không ghi trước: trên TREC-CT, bước 2 chỉ còn +2,1 thay vì +7,4. Vì vậy bài không còn quy lợi thế trên bộ này cho cách huấn luyện xếp hạng của MedCPT.
- Bỏ TREC-COVID, hai bước thêm 3,3 và 1,8 điểm, thay cho 2,6 và 2,6; ở cả hai mốc, cả hai bước đều có khoảng tin cậy không chứa 0.
- Đọc lại theo quy tắc đã ghi ở mục 1 ("bước nào có KTC 95% không chứa 0 thì được coi là có đóng góp"): trên cả sáu bộ, chỉ bước 1 đạt. Bản thảo trước viết "cả hai khâu đều góp phần", trái với quy tắc này; đã sửa.
- Vì chỉ có một seed, mọi khoảng tin cậy ở mục này cộng thêm dao động giữa ba seed của bản học tóm tắt (sửa lúc 00:26, theo góp ý phản biện; trước đó các khoảng hẹp hơn vì bỏ qua dao động này). Kết luận không đổi.

---

# Phép kiểm cách nhập văn bản (`ce_abs`), ghi lúc 00:27 ngày 29/12/2026, trước khi chạy

Trên TREC-COVID, bge-reranker-v2-m3 giảm từ 78,6 xuống 74,3 khi chỉ nhập abstract, bỏ tiêu đề. MedCPT-CE chưa được thử với cách nhập này, nên chưa biết khoảng cách 9,2 điểm phụ thuộc bao nhiêu vào cách nhập.
Chạy MedCPT-CE chỉ với abstract trên TREC-COVID, SciFact và NFCorpus (CPU, độ chính xác 32 bit), rồi so với năm reranker đã có số ở đúng cách nhập này.

- Cách đọc: nếu khoảng cách với bge-reranker-v2-m3 và mxbai trên TREC-COVID vẫn âm và mxbai vẫn hơn có ý nghĩa, điểm yếu không phải do cách nhập. Nếu khoảng cách với bge-reranker-v2-m3 còn dưới một nửa (dưới 4,6 điểm), bài phải nói rằng cách nhập góp phần lớn vào khoảng cách đó.
- Chúng tôi đoán: MedCPT-CE cũng giảm, khoảng 2 đến 4 điểm; khoảng cách hẹp lại một chút nhưng vẫn trên 4,6.

## Kết quả trên TREC-COVID, ghi lúc 01:17 ngày 29/12/2026

- MedCPT-CE giảm từ 69,4 xuống 67,3 (−2,1): đúng dự đoán (2 đến 4 điểm).
- Kém bge-reranker-v2-m3 6,9 [0,9; 13,0] thay vì 9,2; kém mxbai 14,6 [8,6; 20,6], có ý nghĩa. Theo cách đọc đã ghi, điểm yếu không phải do cách nhập.
- SciFact và NFCorpus còn đang chạy trên CPU lúc ghi.

## Kết quả trên SciFact và NFCorpus, ghi ngày 29/12/2026 sau khi hai phép chạy xong (05:06)

- SciFact: MedCPT-CE giảm từ 79,6 xuống 78,6; vẫn hơn cả năm mô hình có ý nghĩa (5,7 đến 11,2 điểm).
- NFCorpus: giảm từ 34,7 xuống 34,6; khoảng cách với năm mô hình đổi nhiều nhất 1,2 điểm.
- Không khoảng cách nào đổi dấu trên cả ba bộ. Lúc lập kế hoạch, chúng tôi không ghi dự đoán riêng cho hai bộ này.
