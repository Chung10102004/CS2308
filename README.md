# BioRerank

Phân tích reranker y sinh MedCPT Cross-Encoder trên chín bộ dữ liệu: nó mạnh ở đâu, yếu ở đâu, và vì sao.
Đồ án môn CS2308 – Các chuyên đề nghiên cứu xử lý ngôn ngữ tự nhiên.

*An analysis of the MedCPT Cross-Encoder, a biomedical reranker, on six biomedical and three control datasets: where it is strong, where it is weak, and why.*

| | Tiếng Việt | English |
|---|---|---|
| Báo cáo / Paper | [report/paper/main.pdf](report/paper/main.pdf) | [report/paper/en/main.pdf](report/paper/en/main.pdf) |

- Dự đoán ghi trước khi có kết quả / predictions written before the results: [report/paper/predictions.md](report/paper/predictions.md)
- Danh sách xếp hạng của mọi hệ thống / ranked lists of every system: `results/runs/`
- Số liệu phân tích / analysis output: `results/paper/`
- Hướng dẫn cài đặt và chạy lại (tiếng Việt) / setup and reproduction guide: [HUONG_DAN.md](HUONG_DAN.md)

```bash
make setup
make paper   # phân tích → bảng → hình → PDF, từ run đã lưu; không cần GPU hay API, nhưng cần dữ liệu trong data/ (xem HUONG_DAN.md) và tectonic
make test
```
