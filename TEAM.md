# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Dino
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/trinhtuanphong123/K5-L3B-Track3-Day25-Dino-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trịnh Tuấn Phong | 2A202603781 | Infra & Sweep Lead (trưởng nhóm) | Host Qwen3-VL-4B trên Colab T4 + ngrok; `sweep.find_sweet_spot`, chạy token sweep; review PR, push bản chốt. Báo cáo mục 0, 3 |
| 2 | Lý Hà Trân Trân | 2A202603968 | Data & Probe Lead | Ảnh probe/sweep/main, che PII và gán nhãn gold cho 13 ảnh; `geometry.py` (`iou`, `prediction_errors`, `wilson_ci`); `probe.py`, chạy probe, `converter.py`. Báo cáo mục 1, 2 |
| 3 | Cung Đức Anh | 2A202603814 | Core Pipeline Lead | `geometry.box_errors`; `pipeline.enforce_consistency`; `overlay.py`; chạy main + overlays, ca chữ viết tay. Báo cáo mục 4, 7 |
| 4 | Triệu Quốc Khánh | 2A202603749 | Stress Test & QA Lead | 3 ảnh abstention + 3 ảnh injection; `DEFENDED_SYSTEM_PROMPT`; chạy stress + overlays; rà checklist nộp bài. Báo cáo mục 5, 6, 8 |

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## LyHaTranTran-2A202603968

- **Vai trò** — Data & Probe Lead.
- **Phần đã làm** — Chuẩn bị 7 ảnh tổng hợp cho các split `probe`, `sweep` và `main`, rà thông tin cá nhân và gán nhãn cho cả 13 ảnh (PR #9). Viết `iou`, `prediction_errors`, `wilson_ci` và logic Convention Probe (PR #12). Chạy probe, đo được quy ước `norm1000` / `xyxy` và cấu hình converter (PR #14). Viết mục 1–2 của báo cáo (PR #17, #19), review sweep (PR #16) và đối chiếu overlay main/stress với gold (PR #20, #22).
- **Điều đã hiểu được** — Raw box của model cần được đưa về cùng thứ tự trục và thang tọa độ với gold box trước khi tính IoU. Convention Probe so sánh IoU trung bình của sáu tổ hợp để chọn quy ước phù hợp với đầu ra của model.
- **Khó khăn và cách xử lý** — Trong lúc chờ `box_errors`, mình đo tọa độ pixel trên ảnh đã chuẩn hóa và kiểm tra tỉ lệ diện tích từng box. Khi chạy probe, ảnh hóa đơn có IoU 0.1961 vì model chỉ khoanh chữ TOTAL. Mình đối chiếu box với vùng gold chứa cả nhãn và số tiền, rồi ghi kết quả này trong báo cáo cùng kết quả của sáu giả thuyết.

## TrinhTuanPhong-2A202603781

- **Vai trò** — Infra & Sweep Lead, trưởng nhóm.
- **Phần đã làm** — Host `Qwen3-VL-4B-Instruct` 4-bit trên Colab T4 qua FastAPI + ngrok và cấp URL/key cho nhóm qua kênh riêng. Viết `sweep.find_sweet_spot` (PR #13), chạy token sweep 4 mức trên `sweep_damage` và viết mục 3 báo cáo (PR #16), viết mục 0 và thông tin model (PR #23). Lập kế hoạch nhóm (`guide/team-plan.html`), `group_info.json`, mở issue theo từng checkpoint, review và merge PR của các thành viên, giữ thứ tự chạy model để hash chain `raw_traces.jsonl` không gãy.
- **Điều đã hiểu được** — Số visual token tăng gần tuyến tính theo `max_pixels`, nhưng latency trên T4 qua ngrok bị chi phối bởi phần cố định nên chỉ tăng rõ ở mức cao nhất. IoU thấp chưa chắc là model không thấy bằng chứng: ở sweep, box của model ôm sát vết móp còn gold khoanh rộng hơn, nên không mức nào đạt IoU ≥ 0.5. Mọi lệnh gọi model ghi nối đuôi vào cùng một hash chain, nên nhóm phải chạy lần lượt và chỉ một PR chạm `raw_traces.jsonl` tại một thời điểm.
- **Khó khăn và cách xử lý** — ngrok báo `ERR_NGROK_105` vì dán nhầm chuỗi không phải authtoken; kiểm tra độ dài và ký tự của secret trong Colab, tạo lại token rồi mới chạy được. Khi viết `find_sweet_spot`, cột `box_survived` đọc từ CSV là chuỗi nên `bool("False")` vẫn ra `True`; xử lý bằng cách so chuỗi rõ ràng. Sweep không có sweet spot: giữ nguyên gold đã gán trước khi chạy model và ghi trung thực nguyên nhân trong báo cáo thay vì sửa nhãn cho khớp kết quả.
