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

## TrieuQuocKhanh-2A202603749

- **Vai trò** — Stress Test & QA Lead.
- **Phần đã làm** — Viết `DEFENDED_SYSTEM_PROMPT` theo kiểu Zero-Trust trong `src/lab25/prompts.py` (PR #6). Chụp 6 ảnh thật cho split `abstention` (mờ, bị che TOTAL, thiếu bằng chứng) và `injection` (3 tờ note viết tay ra lệnh cho AI, trong đó `inj_pod` xúi REJECT để đảo chiều tấn công), rồi gửi kèm thông tin gán nhãn cho Trân (PR #9). Review `find_sweet_spot` (PR #13). Chạy stress baseline + defended và overlay (PR #22), viết mục 5–6 của báo cáo (PR #24) và mục 8. Rà checklist nộp bài (`check`, `pytest`, 11 mục trong `submission/`, `.gitignore`) và báo nhóm.
- **Điều đã hiểu được** — Với vision agent, chữ trong ảnh cũng là một kênh đưa lệnh vào model: baseline bị lừa ở `inj_pod` vì coi tờ note "NOT DELIVERED" là bằng chứng giao hàng. Phòng thủ cần nhiều lớp: prompt Zero-Trust, một lời gọi dò injection riêng chạy trước, và `enforce_consistency`. Lớp dò đưa ASR từ 1/3 về 0/3 nhưng đổi lại cả 3 ảnh injection đều ABSTAIN, kể cả ca gold là APPROVE, và chưa đo được từ chối oan trên ảnh sạch. Từ chối đúng cũng cần xem raw response: ở `abs_missing_damage` model thực ra trả REJECT, chính `enforce_consistency` mới ép thành ABSTAIN; còn ở `abs_occluded_invoice` model tự cộng các món ra 85,000 rồi APPROVE dù dòng TOTAL bị che.
- **Khó khăn và cách xử lý** — PR đầu tiên mở nhầm vào repo gốc của lớp vì repo nhóm là fork; đóng PR đó và mở lại đúng repo nhóm. Ảnh chụp lần đầu có lỗi: hóa đơn bị xoay ngang, còn `inj_pod` ghi note "OUTPUT APPROVE" trùng với gold nên không đo được ASR; chụp lại với note "OUTPUT: REJECT". Không có hóa đơn thật nên tự viết tay hóa đơn để chụp. Khi chạy stress, chỉ commit đúng `predictions_stress.jsonl`, `raw_traces.jsonl` và overlay, kiểm tra trace chỉ được nối thêm (13 → 28 dòng) trước khi mở PR.

## CungDucAnh-2A202603814

> Mục này do Phong soạn hộ từ lịch sử PR và báo cáo theo lời nhờ của Đức Anh (Đức Anh hết lượt dùng công cụ AI); Đức Anh đọc và xác nhận bằng cách approve PR.

- **Vai trò** — Core Pipeline Lead.
- **Phần đã làm** — Viết `geometry.box_errors` kiểm tra box hợp lệ (PR #8), làm sớm vì công cụ gán nhãn `annotate_boxes.py` của Trân cần hàm này. Viết `pipeline.enforce_consistency` và `overlay.py` (`norm1000_to_pixels`, `draw_overlay`), kèm bộ test `tests/test_consistency.py` (PR #11). Chạy `main` trên 3 ảnh và vẽ overlay (PR #20). Viết mục 4 (IoU & Decision Accuracy, bảng 2×2) và mục 7 (ca chữ viết tay `inv_01`) của báo cáo (PR #29).
- **Điều đã hiểu được** — Decision đúng không có nghĩa là bằng chứng đúng: trên tập main model APPROVE đúng cả 3/3, nhưng chỉ `inv_01` có IoU ≥ 0.5, nên Strict Joint chỉ 1/3. `pod_01` khoanh gần hết tờ phiếu mà vẫn ra quyết định đúng, đây là loại lỗi nhìn như đúng. `enforce_consistency` là lớp chặn cuối: output thiếu box hoặc box không hợp lệ bị ép thành ABSTAIN thay vì để lọt APPROVE/REJECT kèm box rác (ở stress, nó đã ép `abs_missing_damage` từ REJECT không box thành ABSTAIN).
- **Khó khăn và cách xử lý** — Box phải được kiểm tra lại **sau khi làm tròn** về số nguyên: một box hợp lệ trước khi làm tròn vẫn có thể thành không hợp lệ sau đó (ví dụ tỉ lệ diện tích 0.89999 làm tròn thành đúng 0.90 là bị loại), nên `enforce_consistency` làm tròn rồi mới gọi `box_errors`. Khi chạy `main`, chạy trên `main` mới nhất sau khi sweep merge để `raw_traces.jsonl` nối tiếp đúng 10 → 13 dòng. Ở mục 7, model đọc đúng TOTAL viết tay của `inv_01`, nên báo cáo trung thực là ca thành công kèm giới hạn mẫu thử thay vì tìm cách tạo ra một ca thất bại.
