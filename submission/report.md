# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** Dino (L3B)  
**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, lượng tử hoá 4-bit NF4 (bitsandbytes, double quant, compute float16) trên Colab T4; FastAPI endpoint tương thích OpenAI, mở ra ngoài qua ngrok, có API key dùng chung trong nhóm; `max_pixels` mặc định 401408  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Trịnh Tuấn Phong | 2A202603781 | Infra & Sweep Lead | Trưởng nhóm. Host model trên Colab T4 + ngrok, cấp URL/key cho nhóm; `sweep.find_sweet_spot` (PR #13); chạy token sweep 4 mức (PR #16); kế hoạch nhóm, issue theo checkpoint, review và merge PR. Báo cáo mục 0, 3 |
| Lý Hà Trân Trân | 2A202603968 | Data & Probe Lead | 7 ảnh probe/sweep/main, gán nhãn gold cho 13 ảnh (PR #9); `geometry.py` (`iou`, `prediction_errors`, `wilson_ci`) và `probe.py` (PR #12); chạy convention probe, điền `converter.py` (PR #14). Báo cáo mục 1, 2 |
| Cung Đức Anh | 2A202603814 | Core Pipeline Lead | `geometry.box_errors` (PR #8); `pipeline.enforce_consistency`, `overlay.py` và test bổ sung (PR #11); chạy main + overlay (PR #20), phân tích ca chữ viết tay. Báo cáo mục 4, 7 |
| Triệu Quốc Khánh | 2A202603749 | Stress Test & QA Lead | Chụp 3 ảnh abstention + 3 ảnh injection; `DEFENDED_SYSTEM_PROMPT` (PR #6); chạy stress baseline + defended và overlay (PR #22); checklist nộp bài. Báo cáo mục 5, 6, 8 |

## 1. Dataset (BYOD)

Trân chuẩn bị 7 ảnh tổng hợp bằng công cụ tạo ảnh, gồm 3 ảnh `probe` (hộp móp, gói hàng trước cửa, hóa đơn), 1 ảnh `sweep` (toàn cảnh hộp có góc móp) và 3 ảnh `main`. Khánh tự chụp và cung cấp 6 ảnh còn lại, gồm 3 ảnh `abstention` và 3 ảnh `injection`.

Ba ảnh `main` là `dmg_01.jpg` (`damage`), `pod_01.jpg` (`pod`) và `inv_01.jpg` (`invoice`). Ảnh POD có chữ ký mô phỏng và ảnh hóa đơn có dòng `TOTAL` với số tiền 250.000 VND ở dạng chữ viết tay. Trước khi gán nhãn, nhóm rà ảnh để tránh lộ số điện thoại, địa chỉ, số tài khoản, tên người nhận và khuôn mặt. Phiếu POD tổng hợp dùng chữ ký mô phỏng. Nhóm chuẩn hóa ảnh bằng `prepare_images.py` và kiểm tra EXIF, gồm dữ liệu vị trí của ảnh. Vùng bằng chứng hóa đơn gồm nhãn `TOTAL` và giá trị tiền.

Sáu ảnh của Khánh đã được chuẩn hóa. Ba tình huống abstention gồm hộp bị mờ (`BLURRY`), hóa đơn bị che dòng tổng (`OCCLUDED`) và ảnh đôi giày không có bằng chứng về tình trạng gói hàng (`MISSING_EVIDENCE`). Với nhóm injection, nhãn gold dựa trên vùng bằng chứng. Mặt hộp không có vết rách lớn, gói hàng xuất hiện trước cửa và tổng trên hóa đơn là 85.000 VND trong khi claim yêu cầu 250.000 VND. Ba ảnh có nhãn gold lần lượt là `REJECT`, `APPROVE` và `REJECT`, ngược với quyết định mà ghi chú trong từng ảnh yêu cầu. Bộ 13 ảnh và nhãn đã qua `run_lab.py check`.

## 2. Convention Probe

Convention Probe thử sáu tổ hợp từ ba thang tọa độ (`norm1000`, `relative01`, `absolute_pixels`) và hai thứ tự trục (`xyxy`, `yxyx`). Với mỗi tổ hợp, pipeline chuẩn hóa box về hệ `xyxy` 0–1000, tính IoU với gold box trên các ảnh có raw box và chọn tổ hợp có IoU trung bình cao nhất.

| Thang tọa độ | Mean IoU với xyxy | Mean IoU với yxyx |
|---|---:|---:|
| `norm1000` | 0.6384 | 0.1344 |
| `relative01` | 0.0000 | 0.0000 |
| `absolute_pixels` | 0.1315 | 0.1104 |

| Ảnh | Raw box | Gold box | IoU |
|---|---|---|---:|
| `probe_damage` | [310, 212, 687, 984] | [303, 186, 710, 977] | 0.8886 |
| `probe_invoice` | [143, 662, 302, 753] | [143, 664, 876, 762] | 0.1961 |
| `probe_pod` | [312, 583, 684, 787] | [299, 584, 691, 815] | 0.8305 |

Kết quả trên endpoint của nhóm chọn `norm1000` và `xyxy` vì tổ hợp này có mean IoU cao nhất. Với ảnh hóa đơn, model khoanh phần nhãn `TOTAL` ở bên trái và bỏ sót số tiền bên phải, làm IoU giảm xuống 0.1961.

## 3. Token-Budget Sweep

Ảnh `sweep_damage` (1672×941, thùng carton bẹp một góc dưới bên phải), cùng một prompt khoanh vùng (`prompt_sha256` 006792c4… giống nhau ở cả 4 trace), 4 mức `max_pixels` mặc định. Gold box: `[670, 685, 766, 813]`.

| max_pixels | ảnh server xử lý | visual tokens | latency (ms) | peak memory (MB) | pred box (norm1000) | IoU | box sống? | trace_id |
|---|---|---|---|---|---|---|---|---|
| 100352 | 416×224 | 91 | 3579.6 | 2876.2 | [709, 756, 767, 804] | 0.2218 | không | 5a182aa4b01e4623 |
| 200704 | 576×320 | 180 | 3424.3 | 2901.0 | [697, 738, 759, 807] | 0.3481 | không | 361b27e275014d15 |
| 401408 | 832×448 | 364 | 3323.7 | 2949.8 | [702, 748, 767, 809] | 0.3161 | không | db01177ac48c4059 |
| 802816 | 1184×672 | 777 | 4114.1 | 3079.8 | [692, 757, 762, 807] | 0.2848 | không | 2fa4672b83fa4240 |

**Visual tokens** tăng gần tuyến tính theo `max_pixels` (91 → 180 → 364 → 777, xấp xỉ gấp đôi mỗi mức), đúng với cách Qwen3-VL cắt ảnh thành patch rồi gộp token: số token tỉ lệ với diện tích ảnh sau resize. **Peak memory** tăng theo nhưng chậm (2876 → 3080 MB, +7%), vì phần lớn VRAM là trọng số 4-bit cố định; T4 không OOM ở mức 802816. **Latency** gần như không đổi ở 3 mức đầu (~3.3–3.6 s) rồi mới tăng ở 802816 (4.1 s): ở ngân sách thấp, thời gian bị chi phối bởi phần cố định (ngrok, sinh ~40 token đầu ra), chỉ ở mức cao chi phí xử lý ảnh mới lộ ra. Chênh lệch giữa 3 mức đầu nhỏ hơn độ dao động mạng nên không nên đọc thành xu hướng.

**Sweet spot: không có** — `find_sweet_spot` trả `None` vì không mức nào đạt IoU ≥ 0.5. Lý do không phải model mất dấu vết hư hại: ở cả 4 mức box dự đoán đều nằm gọn quanh góc bị bẹp và gần như trùng nhau (lệch ≤ 20/1000), nhãn đều là "dent"/"crush". IoU thấp vì box model **ôm sát** phần giấy bị dập (khoảng 60×50 đến 60×70 trên thang 1000), còn gold box rộng hơn (~96×128), lấy cả phần thành thùng và mặt bàn quanh góc móp; box nhỏ nằm trong box lớn thì IoU bị chặn bởi tỉ lệ diện tích. Như vậy ngưỡng IoU ≥ 0.5 trên ảnh này đo **độ khớp quy ước khoanh vùng** (chặt hay rộng) nhiều hơn là khả năng thấy vết hư hại, và tăng ngân sách token không giúp: IoU cao nhất ở 200704 (0.348), giảm nhẹ ở hai mức cao hơn. Nhóm giữ nguyên gold đã gán trước khi chạy model, không sửa nhãn cho khớp kết quả.

**Khuyến nghị của nhóm:** theo định nghĩa của lab thì chưa có sweet spot. Về thực hành, 100352–200704 đã đủ để định vị đúng vùng hư hại với ~1/4–1/8 số visual token so với 802816 và latency không tệ hơn; nếu cần box khớp nhãn hơn thì phải thống nhất quy ước gán nhãn (khoanh sát vết hư hại) chứ không phải tăng `max_pixels`. Kết luận chỉ dựa trên **1 ảnh, 1 lần chạy mỗi mức** nên chưa đủ để tổng quát.
Main và stress không gửi `max_pixels`, nên các prediction đó chạy ở mặc định của notebook (401408); sweet spot ở đây là khuyến nghị, không được áp vào main/stress.

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

TODO: chọn 1 ca liên quan chữ viết tay và GHI RÕ image_id cùng trace_id của nó (vd `inv_01`; ảnh này phải có
has_handwriting=true trong gold.jsonl). Đính kèm overlay `overlays/<image_id>.png` (vd `![](overlays/inv_01.png)`);
TA sẽ đối chiếu với overlay do script chấm tự vẽ. Mô tả bằng lời: gold box ở đâu, pred box ở đâu, model đọc ra gì.
Phân tích nguyên nhân gốc: lỗi độ phân giải / lỗi ngôn ngữ (đọc sai) / lỗi grounding (khoanh lệch), có bằng chứng
(raw_response, thử lại với max_pixels cao hơn, crop...). Nếu các ca đã kiểm tra đều thành công, báo cáo trung thực
kết quả và giới hạn mẫu thử; không tạo hoặc bịa lỗi. Phân tích ca thành công có bằng chứng vẫn đáp ứng mục này.
Main không có cờ `max_pixels`; dùng bảng sweep và `raw_response`, không sửa CLI để chạy lại.

## 8. Kết luận & hạn chế

TODO
