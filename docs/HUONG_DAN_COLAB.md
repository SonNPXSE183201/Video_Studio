# Hướng dẫn chạy AI Video Studio trên Google Colab Pro

> Dành cho gói **Colab Pro (200 Compute Units/tháng, không có Background Execution)** — chạy cùng mã nguồn và cấu hình với RunPod, dùng trực tiếp **Google Drive mount** (không cần `rclone.conf`) và tự động lưu **checkpoint** chống mất dữ liệu khi ngắt phiên.

---

## 1. Chọn GPU nào trên Colab Pro & Chi phí Compute Units (CU) / chương

Sau khi áp dụng bộ tối ưu tốc độ (Wan 2.2 14B 4 bước LightX2V + SageAttention2 & `--fast fp8_matrix_mult`, keyframe `1344×768`, `qa.characters_only: true`, `max_rounds: 1`, gộp shot dẫn truyện ngắn `< 2.5s`, Ken Burns cho cảnh thiết lập không nhân vật `still_establishing: true`):

| GPU trên Colab | Khuyến nghị | VRAM / RAM | Tốc độ ~1 chương 8 phút (sau tối ưu) | Tiêu thụ CU / giờ* | Ước tính CU / chương | Số chương với **200 CU/tháng** |
|---|---|---:|---:|---:|---:|---:|
| **G4 (RTX PRO 6000 Blackwell)** | 🌟 **Ưu tiên số 1** | 96 GB / 96–176 GB | **~30–40 phút** | ~6.4–10.0 CU/h | **~3.5–6.5 CU** | **~30–55 chương** |
| **A100 80GB** | ✅ Tốt (khi G4 hết slot) | 80 GB / 167 GB | ~55–70 phút *(không có NVENC → render CPU)* | ~6.7–12.0 CU/h | ~6.5–13 CU | ~15–30 chương |
| **H100 80GB** | ⚠️ Nhanh nhưng tốn CU | 80 GB / 167 GB | ~35–45 phút *(render CPU)* | ~12–20 CU/h | ~8–15 CU | ~13–25 chương |
| **L4** | ⚠️ Dự phòng (chậm, 480p) | 22.5 GB / 53 GB | ~110–140 phút *(tự tắt S2V do < 24 GB)* | ~1.8–2.5 CU/h | ~3.5–5.5 CU | ~35–55 chương |
| **T4** | ❌ **Không dùng** | 15–16 GB | Không đủ VRAM/FP8 | — | — | — |

*\*Mức trừ CU/giờ của Google Colab thay đổi động theo tải hệ thống; kiểm tra trực tiếp trong **Resources → View resources** khi mở máy.*

**Mẹo tiết kiệm CU:**
- Chạy **nhiều chương trong cùng 1 phiên** (vd `--chapters 1-3` thay vì mở máy mới cho từng chương) để chỉ mất **1 lần setup (~8–12 phút ≈ 1–1.5 CU)** cho nhiều chương.
- Bật **High-RAM** trong *Runtime → Change runtime type*.
- Sau khi chạy xong, bật `AUTO_UNASSIGN = True` ở Bước 7 (hoặc vào *Runtime → Disconnect and delete runtime*) để dừng trừ CU ngay lập tức.

---

## 2. Lưu ý quan trọng: Giữ tab trình duyệt luôn mở

Gói **Colab Pro (200 CU)** **KHÔNG có Background Execution** (chỉ Colab Pro+ mới cho đóng tab chạy nền):
- **Luôn giữ tab notebook mở** trong suốt quá trình Bước 4 → Bước 6.
- Không để máy tính vào chế độ **Sleep / Hibernate** (tắt tạm sleep màn hình/máy trong Power Settings khi đang render).
- Bước 6 của notebook in log liên tục theo thời gian thực để trình duyệt giữ kết nối WebSocket ổn định.
- **Không** mở tunnel công khai (`ngrok`, `cloudflared`, WebUI ComfyUI ra ngoài) — `pod/start_services.sh` tự đặt `COMFY_LISTEN=127.0.0.1` trên Colab để tuân thủ ToS.

---

## 3. Cấu trúc thư mục trên Google Drive

Không cần tạo `rclone.conf` trên Colab. Khi mount Drive, `DriveSync` ở chế độ `upload.backend: auto` tự phát hiện thư mục mount mặc định:

```
/content/drive/MyDrive/Dự án truyện/AI_Video_Studio/
└── <Tên truyện>/
    ├── input/                     ← Đặt các file chương đầu vào (*.txt) tại đây
    ├── chapters/                  ← Video từng chương (Chuong_0001.mp4, Chuong_0001_pilot.mp4)
    ├── review/                    ← Storyboard & báo cáo lỗi QA từng chương
    ├── _state/                    ← Trạng thái bền vững (Story Bible, refs/, series.yaml, .done)
    ├── _checkpoint/               ← Checkpoint tạm (ch0001/images, motion, audio, state.json)
    │                                tự xóa ngay khi chương hoàn tất!
    └── <du_an>_Tap001_....mp4     ← Video tập (khi ghép đủ tập hoặc dùng --finish)
```

> Bạn có thể đổi đường dẫn gốc Drive trong ô `DRIVE_MOUNT` ở Bước 2 (biến môi trường `AI_STUDIO_DRIVE_MOUNT`).

---

## 4. Cách chạy từng bước với Notebook

1. Mở file [`colab/AI_Video_Studio_Colab.ipynb`](../colab/AI_Video_Studio_Colab.ipynb) trên Google Colab (tải lên Colab hoặc mở trực tiếp từ GitHub).
2. Chọn **Runtime → Change runtime type → Hardware accelerator: G4 (hoặc A100/L4), bật High-RAM**.
3. Đặt sẵn file `Chuong_0001.txt`, `Chuong_0002.txt`... vào Google Drive tại:
   `MyDrive/Dự án truyện/AI_Video_Studio/<Tên truyện>/input/`
4. Chạy tuần tự các cell:
   - **Bước 1:** Kiểm tra GPU/RAM/ổ đĩa (cảnh báo nếu lỡ chọn T4).
   - **Bước 2:** Mount Google Drive & cấu hình đường dẫn `/content/runtime`.
   - **Bước 3:** Clone / cập nhật mã nguồn từ GitHub.
   - **Bước 4:** Chạy setup với `INSTALL_PROFILE=minimal` (~95 GB thay vì ~150 GB — vừa khít ổ ~236 GB của Colab).
   - **Bước 5:** Khởi động Ollama + ComfyUI qua `pod/start_services.sh` (tự bật SageAttention + FP8 trên GPU ≥ sm_89) và chạy `run.sh check`.
   - **Bước 6:** Nhập `SERIES_NAME`, `CHAPTERS` (vd `1` hoặc `1-3`), `MAX_SCENES` (`0` = chạy full; `5` = chạy thử pilot 5 cảnh), rồi chạy để xem log trực tiếp.
   - **Bước 7:** Đẩy `_state/` lần cuối, chờ Drive ghi xong, và (tùy chọn) tự gọi `runtime.unassign()` để dừng trừ CU.

---

## 5. Cơ chế Resume khi phiên Colab bị ngắt giữa chừng

Toàn bộ ổ `/content` trên Colab sẽ bị xóa sạch khi phiên ngắt hoặc rớt mạng, nhưng bạn **không bị mất tiến độ đã làm**:

1. **Tự động lưu định kỳ (`upload.checkpoint_work: auto` → bật trên Colab):**
   - Sau bước tạo giọng đọc (`audio/`), sau **mỗi 5 ảnh** vẽ xong (`images/`), và sau **mỗi 5 clip motion** (`motion/`), pipeline tự động chép các file mới sinh cùng `state.json`, `scenes.json`, `prompts.json` lên `<Tên truyện>/_checkpoint/chXXXX/` trên Google Drive.
   - Song song đó, Story Bible, ảnh mẫu casting (`refs/`), và dấu `.done` luôn được đồng bộ vào `<Tên truyện>/_state/`.
2. **Tự động khôi phục khi chạy lại:**
   - Mở runtime Colab mới và chạy lại **Bước 1 → Bước 6** với đúng `SERIES_NAME` và `CHAPTERS`.
   - Đầu mỗi chương chưa `.done`, pipeline tự kéo `_state/` và `_checkpoint/chXXXX/` từ Drive về `/content/AI_Video_Studio/projects/<slug>/work/chXXXX/`.
   - Nhờ cơ chế kiểm tra tồn tại + fingerprint ở từng bước, tool **tự động bỏ qua** toàn bộ audio, ảnh và clip motion đã làm ở phiên trước, chỉ chạy tiếp các shot còn thiếu!
3. **Tự động dọn dẹp:**
   - Ngay khi chương dựng xong và video đã copy an toàn lên Drive (`chapters/Chuong_XXXX.mp4`), thư mục `_checkpoint/chXXXX/` trên Drive được **tự động xóa** để không chiếm dung lượng Drive.

---

## 6. Số đo thực tế (18/12/2026 — A100-SXM4-40GB, Colab Pro, ~9,6 CU/giờ)

Chương "Ao cá Lv1" (truyện mới, ~5.900 chữ): audio 852 s → video **14:12**, 269 shot
(88 Wan I2V + 19 nhép miệng S2V + 162 Ken Burns cảnh không người).

| Giai đoạn | Thời gian | CU |
|---|---:|---:|
| Cài môi trường + khởi động dịch vụ (phiên mới) | ~15 phút | ~2,4 |
| Phân tích thể loại (Ollama) | 2,8 phút | 0,45 |
| TTS VieNeu + kiểm ASR | 1,4 phút | 0,2 |
| Casting ảnh mẫu (2 nhân vật, thiếu LoRA Lightning → 24 bước) | 4 phút | 0,65 |
| Keyframe Qwen-Image-Edit (cảnh trống ~6 s/ảnh, có nhân vật ~12 s/ảnh) | 30,7 phút | 4,9 |
| QA ảnh qwen2.5vl + vẽ lại 20 ảnh | 10 phút | 1,6 |
| Motion Wan 2.2 14B (I2V ~24 s/shot, S2V ~40 s/shot) | 57 phút | 9,1 |
| Dựng video trên **CPU** (encode 269 đoạn + crossfade + ghép tiếng/phụ đề) | 32 phút | 5,1 |
| **Tổng một chương 14 phút** | **~2 giờ 35 phút** | **~25 CU** |

Nhận xét:
- A100 **không có NVENC** → 32 phút dựng video GPU đứng không. G4 (RTX PRO 6000, có NVENC) rút bước này còn ~5–8 phút.
- Gộp nhiều chương trong một phiên để chỉ tốn 1 lần cài đặt.
- Với 200 CU/tháng: ~8 chương dài 14 phút, hoặc ~13 chương dài 8 phút.
- Notebook ghi `review/colab_run_log.txt` (log có mốc thời gian) và `review/colab_gpu.csv` (GPU %, VRAM, W, RAM mỗi 30 s) để tính lại chi phí.
