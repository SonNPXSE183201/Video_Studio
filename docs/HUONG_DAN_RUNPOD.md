# Hướng dẫn chạy AI Video Studio trên RunPod

> Cập nhật: phong cách **donghua 3D tiên hiệp (`donghua_3d`)**, **biên tập chi tiết cấp shot (2–6s/shot bám timeline audio)**, giọng đọc **VieNeu-TTS v3 Turbo** mặc định **1 giọng duy nhất Ngọc Huyền (`voice_mode: single`)** (vẫn giữ tùy chọn `per_character`), **pod chỉ dùng Container Disk** (đồng bộ `_state/` qua Google Drive), **chế độ pilot (`--max-scenes N`)**, và các lệnh (`voices`, `sync`).

## 0. Tóm tắt nhanh

| Việc | Lệnh / thao tác |
|---|---|
| Pod mới (chỉ Container Disk ≥ 250 GB) | Đặt `rclone.conf` vào `/root/AI_Video_Studio/rclone.conf` (hoặc đặt biến môi trường `RCLONE_CONF_B64`) → Terminal: `curl -fsSL https://raw.githubusercontent.com/SonNPXSE183201/Video_Studio/main/pod/bootstrap.sh \| bash` |
| Kiểm tra hệ thống & giọng VieNeu | `cd /root/AI_Video_Studio && bash run.sh check && bash run.sh voices` |
| Kéo dự án cũ từ Drive về pod mới | `bash run.sh sync "Tên Truyện" pull [--chapters-folder input_chapters]` |
| Tạo dự án mới | `bash run.sh new "Tên Truyện" --from /root/upload` |
| Thử kết nối Drive | `bash run.sh drive ten_truyen` |
| **Chạy thử Pilot (3 cảnh đầu)** | `bash run.sh run ten_truyen --chapters 1 --max-scenes 3` (xuất `Chuong_0001_pilot.mp4` + upload Drive, **không** `.done`) |
| Làm phim full, xong tự tắt pod | `nohup bash run.sh run ten_truyen --stop-pod > /root/run.log 2>&1 &` |
| Xem tiến độ | `tail -f /root/run.log` hoặc `bash run.sh status ten_truyen` |

## 1. Kiến trúc lưu trữ: Container-disk-only + Google Drive `_state/`

Tool chạy hoàn toàn **không cần Network/Global Volume** — chỉ cần **Container Disk ≥ 250 GB** trên RunPod:
- Toàn bộ runtime, ComfyUI, Ollama, `/opt/vieneu-venv` và model đặt tại `/opt/ai-video-studio-runtime` (ổ NVMe nội bộ của pod, đọc/ghi rất nhanh).
- Dự án đặt tại `/root/AI_Video_Studio/projects/<du_an>/`.
- **Trạng thái bền vững** (Story Bible `characters.json`, `locations.json`, `props.json`, `chapter_summaries.json`, `glossary.json`, ảnh mẫu `refs/`, `series.yaml`, `overrides.yaml`, dấu `.done`, `episodes.json`) được tự động đồng bộ qua Google Drive (`AI_Video_Studio/<Tên truyện>/_state/`):
  - **Đầu lệnh `run`:** tự `pull_state` từ Drive và nạp lại Bible/ảnh mẫu.
  - **Trong lúc chạy:** tự `push_state` sau khi khóa giọng / casting ảnh mẫu, sau mỗi chương, sau khi ghép tập và trong khối `finally` trước khi tắt pod.
- **Cảnh báo dung lượng ổ:** tool tự đo ổ container và cảnh báo khi trống `< 60 GB` (`runpod.min_disk_free_gb`).
- **Tương thích ngược:** nếu bạn vẫn gắn volume tại `/workspace`, `setup_pod.sh` tự nhận diện và dùng volume đó làm cache model như cũ (`USE_VOLUME_CACHE=0` để ép bỏ qua volume).

| | Container-disk-only (khuyên dùng) | Gắn Volume `/workspace` |
|---|---|---|
| Phí lưu trữ khi tắt pod | **$0/tháng** (không giữ volume) | ~$4.5–$10.5/tháng |
| Thuê GPU | **ở mọi vùng, mọi tài khoản** | phụ thuộc vùng / tài khoản |
| Khi Stop/Terminate pod | Mất container disk; bật pod mới chạy `bootstrap.sh` + `sync <ten> pull` là tiếp tục đúng chỗ dừng | Giữ cache model trên `/workspace` |
| Tốc độ đọc model | Rất nhanh (NVMe nội bộ) + tải song song `hf_transfer` | Phải chép từ volume sang ổ container |

## 2. Chọn GPU

Tool **tự đo VRAM/RAM** rồi chọn model và mức chất lượng (mục 7), nên thuê máy nào cũng chạy được. Khác biệt chỉ là tốc độ và chất lượng.

| Máy (giá trên tài khoản, 20/11/2026) | VRAM / RAM / vCPU | NVENC | Tool tự chọn | Ước tính 1 chương ~11 phút video |
|---|---|---|---|---|
| **A40** ($0.59/h) | 48 / 46–50 / 9 | ✅ | Wan 14B + nhép miệng, mức "thường" | ~3–4 giờ, ~$1.8–2.4 |
| **RTX PRO 4500 SE** ($0.72/h) | 32 / 94 / 16 | ✅ | Wan 14B + nhép miệng, mức "thường" | ~2–2,5 giờ, ~$1.5–1.9 |
| **L40S** ($1.09/h) | 48 / thường ≥ 60 / 16 | ✅ | mức **"cao"**: 720p, LLM 32B | ~2–3 giờ, ~$2.2–3.3 |
| **RTX PRO 6000** ($2.69/h) | 96 / 161 / 16 | ✅ | mức **"tối đa"**: 720p, LLM 72B | ~1–1,5 giờ, ~$2.7–4 |
| RTX 4090 ($0.89/h) | 24 / 31 / 12 | ✅ | Wan 5B, không nhép miệng (RAM < 40 GB) | — |
| B300 MIG 34GB ($0.50/h) | 34 / 71 / 6 | ❌ | Wan 14B + nhép miệng | dựng video bằng CPU, chậm |
| H100 / A100 / B200 | 80+ | ❌ | mức "tối đa" | đắt, dựng video bằng CPU |

Các con số thời gian và chi phí là **ước tính**: Wan 14B và S2V chưa đo trên pod thật. Số đo thật của chế độ cũ nằm ở mục 10.

**Lưu ý khi thuê:**
- Xem cột **RAM** ở khung bên phải trang Deploy. RAM quyết định có dùng được Wan 14B hay không (cần ≥ 40 GB). Gắn volume Global có thể làm giảm RAM ở một số máy, ví dụ RTX PRO 4500 thường chỉ còn 30 GB, trong khi bản SE vẫn có 94 GB.
- Nên chọn máy **có NVENC**. Máy không có NVENC phải mã hóa video bằng CPU.
- GPU Blackwell (RTX PRO 4000/4500/6000, 5090, B300) cần template **CUDA 12.8**. Setup tự kiểm tra và tự nâng PyTorch nếu cần.
- Máy hết chỗ: bấm **Deploy when available** để pod tự bật khi có máy. Pod bật là bắt đầu tính tiền.

## 3. Deploy pod

1. **Pods → Deploy.**
2. **Template:** `PyTorch 2.8.0`, phiên bản **CUDA 12.8.1** (`runpod/pytorch:...-cu1281-torch280-ubuntu2404`).
3. **Set overrides:**
   - **Container disk ≥ 250 GB** (đủ chứa ComfyUI, Ollama, `/opt/vieneu-venv`, ~130 GB model và ≥ 60 GB trống để render).
   - Tích **Start Jupyter notebook** và **SSH terminal access**.
   - Cổng HTTP 8888.
   - *(Tùy chọn, rất tiện)* Trong **Environment Variables**, thêm `RCLONE_CONF_B64=<nội dung rclone.conf mã hóa base64>` để bootstrap tự ghi `/root/AI_Video_Studio/rclone.conf`.
4. **GPU:** theo mục 2. Kiểm tra RAM ở khung bên phải (≥ 40 GB cho Wan 14B + S2V).
5. **Storage:** **không bắt buộc gắn volume** (chế độ Container-disk-only). Nếu muốn tái dùng cache volume cũ thì vẫn có thể gắn vào `/workspace`.
6. **Pod name:** ví dụ `video_studio`. **Instance pricing:** On-Demand.
7. Bấm **Deploy Pod**.

## 4. Cài đặt trên pod mới

1. **Pods** → bấm tên pod → **Connect** → **Jupyter Lab** (đợi Ready).
2. Nếu chưa đặt `RCLONE_CONF_B64`, kéo `rclone.conf` (remote tên `gdrive`) vào `/root/AI_Video_Studio/rclone.conf` (hoặc `/workspace/rclone.conf` nếu gắn volume).
3. Mở **Terminal** và chạy:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/SonNPXSE183201/Video_Studio/main/pod/bootstrap.sh | bash
   cd /root/AI_Video_Studio
   bash run.sh check
   bash run.sh voices
   ```
   - `setup_pod.sh` tải model song song bằng `hf_transfer`, cài thêm venv cô lập `/opt/vieneu-venv` qua `pod/setup_vieneu.sh`, bỏ qua các file đã tồn tại và in bảng tổng kết thời gian + dung lượng ổ trống cuối quá trình cài.
   - Cài xong khi log in dòng `CÀI ĐẶT HOÀN TẤT`.

**Setup tải những gì:**

| Nhóm | Model |
|---|---|
| Vẽ ảnh (donghua 3D) | Qwen-Image-Edit 2509 + Lightning (chính, hỗ trợ tối đa 3 ảnh tham chiếu), Qwen-Image + Lightning, SDXL (dự phòng) |
| Chuyển động | Wan 2.2 14B I2V (2 tầng + LightX2V), Wan 2.2 5B (pod yếu) |
| Nhép miệng | Wan 2.2 S2V 14B + wav2vec2 (dùng track riêng từng speaker 16 kHz) |
| Đạo diễn / kiểm ảnh | qwen2.5:14b, qwen2.5vl:7b (+ 32b/72b nếu pod đạt mức cao) |
| Giọng đọc | **VieNeu-TTS v3 Turbo** (48 kHz, `/opt/vieneu-venv`, narrator **Ngọc Huyền** + các preset nhân vật), PhoWhisper-large (ASR), OmniVoice (dự phòng) |

## 5. Google Drive & cấu trúc thư mục (`AI_Video_Studio/`)

- Mọi thứ đưa vào thư mục gốc **"Dự án truyện"** có ID `1zhjUmFAQ8lqrx_0pgXdAG_45G7kssl7i` (`settings.yaml > upload.root_folder_id`), nằm bên trong thư mục tổng **`AI_Video_Studio`** (`upload.base_folder: "AI_Video_Studio"`).
- Tool upload theo **ID thư mục** để tránh lỗi tên tiếng Việt có dấu.
- Mỗi bộ truyện có một thư mục con mang tên truyện (lấy từ `series.yaml > title`, đổi được bằng `drive_folder`):

```
Dự án truyện (root_folder_id = 1zhjUmFAQ8lqrx_0pgXdAG_45G7kssl7i)/
└── AI_Video_Studio/
    └── <Tên truyện>/
        ├── <du_an>_Tap001_Chuong0001-0010.mp4   video tập (ghép 10 chương)
        ├── chapters/
        │   ├── Chuong_0001_pilot.mp4            video chạy thử chế độ pilot (--max-scenes N)
        │   └── Chuong_0001.mp4                  video từng chương (khi bật upload_chapters)
        ├── review/                              storyboard, báo cáo lỗi từng chương (và bản _pilot)
        └── _state/                              trạng thái bền vững (tự pull đầu phiên, push sau casting/chương/cuối phiên)
            ├── series.yaml, overrides.yaml
            ├── bible/                           characters.json (kèm voice_id), locations.json, props.json,
            │                                    glossary.json, chapter_summaries.json
            ├── refs/                            ảnh mẫu khuôn mặt, trang phục, địa điểm, đạo cụ
            └── work/                            episodes.json, ch*/.done, ch*/state.json, ch*/scenes.json
```

- **Thử kết nối:** `bash run.sh drive <du_an>` ghi file `_kiem_tra_ket_noi.txt` vào `AI_Video_Studio/<Tên truyện>/review/`.
- **Đồng bộ state thủ công:**
  - `bash run.sh sync "Tên Truyện" pull` — kéo `_state/` (và thư mục chương nếu cấu hình `chapters_folder` hoặc truyền `--chapters-folder ...`) về pod mới.
  - `bash run.sh sync "Tên Truyện" push` — đẩy `_state/` hiện tại lên Drive.
  - Bỏ qua sync khi test offline: thêm `--no-state-sync` vào lệnh `run` hoặc `redo`.
- **`.done`:** tập đã lên Drive thì các chương của tập được đánh dấu `.done`, xóa ảnh/clip/audio/video trung gian (~1 GB/chương), và đẩy `.done` lên `_state/`. Muốn làm lại: `--force done`.

### Cache cài đặt/model trên Drive (`AI_Video_Studio/_cache/`) — đã đo thực tế

| Nguồn | Tốc độ đo trên pod RTX 6000 Ada (12/2026) |
|---|---|
| Hugging Face (Wan 2.2, Qwen-Image, S2V…) | **90–120 MB/s** |
| Hugging Face repo `goofyai/3d_render_style_xl` | 1.8 MB/s (810 MB ≈ 7.5 phút) |
| Google Drive qua client_id **dùng chung** của rclone | **< 6 MB/s**, hay bị `rateLimitExceeded` |

Vì vậy mặc định **chỉ cache file tải chậm từ nguồn gốc** (`CACHE_ITEMS=slow`); model lớn vẫn tải song song từ Hugging Face (nhanh và rẻ nhất). `bootstrap.sh` tự `drive_cache.sh pull` trên pod chỉ có container disk.

```bash
bash pod/drive_cache.sh status          # xem cache trên Drive
bash pod/drive_cache.sh push            # đẩy file nguồn chậm lên Drive (làm 1 lần)
CACHE_ITEMS="env hf ollama models" bash pod/drive_cache.sh push   # đẩy hết (chỉ nên khi Drive nhanh)
```

Thời gian bật pod mới (container disk 250 GB): cài thư viện + ComfyUI + VieNeu ≈ 5–8 phút, tải ~150 GB model ≈ 20–25 phút → **≈ 30 phút ≈ $0.40** (RTX 6000 Ada $0.77/giờ). Pod đã có model (chạy lại setup): ≈ 4–5 phút.

**Nên tạo client_id Google Drive riêng cho rclone** (client dùng chung đang bị Google siết và sẽ ngừng trong 2026):
1. Vào https://console.cloud.google.com → tạo project → *APIs & Services* → bật **Google Drive API**.
2. *OAuth consent screen*: External, thêm email của bạn vào *Test users* (hoặc Publish app).
3. *Credentials* → *Create credentials* → *OAuth client ID* → loại **Desktop app** → lấy *Client ID* và *Client secret*.
4. Trên máy tính: `rclone config` → sửa remote `gdrive` → nhập client_id/client_secret → đăng nhập lại → chép `rclone.conf` mới lên pod (`/workspace/rclone.conf`).
5. Đo lại: `CACHE_ITEMS="env" bash pod/drive_cache.sh push` rồi `pull` trên pod mới; nếu Drive ≥ 80 MB/s thì bật thêm `env hf ollama`.

## 6. Làm video: Phong cách 3D Donghua, VieNeu & Chế độ Pilot

### Bước 1: Tạo dự án hoặc kéo từ Drive
```bash
cd /root/AI_Video_Studio
# Bộ truyện mới (mặc định art_style = donghua_3d, vẫn hỗ trợ anime_cn / 3d_donghua / cinematic_realistic)
bash run.sh new "Nghịch Lưu Quang Âm" --from /root/upload

# Hoặc tiếp tục bộ truyện đã chạy trước đó trên pod mới:
bash run.sh sync "Nghịch Lưu Quang Âm" pull --chapters-folder input_chapters
```

### Bước 2: Chạy thử Pilot (`--max-scenes N`)
Nên chạy thử 3 cảnh đầu trước để kiểm tra hình ảnh `donghua_3d`, giọng đọc VieNeu và nhép miệng chỉ trong vài phút:
```bash
bash run.sh run nghich_luu_quang_am --chapters 1 --max-scenes 3
```
Chế độ pilot sẽ:
- Chỉ đạo diễn, tạo giọng, vẽ ảnh, làm chuyển động và dựng video cho **3 cảnh đầu tiên**;
- Xuất file **`output/chapters/Chuong_0001_pilot.mp4`** (kèm storyboard/báo cáo `_pilot`) và **tự upload lên `AI_Video_Studio/<Tên truyện>/chapters/`**;
- **KHÔNG** ghép tập và **KHÔNG** đánh dấu `.done` (lần chạy full sau sẽ tận dụng lại cache 3 cảnh này).

### Bước 3: Chạy full toàn bộ chương
```bash
nohup bash run.sh run nghich_luu_quang_am --stop-pod > /root/run.log 2>&1 &
tail -f /root/run.log
```

### Giọng đọc VieNeu-TTS v3 Turbo & tùy chọn CLI
- Mặc định `tts.backend: vieneu`, **`tts.voice_mode: single`**, dùng duy nhất giọng **`Ngọc Huyền`** (48 kHz) cho toàn bộ bộ truyện (cả dẫn truyện lẫn thoại, kể cả với dự án cũ đã có `voice_id` trong `characters.json`).
- Trước khi tạo giọng, `SceneDirector.attribute_audio_chunks` vẫn gắn `kind` (`narration`/`dialogue`/`inner_thought`/`system`) và `speaker_id` cho từng chunk để phục vụ **biên tập shot thoại** và **nhép miệng S2V**.
- Nếu muốn bật đa giọng theo nhân vật, thêm `--voice-mode per_character` (hoặc đặt `voice.mode: per_character` trong `series.yaml`): `VoiceCaster` tự khóa preset thật theo `(giới tính, độ tuổi, vai trò)` cho nhân vật `main`/`support`.
- Xem danh sách preset thật đang có trên pod: `bash run.sh voices`.
- Dùng lại OmniVoice dự phòng: thêm `--tts-backend omnivoice` (giọng clone đặt qua `bash run.sh voice <du_an> giong.wav`).

### Biên tập chi tiết cấp shot, hình ảnh 3D Donghua & chuyển động
- **Biên tập chi tiết cấp shot:** mỗi cảnh được tách thành các shot **2–6 giây** khớp đúng thời lượng chunk audio. Mỗi lời thoại có shot riêng quay **người nói** (trung/cận cảnh, 1 người, nhép miệng S2V với track riêng của người nói, tùy chọn chèn shot phản ứng người nghe); lời dẫn có shot hành động/đạo cụ/toàn cảnh đúng từng câu. Shot > 5 giây tự tách thành nhiều shot với keyframe mới thay vì nối dài 1 keyframe.
- **Chế độ pilot (`--max-scenes N`):** vẫn đếm theo số **cảnh**, và render đầy đủ toàn bộ các shot của N cảnh đó.
- **Ảnh tham chiếu làm mới sau casting:** mỗi shot gửi tối đa **3 ảnh tham chiếu** khớp đúng thứ tự slot — cảnh đôi: (1) mặt nhân vật trái, (2) mặt nhân vật phải, (3) bối cảnh hoặc trang phục; cảnh đơn/thoại: (1) mặt nhân vật, (2) trang phục chương, (3) bối cảnh. Casting có VLM kiểm tra giới tính để nhân vật nam luôn nam tính rõ ràng; QA tự vẽ lại nếu phát hiện trùng mặt/clone hoặc thiếu/thừa nhân vật.
- **Chuyển động Wan 2.2 (tinh chỉnh 6 bước, shift 8.0, low-noise LoRA 0.85):** co giãn số khung theo độ dài từng shot (2–5s) và mặc định neo lại keyframe gốc (`reanchor_each_clip: true`) khi cần nối clip; tùy chọn FLF2V bằng `--continuation`.
- **`--stop-pod`:** đẩy `_state/` lần cuối trong khối `finally` rồi tắt pod qua RunPod API / `runpodctl`.

## 6b. Xem tool đang làm gì (trong lúc chạy)

Google Drive chỉ có kết quả khi làm xong. Trong lúc chạy, xem trực tiếp trên pod qua JupyterLab:
1. Mở **RunPod → Pods → tên pod → Connect → Jupyter Lab**.
2. Vào **`workspace` → `video_studio_projects` → `<du_an>`**.
3. Nháy đúp để mở file: ảnh, video, âm thanh đều xem/nghe được ngay trong Jupyter.
4. Bấm **⟳ (Refresh)** phía trên cây thư mục để thấy file mới.

| Muốn xem | Đường dẫn (trong thư mục dự án) | Có từ khi nào |
|---|---|---|
| Thể loại, phong cách tool đã chọn | `series.yaml` | Sau bước phân tích |
| Hồ sơ nhân vật, địa điểm | `bible/characters.json`, `bible/locations.json` | Sau Story Bible |
| Kịch bản phân cảnh (nhân vật, hành động, người nói, prompt) | `work/ch0001/scenes.json`, `work/ch0001/prompts.json` | Sau bước đạo diễn |
| Giọng đọc cả chương | `work/ch0001/audio/chapter.wav` | Sau bước giọng đọc |
| Ảnh mẫu khuôn mặt nhân vật | `refs/<nhan_vat>/ref.png` | Khi bắt đầu vẽ |
| Ảnh từng cảnh (hiện dần) | `work/ch0001/images/scene_0001.png`... | Trong lúc vẽ ảnh |
| Clip chuyển động từng cảnh (hiện dần) | `work/ch0001/motion/scene_0001.mp4`... | Trong lúc làm chuyển động |
| Video hoàn chỉnh | `output/chapters/Chuong_0001.mp4` | Khi xong |
| Storyboard, thumbnail, báo cáo lỗi | `output/storyboards/`, `output/thumbnails/`, `output/reports/` | Khi xong |

Xem tiến độ bằng Terminal (**File → New → Terminal**):
```bash
grep -vE 'transformers|Loading|Warning' /workspace/run.log | tail -20       # đang làm bước nào
cd /root/AI_Video_Studio && bash run.sh status <du_an>                       # bảng: cảnh, audio, ảnh, clip, video
ls /workspace/video_studio_projects/<du_an>/work/ch0001/images | wc -l       # đã vẽ bao nhiêu ảnh
ls /workspace/video_studio_projects/<du_an>/work/ch0001/motion | wc -l       # đã làm bao nhiêu clip
nvidia-smi                                                                   # GPU đang chạy bao nhiêu %
```

**Lưu ý:**
- Chỉ xem; đừng sửa hay xóa file trong `work/` khi tool đang chạy.
- Chương đã `.done` thì ảnh/clip trung gian đã bị xóa; xem bản cuối trên Drive.
- Sau khi pod tắt, mọi thứ vẫn nằm trên volume; bật pod lên là xem lại được.

**Thêm chương để sản xuất:**
- Kéo file `Chuong_xxxx.txt` (UTF-8, tên có số chương) vào `workspace/video_studio_projects/<du_an>/chapters/`.
- Lần chạy `run` sau sẽ tự làm các chương chưa xong.
- `/workspace/upload` chỉ dùng một lần khi tạo dự án bằng `new --from`.

## 7. Tự chọn model và nâng chất lượng theo pod

| Mức | Điều kiện | Thay đổi |
|---|---|---|
| thường | mọi pod | Video 832×480 phóng lên 1080p, LLM đạo diễn 14B |
| cao | VRAM ≥ 44 GB và RAM ≥ 60 GB | Video **1280×720**, nhép miệng 1024×576, **LLM 32B** |
| tối đa | VRAM ≥ 80 GB và RAM ≥ 120 GB | Video 720p, nhép miệng 720p, **LLM 72B + VLM 32B**, QA chặt hơn |

**Model chuyển động** (`motion.model: auto`):
- VRAM ≥ 24 GB và RAM ≥ 40 GB: Wan 14B + nhép miệng.
- VRAM ≥ 20 GB và RAM ≥ 40 GB: Wan 14B, không nhép miệng.
- Yếu hơn: Wan 5B.
- Thiếu file model nào thì tự lùi sang model còn lại, cuối cùng là Ken Burns.

**Cấu hình thêm:**
- Log ghi rõ lựa chọn, ví dụ: `Pod: NVIDIA A40 45 GB VRAM, RAM 46 GB -> mức chất lượng 'thường'`.
- Ngưỡng và giá trị sửa trong `settings.yaml > quality` và `motion.auto`.
- Muốn cố định: `quality.auto: false`, `motion.model: wan22_14b`.

## 8. Tắt pod / chuyển pod mới / chuyển tài khoản RunPod

Nhờ cơ chế **Container-disk-only + Drive `_state/`**, bạn **không cần mang theo volume** khi đổi pod hay đổi tài khoản RunPod:
1. Deploy pod mới (Container Disk ≥ 250 GB), cung cấp `rclone.conf` (hoặc đặt biến môi trường `RCLONE_CONF_B64`).
2. Chạy bootstrap & kéo state về:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/SonNPXSE183201/Video_Studio/main/pod/bootstrap.sh | bash
   cd /root/AI_Video_Studio
   bash run.sh sync "Nghịch Lưu Quang Âm" pull --chapters-folder input_chapters
   nohup bash run.sh run nghich_luu_quang_am --stop-pod > /root/run.log 2>&1 &
   ```
   - Lệnh `run` tự động `pull_state`, tiếp tục từ các chương chưa `.done`, giữ nguyên toàn bộ Story Bible (nhân vật, ngoại hình, trang phục, đạo cụ, tóm tắt liên chương, giọng đã khóa) và ảnh mẫu `refs/`.
   - Gộp cài đặt + tự chạy: `curl ... | AUTO_RUN=1 PROJECT=<du_an> bash`.

| Lưu bền vững trên Google Drive (`AI_Video_Studio/<Tên truyện>/_state/`) | Mất khi Stop pod (tự tạo lại nhanh) |
|---|---|
| `series.yaml`, `overrides.yaml`, `bible/*` (nhân vật + khóa giọng, địa điểm, đạo cụ, glossary, tóm tắt), `refs/*`, `episodes.json`, `ch*/.done`, `ch*/scenes.json` | `/root/AI_Video_Studio`, `/opt/ai-video-studio-runtime` (Python, ComfyUI, Ollama, VieNeu venv, model AI), file trung gian `images/motion/audio/render` |

## 10. Chi phí và số đo thực tế

**Volume:** ~$4.5/tháng (Global, ~150 GB), cộng phí đọc/ghi.

**Pod:** giá GPU + ổ container 200 GB (~$0.028/giờ). Chỉ tính tiền khi pod chạy; mỗi lần bật mất thêm 10–20 phút cài.

**Số đo thật (chế độ cũ, 19/11/2026, RTX PRO 4500, chương 7,5 phút video):**

| Bước | Thời gian |
|---|---|
| Phân tích + đạo diễn 27 cảnh | ~3 phút |
| Giọng đọc 90 đoạn | 3,8 phút |
| Vẽ 27 ảnh + QA + vẽ lại | 14 phút (~10 s/ảnh không có ảnh mẫu, ~20 s/ảnh có ảnh mẫu) |
| Chuyển động 7 clip Wan 5B | 19 phút (~2 phút/clip) |
| Dựng video (NVENC) | 4 phút |
| **Tổng** | **~45 phút, ~$0.55** |

Các điểm nghẽn đo được đã sửa trong code:
- Chép model sang ổ container: volume Global đọc chỉ ~170 MB/s.
- Dùng LoRA Lightning cho Qwen-Edit: từ 130 s/ảnh xuống ~20 s/ảnh.
- Dùng một model vẽ cho mọi cảnh: đổi model mất ~6 phút mỗi lần.

**Chế độ phim** tạo chuyển động cho mọi cảnh (~120 clip mỗi chương), nên ước tính đắt hơn khoảng 3–4 lần: **~$1.5–2.5/chương**. Muốn giảm:
- `motion.coverage: ratio` + `motion.ratio: 0.3`: chỉ 30% số cảnh có chuyển động.
- `motion.lipsync: false`: tắt nhép miệng.

## 11. Tùy chọn khi cài

Đặt biến trước `bash`, ví dụ `curl ... | INSTALL_SDXL=0 bash`:

| Biến | Mặc định | Tác dụng |
|---|---|---|
| `INSTALL_WAN14B` | 1 | Wan 2.2 14B I2V (~30 GB) |
| `INSTALL_S2V` | 1 | Wan 2.2 S2V nhép miệng (~17 GB) |
| `INSTALL_WAN5B` | 1 | Wan 2.2 5B cho pod yếu (~10 GB) |
| `INSTALL_QWEN_EDIT` | 1 | Qwen-Image-Edit, model vẽ chính (~21 GB) |
| `INSTALL_QWEN_IMAGE` | 1 | Qwen-Image dự phòng (~21 GB) |
| `INSTALL_SDXL` | 1 | SDXL dự phòng cuối (~7 GB) |
| `UPDATE_COMFYUI` | 0 | `1` = cập nhật ComfyUI khi `check` báo thiếu node |
| `LOCAL_MODEL_CACHE` | 1 | `0` = không chép model sang ổ container (khi container disk nhỏ) |
| `LOCAL_MODEL_CACHE_RESERVE_GB` | 8 | Dung lượng chừa lại trên ổ container |
| `AUTO_RUN=1 PROJECT=<du_an>` | — | Cài xong tự chạy dự án ở chế độ nền |

## 12. Sự cố thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `git clone` báo `chmod ... Operation not permitted` | Volume Global: dùng lệnh bootstrap (code đặt ở `/root`) |
| `Ollama/ComfyUI chưa chạy` | Chạy lại lệnh bootstrap |
| `CUDA out of memory` | Đặt `motion.model: wan22_5b`, hoặc `quality.auto: false` |
| `no kernel image is available` | GPU Blackwell: dùng template CUDA 12.8, chạy lại bootstrap |
| Pod bị kill, log dừng đột ngột | Thiếu RAM: thuê máy RAM cao hơn (xem cột RAM khi Deploy) |
| Dựng video rất chậm | Máy không có NVENC: chọn máy khác |
| Upload Drive lỗi `invalid_grant` | Token hết hạn: trên máy nhà chạy `rclone config reconnect gdrive:`, rồi kéo `rclone.conf` mới vào `/workspace` |
| Ảnh một cảnh xấu | `bash run.sh redo <du_an> --ch 1 --scene 12 --stage image` |
| Đọc sai tên riêng / từ mượn | Thêm vào `bible/glossary.json`, rồi chạy `run --force audio` |
| Terminal Jupyter không hiện chữ | Gõ `echo .` rồi Enter để làm mới màn hình |
| Log | `/workspace/setup.log`, `/workspace/run.log`, `/workspace/ai-video-studio-runtime/logs/`, `<du_an>/logs/` |
