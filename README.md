# 🎬 AI Video Studio

Biến chương truyện chữ tiếng Việt (tiên hiệp, tu tiên, trọng sinh, hệ thống...) thành video phong cách **donghua 3D Trung Quốc điện ảnh** hoàn chỉnh:
- phong cách vẽ mặc định **`donghua_3d`** (da sứ PBR, hán phục thêu kim tuyến, trâm ngọc pha lê như *Thế Giới Hoàn Mỹ / Đấu La Đại Lục*; vẫn giữ `anime_cn`, `3d_donghua`, `cinematic_realistic`, `ink_painting`);
- giọng đọc **VieNeu-TTS v3 Turbo (48 kHz)** dùng **1 giọng duy nhất mặc định (`voice_mode: single`)** với narrator **Ngọc Huyền** cho toàn bộ bộ truyện cả dẫn truyện lẫn thoại (vẫn giữ `--voice-mode per_character` làm tùy chọn, OmniVoice làm dự phòng);
- **biên tập chi tiết cấp shot (2–6 giây/shot)** bám sát timeline audio: mỗi lời thoại có shot riêng quay người nói (trung/cận cảnh + S2V nhép miệng), lời dẫn có shot hành động/cận đồ vật/toàn cảnh đúng nội dung câu, shot > 5 giây tự tách keyframe mới;
- giữ đồng nhất **nhân vật (nam tính rõ ràng cho nhân vật nam, kiểm tra giới tính khi casting), trang phục theo chương, địa điểm, đạo cụ** qua tối đa 3 ảnh tham chiếu làm mới ngay sau casting (cảnh đôi: slot 1 nhân vật trái, slot 2 nhân vật phải, slot 3 bối cảnh/trang phục);
- hỗ trợ **pod chỉ dùng Container Disk** (không cần network volume): trạng thái bền vững (`bible`, `refs`, voice map, `.done`, tóm tắt chương) tự động đồng bộ qua Google Drive (`_state/`);
- **chế độ pilot (`--max-scenes N`)**: dựng thử trọn luồng N cảnh đầu mỗi chương (`Chuong_0001_pilot.mp4`), upload thẳng lên Drive mà không đánh dấu `.done`.

Chạy hoàn toàn bằng terminal trên **RunPod** hoặc qua Notebook trên **Google Colab Pro** (xem [docs/HUONG_DAN_COLAB.md](docs/HUONG_DAN_COLAB.md) và [colab/AI_Video_Studio_Colab.ipynb](colab/AI_Video_Studio_Colab.ipynb)).

### Tối ưu tốc độ & đa dạng khung hình
- **Wan 2.2 14B LightX2V 4 bước (`split_step: 2`, `shift: 5.0`)** kết hợp dynamic frames theo độ dài shot, **`--fast fp8_matrix_mult`** (SageAttention toàn cục tắt vì Qwen-Image ra ảnh đen) (tự bật khi cài được `sageattention` trên GPU compute capability ≥ 8.9).
- **Keyframe `1344×768`** cho shot cảnh (giữ nguyên `1664×928` cho chân dung casting), **QA chỉ chạy trên shot có nhân vật (`qa.characters_only: true`, `max_rounds: 1`)** và không unload ComfyUI trên GPU ≥ 80 GB.
- **Gộp shot dẫn truyện ngắn `< 2.5s`** cùng nhân vật & bối cảnh (shot thoại giữ riêng từng dòng), tùy chọn **Ken Burns cho shot thiết lập không nhân vật (`motion.still_establishing: true`)**, và **luân phiên cỡ cảnh / góc máy / chuyển động camera** sau LLM (không bao giờ lặp 3 shot liên tiếp giống nhau).
- **Hỗ trợ Google Colab Pro:** `upload.backend: auto|rclone|mount`, tự động checkpoint `work/chXXXX` mỗi 5 ảnh/shot lên `<Series>/_checkpoint/chXXXX/` để resume khi đứt phiên, và `INSTALL_PROFILE=minimal` bỏ model dự phòng để vừa ổ đĩa Colab.

**Bạn chỉ cần thả file chương `.txt` vào (hoặc cấu hình kéo từ Drive), tool tự làm phần còn lại.**

## Quy trình tự động

| Bước | Tool làm gì | Tự kiểm tra |
|---|---|---|
| Đồng bộ state đầu phiên | Kéo trạng thái bền vững từ Google Drive (`AI_Video_Studio/<Tên truyện>/_state/`) và nạp lại Story Bible / ảnh mẫu / `.done` | bỏ qua khi chạy lần đầu hoặc dùng `--no-state-sync` |
| Phân tích bộ truyện | LLM đọc 3 chương đầu, chọn **thể loại + chủ đề + thời đại**, bộ truyện mới mặc định phong cách **`donghua_3d`**, ghi vào `series.yaml` | dùng từ khóa nếu LLM lỗi |
| Story Bible & phân vai thoại | Quét **nhân vật** (ngoại hình cố định, tuổi, vai trò, trang phục theo chương), **địa điểm**, **đạo cụ (`props.json`)**; gắn `speaker_id` & `kind` cho từng chunk thoại/suy nghĩ/hệ thống | gộp bí danh, giữ ngoại hình ổn định, tóm tắt liên chương (`chapter_summaries.json`) |
| Đạo diễn (biên tập chi tiết) | Chia cảnh rồi tách thành các **shot 2–6 giây** bám timeline audio: thoại quay riêng người nói (trung/cận cảnh, có thể kèm shot phản ứng người nghe), dẫn truyện mô tả hành động đầu→cuối cụ thể, giữ nguyên trang phục/bối cảnh liên tục; shot > 5 giây tự tách keyframe mới | thử lại lô nhỏ hơn; dự phòng tự động; `--max-scenes N` đếm theo cảnh và render toàn bộ shot của N cảnh đó |
| Giọng đọc | **VieNeu-TTS v3 Turbo** chạy trong `/opt/vieneu-venv` (48 kHz): mặc định **1 giọng Ngọc Huyền (`single`)** cho toàn bộ chương (cả dẫn truyện và thoại); bật đa giọng khi cần bằng `--voice-mode per_character` | **PhoWhisper nghe lại** theo lô, bỏ qua tên riêng Hán-Việt & glossary; sai > 15% thì đọc lại (tối đa 3 lần) |
| Casting | Vẽ 3 ảnh chân dung cho nhân vật quan trọng (tăng cường đặc trưng nam tính cho nhân vật nam); VLM **kiểm tra giới tính** và loại ứng viên sai giới tính trước khi chọn ảnh mẫu | tự vẽ lại nếu toàn bộ ứng viên sai giới tính; đẩy ngay lên Drive `_state/` |
| Vẽ ảnh | **Qwen-Image-Edit** làm mới tối đa **3 ảnh tham chiếu sau casting** đúng thứ tự slot (cảnh đôi: 1 mặt trái, 2 mặt phải, 3 bối cảnh/trang phục; cảnh đơn: 1 mặt, 2 trang phục, 3 bối cảnh) | **VLM kiểm** trùng lặp khuôn mặt/clone, thiếu/thừa nhân vật, khớp ảnh mẫu và tự vẽ lại nếu lỗi |
| Chuyển động | **Mọi cảnh** đều chuyển động bằng Wan 2.2 (tùy chọn nối tiếp FLF2V `--continuation` hoặc neo lại ảnh gốc `--reanchor`). Cảnh nhân vật nói thoại một mình dùng **Wan 2.2 S2V** với track audio tách đúng một người nói (16 kHz) | clip lỗi lùi về I2V, cuối cùng là Ken Burns; xuất `.manifest.json` tái lập |
| Dựng phim & đóng gói | Crossfade, phụ đề 2 dòng, watermark, nhạc nền tự nhỏ đi khi có lời, chuẩn âm lượng −16 LUFS; ghép tập và đẩy lên Drive, đồng bộ `_state/` sau mỗi chương và cuối phiên | chế độ pilot xuất `Chuong_XXXX_pilot.mp4` không đánh dấu `.done` |

Mỗi bước có cache riêng: chạy lại chỉ làm phần đã thay đổi. Pod tắt giữa chừng thì lần chạy sau làm tiếp từ chỗ dừng.

## Thể loại có sẵn

```
tien_hiep          Tiên hiệp / tu tiên cổ đại           (mặc định vẽ: hoạt hình 3D)
huyen_huyen        Huyền huyễn / đấu khí                (3D)
lich_su_co_dai     Lịch sử / cung đấu / ngôn tình cổ    (điện ảnh)
do_thi_tq_1980s    Trung Quốc thập niên 1980 (niên đại) (điện ảnh)
do_thi_tq_1990s    Đô thị Trung Quốc thập niên 1990     (điện ảnh)
do_thi_tq_2000s    Đô thị Trung Quốc thập niên 2000     (điện ảnh)
do_thi_tq_2010s    Đô thị Trung Quốc 2010-2015          (điện ảnh)
do_thi_hien_dai    Đô thị hiện đại                      (điện ảnh)
mat_the            Mạt thế / zombie                     (điện ảnh)
linh_di            Linh dị / kinh dị                    (điện ảnh)
khoa_huyen         Khoa huyễn / tương lai               (3D)
```

**Chủ đề cộng thêm** (`themes` trong `series.yaml`, chọn nhiều được, tool tự nhận diện):

```
kinh_doanh    Kinh doanh / trọng sinh làm giàu / thương chiến
quan_truong   Quan trường / chính trường
dau_tri       Đấu trí / mưu lược / trinh thám
```

**Truyện kéo dài nhiều thập kỷ:** tool đếm các năm được nhắc trong từng chương. Nếu chương đã sang thập kỷ khác, tool tự dùng preset đúng thời đại cho chương đó. Muốn cố định thì khai báo trong `series.yaml`:

```yaml
genre_by_chapter:
  "1-150": do_thi_tq_1990s
  "151-400": do_thi_tq_2000s
  "401-": do_thi_tq_2010s
```

## Sử dụng trên RunPod

> Hướng dẫn đầy đủ (chọn GPU, tài khoản mới, Stop/Start, sự cố, số đo thực tế): **[docs/HUONG_DAN_RUNPOD.md](docs/HUONG_DAN_RUNPOD.md)**

### 1. Tạo pod (chỉ cần Container Disk — không bắt buộc Network Volume)
- Template **PyTorch 2.8, CUDA 12.8.1**.
- **Container disk ≥ 250 GB** (không cần gắn volume `/workspace` để tiết kiệm phí lưu trữ; tool tự cảnh báo khi ổ trống `< 60 GB`). Nếu có gắn volume `/workspace`, setup vẫn tự nhận diện và tận dụng làm cache như trước.
- Có thể truyền `rclone.conf` qua biến môi trường `RCLONE_CONF_B64` (base64) hoặc đặt vào `/root/AI_Video_Studio/rclone.conf` / `/workspace/rclone.conf`.
- GPU có NVENC, **RAM ≥ 40 GB** để dùng Wan 14B + nhép miệng. Gợi ý: A40, RTX PRO 4500 SE, L40S (tự lên mức "cao"), RTX PRO 6000 (mức "tối đa").
- Tool **tự phát hiện VRAM/RAM** rồi chọn model: pod mạnh dùng Wan 14B + nhép miệng; pod yếu tự lùi về Wan 5B và bỏ nhép miệng.

### 2. Cài đặt (pod mới hoặc sau mỗi lần bật pod)
```bash
curl -fsSL https://raw.githubusercontent.com/SonNPXSE183201/Video_Studio/main/pod/bootstrap.sh | bash
cd /root/AI_Video_Studio
bash run.sh check
bash run.sh voices    # kiểm tra danh sách preset VieNeu thật (có Ngọc Huyền)
```
- Setup cài tự động venv cô lập `/opt/vieneu-venv` cho VieNeu-TTS v3 Turbo (48 kHz) song song với `ComfyUI` và `Ollama`, tải model đa luồng qua `hf_transfer` và bỏ qua file đã có.

### 3. Google Drive & đồng bộ trạng thái bền vững (`_state/`)
1. Đặt `rclone.conf` (remote tên `gdrive`) vào `/root/AI_Video_Studio/rclone.conf` (hoặc `/workspace/rclone.conf`, hoặc truyền `RCLONE_CONF_B64`).
2. Mọi dữ liệu được đưa vào thư mục gốc **"Dự án truyện"** (`upload.root_folder_id: "1zhjUmFAQ8lqrx_0pgXdAG_45G7kssl7i"`), bên trong thư mục tổng **`AI_Video_Studio/`**, mỗi bộ truyện một thư mục con:
   - `AI_Video_Studio/<Tên truyện>/`: video tập (ghép 10 chương).
   - `AI_Video_Studio/<Tên truyện>/chapters/`: video từng chương (khi bật `upload_chapters`) và **video chạy thử pilot** (`Chuong_0001_pilot.mp4`).
   - `AI_Video_Studio/<Tên truyện>/review/`: storyboard và báo cáo lỗi từng chương.
   - `AI_Video_Studio/<Tên truyện>/_state/`: **trạng thái bền vững** (Story Bible `characters.json`, `locations.json`, `props.json`, `chapter_summaries.json`, `glossary.json`, ảnh mẫu `refs/`, `series.yaml`, `overrides.yaml`, dấu `.done`, `episodes.json` — không bao gồm file trung gian nặng).
3. Khi chạy `run`, tool tự **`pull_state`** lúc mở phiên và **`push_state`** sau khi khóa giọng/casting ảnh mẫu, sau mỗi chương, sau khi ghép tập và trong khối `finally` trước khi tắt pod.
4. Thử kết nối: `bash run.sh drive <du_an>`. Đồng bộ tay: `bash run.sh sync <du_an> pull` / `push`.

### 4. Chạy thử Pilot & sản xuất toàn bộ
```bash
bash run.sh new "Ten Bo Truyen" --from /root/upload                   # tạo dự án (mặc định donghua_3d)
bash run.sh run ten_bo_truyen --chapters 1 --max-scenes 3             # PILOT: dựng trọn luồng 3 cảnh đầu -> Chuong_0001_pilot.mp4 + upload Drive, KHÔNG .done
nohup bash run.sh run ten_bo_truyen --stop-pod > /root/run.log 2>&1 & # chạy full, tự push _state và tắt pod khi xong
tail -f /root/run.log
```

### Xem tool đang làm gì
Mở **Jupyter Lab** của pod → `root/AI_Video_Studio/projects/<du_an>/` (hoặc `workspace/video_studio_projects/<du_an>/` nếu gắn volume). Nháy đúp để xem ảnh, clip và nghe giọng đọc ngay trong trình duyệt:
- `work/ch0001/images/`: ảnh từng cảnh.
- `work/ch0001/motion/`: clip chuyển động và `speech_*.wav` (16 kHz).
- `work/ch0001/audio/chapter.wav` (hoặc `chapter_pilot_3.wav`): giọng đọc 48 kHz.
- `output/`: video hoàn chỉnh (`Chuong_0001.mp4` / `Chuong_0001_pilot.mp4`), storyboard, báo cáo.

Tiến độ: `bash run.sh status <du_an>` hoặc `tail -f /root/run.log`. Chi tiết: mục 6b trong [hướng dẫn](docs/HUONG_DAN_RUNPOD.md).

**Thêm chương:** kéo file `.txt` vào `projects/<du_an>/chapters/` (hoặc cấu hình `upload.chapters_folder` để tự kéo từ Drive). Lần chạy `run` sau tự làm các chương chưa xong.

### Lệnh thường dùng
```bash
bash run.sh status ten_bo_truyen                                       # tiến độ, số nhân vật/ảnh mẫu/khóa giọng/đạo cụ
bash run.sh run ten_bo_truyen --chapters 1 --max-scenes 3              # pilot 3 cảnh đầu -> Chuong_0001_pilot.mp4 (không .done)
bash run.sh run ten_bo_truyen --chapters 1-3                           # chỉ chạy chương 1-3
bash run.sh run ten_bo_truyen --voice-mode per_character               # bật đa giọng theo nhân vật (mặc định: single = chỉ Ngọc Huyền)
bash run.sh run ten_bo_truyen --tts-backend omnivoice                  # chuyển sang OmniVoice dự phòng
bash run.sh run ten_bo_truyen --no-state-sync                          # tắt pull/push _state với Drive (chạy offline)
bash run.sh run ten_bo_truyen --continuation --reanchor                # bật FLF2V / neo lại ảnh gốc cho motion
bash run.sh run ten_bo_truyen --finish                                 # ghép cả tập cuối chưa đủ chương
bash run.sh run ten_bo_truyen --force audio                            # làm lại một bước: direct,audio,images,motion,render,analyze,done
bash run.sh redo ten_bo_truyen --ch 3 --scene 12 --stage image         # vẽ lại 1 cảnh
bash run.sh voices                                                     # xem danh sách preset giọng thật của VieNeu-TTS
bash run.sh sync ten_bo_truyen pull [--chapters-folder input_chapters] # kéo _state (và chương nếu có) từ Drive về pod mới
bash run.sh sync ten_bo_truyen push                                    # đẩy _state hiện tại lên Drive
bash run.sh director-pack ten_bo_truyen --ch 1                         # xuất prompt pack tinh gọn (Slim Bible + state chương trước)
bash run.sh director-check ten_bo_truyen --ch 1                        # kiểm tra & thống kê Chuong_0001.director.json (tự lưu .state.json)
bash run.sh director-state ten_bo_truyen --ch 1                        # trích xuất riêng Chuong_0001.state.json từ kịch bản hợp lệ
bash run.sh director-batch ten_bo_truyen --ch 1-10 --upload --retries 1 --skip-existing  # chạy batch nhiều chương, mỗi chương 1 phiên agent mới
bash run.sh voice ten_bo_truyen giong_moi.wav                          # đổi giọng clone (chỉ dùng khi --tts-backend omnivoice)
bash run.sh drive ten_bo_truyen                                        # thử upload Drive
bash run.sh analyze ten_bo_truyen                                      # nhận diện lại thể loại
bash run.sh styles                                                     # danh sách thể loại / chủ đề / phong cách vẽ (donghua_3d, anime_cn...)
bash run.sh check                                                      # kiểm tra ổ container, Ollama, ComfyUI, VieNeu, model, GPU
```

## Kịch bản đạo diễn ngoài (agy — Schema v2, Slim Bible & Batch Runner)

Thay vì để Ollama `qwen2.5:14b` trên pod tự chia shot (dễ gán nhầm người nói, vẽ người lạ cho suy nghĩ nội tâm hoặc lặp khung hình), bạn có thể dùng **agy / Gemini** viết sẵn kịch bản đạo diễn chuẩn **Schema v2 (`schema_version: 2`, vẫn hỗ trợ đầy đủ v1)** vào `Chuong_XXXX.director.json` offline (xem chi tiết tại [docs/DIRECTOR_SCRIPT.md](docs/DIRECTOR_SCRIPT.md) và hướng dẫn agent tại [tools/agy_director_prompt.md](tools/agy_director_prompt.md)):

### Quy trình từng chương (thủ công)
1. **Xuất prompt pack tinh gọn** (Slim Bible chỉ lọc nhân vật/địa điểm/đạo cụ liên quan chương + trạng thái cuối chương trước `Chuong_{N-1}.state.json` + văn bản đã làm sạch + tóm lược Schema v2 + in ước lượng token `chars/3.5`):
   ```bash
   python studio.py director-pack <ten_du_an> --ch 1
   # Tạo ra: projects/<slug>/director/Chuong_0001.prompt.md
   ```
2. **Giao `agy` viết kịch bản Schema v2** theo [tools/agy_director_prompt.md](tools/agy_director_prompt.md) và `Chuong_0001.prompt.md`, lưu vào `projects/<slug>/director/Chuong_0001.director.json` (khuyến khích minified JSON).
3. **Kiểm tra hợp lệ & tự sinh state bàn giao** (`Chuong_XXXX.state.json` tự động lưu khi đạt `[OK]`; hoặc trích riêng bằng `director-state`):
   ```bash
   python studio.py director-check <ten_du_an> --ch 1
   python studio.py director-state <ten_du_an> --ch 1   # tùy chọn: tạo lại .state.json
   ```

### Chạy hàng loạt nhiều chương với `director-batch` (mỗi chương 1 phiên độc lập)

Để chạy 10 chương (hoặc hàng trăm chương) tự động trên máy cục bộ Windows/Linux mà không bị phình context, dùng `director-batch`. Với từng chương theo thứ tự tăng dần, lệnh tự động:
1. Tạo prompt pack (`director-pack`, tự nạp `Chuong_{N-1}.state.json` của chương trước);
2. Mở **phiên/tiến trình agent mới** chạy lệnh cấu hình tại `config/settings.yaml` (`director.agent_cmd`, mặc định `agy -p "{prompt}" --model gemini-4-neon-high --mode auto`) hoặc ghi đè bằng `--agent-cmd` (prompt dài tự truyền qua file tạm);
3. Kiểm tra bằng `director-check`; nếu lỗi sẽ gửi danh sách lỗi cho agent sửa trực tiếp file hiện có tối đa `--retries` lần;
4. Ghi `projects/<slug>/director/Chuong_XXXX.state.json` để bàn giao cho chương kế tiếp;
5. Nếu có `--upload`, tự chép `Chuong_XXXX.director.json` lên Google Drive `<Series>/input/` qua `DriveSync` (rclone hoặc mount);
6. Ghi 1 dòng thống kê (thời gian, kích thước file, token input/output ước lượng) vào `projects/<slug>/director/batch_log.csv`. Nếu một chương lỗi sau khi hết retry, batch dừng ngay để bạn xử lý rồi chạy tiếp với `--skip-existing`.

#### Ví dụ chạy 10 chương liên tiếp
```bash
# Chạy chương 1 đến 10, tự thử lại 1 lần khi lỗi, upload lên Drive <Series>/input/ và bỏ qua chương đã xong:
python studio.py director-batch ke_duyen --ch 1-10 --upload --retries 1 --skip-existing

# Nếu dừng ở chương 6, sau khi sửa xong chỉ cần chạy lại đúng lệnh trên (chương 1–5 tự bỏ qua):
python studio.py director-batch ke_duyen --ch 1-10 --upload --retries 1 --skip-existing

# Tùy chỉnh lệnh agent riêng (hỗ trợ các biến {prompt}, {pack_file}, {output_file}, {rules_file}, {prompt_file}, {chapter}):
python studio.py director-batch ke_duyen --ch 1-10 --agent-cmd 'agy -p "{prompt}" --model gemini-4-neon-high --mode auto'
```

#### Công thức ước lượng token & chi phí (v1 vs v2)

Hệ thống ước lượng token từ số ký tự UTF-8 tiếng Việt/Anh trộn theo công thức chuẩn:
```text
input_tokens_est  ≈ input_chars  / 3.5
output_tokens_est ≈ output_chars / 3.5

Chi phí mỗi chương ($) = (input_tokens_est / 1_000_000) * giá_input_1M
                       + (output_tokens_est / 1_000_000) * giá_output_1M

Chi phí N chương ($)   = N * Chi phí mỗi chương  (vd: N = 10 hoặc N = 1000)
```

| Chỉ số ước lượng / chương | Schema v1 (full Bible + `image_prompt_en`) | Schema v2 + Slim Bible + minified JSON | Mức tiết kiệm |
|---|---|---|---|
| Output JSON / chương | ~440,000 ký tự (~125,000 output tokens) | ~240,000–285,000 ký tự (~69,000–81,000 output tokens) | **~35–45% output tokens** |
| Story Bible trong pack (50+ nhân vật) | ~45,000+ ký tự (~13,000+ input tokens) | ~2,500–5,000 ký tự (~700–1,400 input tokens) | **~90% Bible input tokens** |
| Bàn giao liên chương (`state.json`) | Không có / tóm tắt thủ công | ~3,500–6,000 ký tự (~1,000–1,700 input tokens) | Giữ trọn liên tục trang phục/vị trí/bối cảnh |

> Thực tế sau mỗi batch, mở `projects/<slug>/director/batch_log.csv` để xem chính xác `input_tokens_est` và `output_tokens_est` từng chương rồi nhân với đơn giá model bạn dùng.

### Đưa lên RunPod / Colab
4. **Đặt file kịch bản** vào một trong hai nơi:
   - `projects/<slug>/director/Chuong_0001.director.json` *(ưu tiên)*, **hoặc**
   - Thư mục `input/` của bộ truyện trên Google Drive (ngay cạnh `Chuong_0001.txt` — `pull_chapters` tự động kéo cả `*.director.json`, hoặc đẩy tự động bằng `director-batch --upload`).
5. **Chạy trên RunPod / Colab như bình thường:**
   ```bash
   bash run.sh run <ten_du_an> --chapters 1              # hoặc thêm --max-scenes 3 để chạy pilot
   ```
   Khi thấy kịch bản hợp lệ (cả v1 lẫn v2), pipeline tự bỏ qua Ollama, ghi log `[Đạo diễn] Dùng kịch bản đạo diễn ngoài: <file>`, giữ nguyên đường ống `compile()` (style `donghua_3d`, refs casting, negative, giữ nam tính), lấy thời lượng shot theo audio TTS thực tế và tự cập nhật cache khi file kịch bản thay đổi. Nếu kịch bản lỗi, pipeline báo lỗi chi tiết và lùi về Ollama (đặt `director.external_required: true` trong `config/settings.yaml` nếu muốn bắt buộc dùng kịch bản ngoài).

## Cấu trúc thư mục

### Mã nguồn (trên GitHub)
```
AI_Video_Studio/
├── studio.py                 CLI: new, voice, run, redo, analyze, status, styles, check, drive
├── run.sh                    Chạy studio.py bằng đúng Python của pod (kiểm tra Ollama/ComfyUI đang chạy)
├── setup.sh                  Gọi pod/setup_pod.sh; AUTO_RUN=1 PROJECT=<du_an> thì cài xong tự chạy
├── requirements.txt          Thư viện Python của tool (requests, numpy, soundfile, Pillow, PyYAML...)
├── README.md                 File này
├── .gitignore                Không đưa lên git: rclone.conf, *.conf, projects/, file nhạc/font tự thêm
├── .gitattributes            Giữ xuống dòng kiểu Linux (LF) cho script chạy trên pod
│
├── pod/
│   ├── bootstrap.sh          MỘT LỆNH cho pod mới / vừa Start: clone hoặc cập nhật code vào /root, chạy setup
│   ├── setup_pod.sh          Cài gói hệ thống, venv, Ollama, ComfyUI, sageattention; hỗ trợ INSTALL_PROFILE=minimal
│   └── start_services.sh     Khởi động Ollama + ComfyUI (tự bật SageAttention/FP8 khi GPU >= 8.9), dùng chung RunPod & Colab
│
├── colab/
│   └── AI_Video_Studio_Colab.ipynb   Notebook Google Colab Pro (7 bước, Drive mount, checkpoint/resume)
│
├── config/
│   ├── settings.yaml         Cấu hình chung: LLM, TTS, ASR, ảnh, QA, casting, chuyển động (auto/14B/5B/S2V),
│   │                         dựng phim, phụ đề, nhạc nền, số chương/tập, Google Drive
│   ├── art_styles.yaml       Phong cách vẽ: 3d_donghua, cinematic_realistic, anime_cn, ink_painting
│   ├── styles/               Preset thể loại (thế giới, thời đại, trang phục, đồ vật, luật đạo diễn, negative)
│   │   ├── _base.yaml        Phần chung mọi thể loại kế thừa (khung hình, negative, số người)
│   │   └── tien_hiep.yaml, huyen_huyen.yaml, lich_su_co_dai.yaml, do_thi_tq_1980s/1990s/2000s/2010s.yaml,
│   │       do_thi_hien_dai.yaml, mat_the.yaml, linh_di.yaml, khoa_huyen.yaml
│   └── themes/               Chủ đề cộng thêm vào thể loại: kinh_doanh.yaml, quan_truong.yaml, dau_tri.yaml
│
├── workflows/                Workflow ComfyUI dạng template {{placeholder}}
│   ├── qwen_image.json       Qwen-Image + LoRA Lightning (dự phòng)
│   └── qwen_image_edit.json  Qwen-Image-Edit 2509: vẽ mọi cảnh, giữ mặt nhân vật từ ảnh mẫu
│
├── core/
│   ├── pipeline.py           Điều phối toàn bộ: phân tích -> đạo diễn -> giọng -> ảnh -> chuyển động -> dựng
│   │                         -> ghép tập -> upload -> .done. Cache từng bước, giải phóng VRAM giữa các bước
│   ├── project.py            Cấu trúc thư mục dự án, series.yaml, overrides, trạng thái chương, .done
│   ├── series_analyzer.py    Đọc 3 chương đầu, chọn thể loại / chủ đề / thời đại / phong cách vẽ
│   ├── style.py              Nạp preset thể loại + chủ đề, đổi thời đại theo chương
│   ├── scene_director.py     Story Bible, chia cảnh, LLM đạo diễn (sự kiện, đồ vật, nhịp hành động,
│   │                         người nói), ghép prompt ảnh / chuyển động / nhép miệng
│   ├── character_registry.py Nhân vật: tên, bí danh, ngoại hình cố định, trang phục theo chương, ảnh mẫu
│   ├── location_registry.py  Địa điểm và mô tả cố định
│   ├── ollama_client.py      Gọi LLM / model thị giác (Ollama), trả JSON, giải phóng VRAM
│   ├── text_processor.py     Làm sạch chương, chia đoạn đọc, đánh dấu thoại, nhịp nghỉ theo dấu câu
│   ├── vi_normalizer.py      Chuẩn hóa tiếng Việt cho TTS: số, %, đơn vị, Lv, 【】, từ mượn (hack, game...)
│   ├── tts_engine.py         OmniVoice clone giọng
│   ├── asr_checker.py        PhoWhisper nghe lại, tính tỷ lệ sai để đọc lại đoạn vấp
│   ├── audio_builder.py      Sinh giọng từng đoạn, cache, ghép audio chương + timeline thời gian
│   ├── audio_utils.py        Đọc/ghi wav, cắt lặng, fade, resample (numpy)
│   ├── comfy_client.py       Gọi ComfyUI, điền template, kiểm tra thiếu model, chọn workflow ảnh,
│   │                         tự bỏ LoRA thiếu
│   ├── image_qa.py           Model thị giác chấm ảnh: số người, sai thời đại, dị dạng, chữ
│   ├── hardware.py           Phát hiện GPU/VRAM/RAM của pod để tự chọn model chuyển động
│   ├── motion_client.py      Wan 2.2 14B/5B I2V (nối clip từ khung cuối), Wan 2.2 S2V nhép miệng
│   ├── video_renderer.py     FFmpeg: clip/Ken Burns, crossfade, phụ đề, watermark, nhạc nền, chuẩn âm lượng
│   ├── subtitle.py           Phụ đề ASS 2 dòng theo timeline
│   ├── storyboard.py         Bảng ảnh các cảnh, thumbnail, báo cáo .md mỗi chương
│   ├── drive_sync.py         Upload rclone theo ID thư mục Drive, mỗi bộ truyện một thư mục con
│   └── utils.py              Log, fingerprint cache, đọc/ghi json-yaml, font
│
├── assets/
│   ├── voices/default.wav    Giọng mẫu mặc định (clone_voice_clean) + default.txt: lời đúng từng chữ
│   ├── bgm/                  Nhạc nền tự thêm: assets/bgm/<mood>/*.mp3 (không đưa lên git)
│   └── fonts/                Font phụ đề tự thêm (không đưa lên git)
│
├── docs/HUONG_DAN_RUNPOD.md  Hướng dẫn RunPod: GPU, tài khoản mới, Stop/Start, đo hiệu năng, sự cố
├── docs/HUONG_DAN_COLAB.md   Hướng dẫn Google Colab Pro: chọn GPU, chi phí CU/chương, giữ tab mở, resume checkpoint
└── tests/                    Test chạy không cần GPU: python -m unittest discover -s tests -t .
    ├── test_text_audio.py    Chuẩn hóa tiếng Việt, chia đoạn, audio, phụ đề
    ├── test_director_comfy.py Đạo diễn, ghép prompt, workflow ComfyUI, graph Wan/S2V, tự chọn model
    └── test_e2e.py           Chạy trọn pipeline với model giả lập + FFmpeg thật (đồng bộ hình-tiếng, cache, .done)
```

### Trên pod
```
/root/AI_Video_Studio/                 Code (mất khi Stop pod, bootstrap tự clone lại)
│   └── projects -> /workspace/video_studio_projects   (liên kết để dữ liệu nằm trên volume)
/opt/ai-video-studio-runtime/          Ổ container nhanh (mất khi Stop): venv Python, ComfyUI, Ollama,
                                       bản chép model hay dùng (models/comfyui/), cache TTS
/workspace/                            Volume (giữ nguyên khi Stop)
├── rclone.conf                        Kết nối Google Drive (bạn tự đặt vào)
├── setup.log, bootstrap.out           Log cài đặt lần gần nhất
├── ai-video-studio-runtime/
│   ├── models/comfyui/                Toàn bộ model ảnh/video (~130 GB): diffusion_models, text_encoders,
│   │                                  vae, loras, audio_encoders, checkpoints
│   ├── models/ollama-cache.tar        Bản nén model Ollama (LLM + model thị giác)
│   ├── cache/huggingface-cache.tar    Bản nén model giọng (OmniVoice, PhoWhisper)
│   ├── config/extra_model_paths.yaml  ComfyUI đọc model từ đâu
│   ├── env.sh                         Biến môi trường cho run.sh
│   └── logs/                          comfyui.log, ollama.log
└── video_studio_projects/<du_an>/     Dữ liệu từng bộ truyện (xem dưới)
```

### Một dự án (bộ truyện): `projects/<du_an>/`
```
chapters/Chuong_0001.txt ...     Chương đầu vào (UTF-8, tên có số chương)
series.yaml                      Hồ sơ truyện: title, drive_folder, thể loại, chủ đề, thời đại theo chương,
                                 phong cách vẽ, giọng đọc, watermark, số chương/tập (tool tự điền lần đầu)
overrides.yaml                   Sửa tay từng cảnh: nhân vật, bối cảnh, prompt, bật/tắt chuyển động
voice/voice.wav, voice.txt       Giọng clone riêng của bộ truyện (nếu tạo bằng --voice)
bible/characters.json            Nhân vật: ngoại hình cố định, trang phục theo chương, ảnh mẫu (sửa được)
bible/locations.json             Địa điểm và mô tả
bible/glossary.json              Cách đọc riêng cho TTS, ví dụ {"Lv": "cấp"}
refs/<nhan_vat>/ref.png          Ảnh mẫu khuôn mặt (candidate_*.png là các ảnh casting)
work/_cache/                     Cache giọng đọc từng đoạn (đổi chương không phải đọc lại đoạn trùng)
work/episodes.json               Tập đã ghép / đã upload
work/ch0001/
├── state.json                   Trạng thái và fingerprint từng ảnh / clip (để chạy tiếp, không làm lại)
├── scenes.json, prompts.json    Kết quả đạo diễn và prompt từng cảnh
├── audio/chapter.wav, timeline.json   Giọng đọc cả chương và mốc thời gian từng đoạn
├── images/scene_0001.png ...    Ảnh từng cảnh
├── motion/scene_0001.mp4 ...    Clip chuyển động; speech_*.wav là audio thoại cho nhép miệng
├── render/                      Đoạn video trung gian, phụ đề subs.ass
└── .done                        Đã lên Drive: thư mục images/motion/audio/render đã bị xóa, lần sau bỏ qua
output/
├── chapters/Chuong_0001.mp4     Video từng chương
├── episodes/<du_an>_Tap001_Chuong0001-0010.mp4   Video tập (xóa sau khi upload)
├── storyboards/Chuong_0001.jpg  Bảng ảnh các cảnh để duyệt nhanh
├── thumbnails/Chuong_0001.jpg   Ảnh bìa
└── reports/Chuong_0001.md       Báo cáo: đoạn đọc có thể sai, ảnh không đạt QA
logs/studio.log, upload.log      Log chạy và log upload
```

## Tự nâng chất lượng theo cấu hình pod

Mỗi lần chạy, tool đo VRAM/RAM của pod và áp **mức chất lượng cao nhất** pod đáp ứng (`settings.yaml > quality`). Setup tự tải thêm model cho mức đó, vẫn giữ bản mặc định làm dự phòng. Nếu model của mức cao chưa tải được, tool tự dùng lại bản mặc định.

| Mức | Điều kiện | Ví dụ máy | Thay đổi |
|---|---|---|---|
| thường | mọi pod | A40, RTX PRO 4500 (SE), RTX 4090 | Video 480p→1080p, LLM đạo diễn 14B |
| cao | VRAM ≥ 44 GB, RAM ≥ 60 GB | L40S, RTX 6000 Ada | Video **720p**, nhép miệng 576p, **LLM 32B** (tải thêm ~20 GB) |
| tối đa | VRAM ≥ 80 GB, RAM ≥ 120 GB | RTX PRO 6000, H100/A100 80 GB | Video 720p, nhép miệng 720p, **LLM 72B + VLM 32B** (tải thêm ~70 GB), QA chặt hơn |

Model chuyển động cũng tự chọn theo pod (`motion.model: auto`):
- VRAM ≥ 24 GB và RAM ≥ 40 GB: Wan 14B + nhép miệng.
- Yếu hơn: Wan 5B, không nhép miệng.

Muốn cố định cấu hình thì đặt `quality.auto: false`. Các ngưỡng và giá trị đều sửa được trong `settings.yaml`.

## Tùy chỉnh thường gặp

- **Giọng đọc:** mặc định dùng **VieNeu-TTS v3 Turbo** chế độ **`single`** — **1 giọng duy nhất Ngọc Huyền** cho toàn bộ bộ truyện (cả dẫn truyện lẫn thoại, kể cả khi `characters.json` cũ có `voice_id`). Nếu muốn đa giọng theo nhân vật, thêm `--voice-mode per_character` (hoặc `voice.mode: per_character` + `voice.overrides` trong `series.yaml`). Dùng OmniVoice dự phòng bằng `--tts-backend omnivoice`.
- **Phong cách vẽ:** bộ truyện mới mặc định `donghua_3d` (donghua tiên hiệp 3D). Có thể đổi `art_style` trong `series.yaml` sang `anime_cn`, `3d_donghua`, `cinematic_realistic`, hoặc `ink_painting`.
- **Nhạc nền:** chép mp3 vào `assets/bgm/<mood>/`. Các mood theo thể loại: `epic_chinese`, `nostalgic`, `modern_drama`, `guzheng_drama`, `dark_tension`, `horror`, `electronic_epic`.
- **Nhân vật / đạo cụ vẽ sai:** sửa `bible/characters.json`, `bible/props.json` hoặc thay ảnh trong `refs/`, rồi chạy lại (hoặc `sync <du_an> push`). Tool chỉ làm lại phần bị ảnh hưởng.
- **Chi phí chuyển động:** trong `settings.yaml > motion`:
  - `coverage: ratio` + `ratio: 0.3`: chỉ một phần cảnh có chuyển động.
  - `lipsync: false`: tắt nhép miệng.
  - `model: wan22_5b`: dùng model nhẹ.

Chạy test (không cần GPU): `python -m pytest -q tests`
