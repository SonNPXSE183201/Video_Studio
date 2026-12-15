# Kịch bản Đạo diễn Ngoài (`Chuong_XXXX.director.json`) — Schema v1

Tài liệu này quy định chuẩn JSON **phiên bản 1 (`schema_version: 1`)** để một LLM đạo diễn bên ngoài (ví dụ **agy / Gemini**) biên tập kịch bản hình ảnh & phân cảnh cấp shot cho từng chương truyện offline. Khi pipeline trên GPU (RunPod / Colab) tìm thấy file `Chuong_XXXX.director.json` hợp lệ, hệ thống sẽ **bỏ qua hoàn toàn bước đạo diễn bằng Ollama** và dùng thẳng kịch bản này, đồng thời vẫn giữ nguyên toàn bộ đường ống biên dịch prompt (`SceneDirector.compile()`), Story Bible, ảnh tham chiếu casting, negative chống trùng mặt / giữ nam tính, thời lượng shot theo audio TTS thực tế và chế độ pilot `--max-scenes`.

---

## 1. Vị trí đặt file & thứ tự tìm kiếm

Khi xử lý chương `N` (ví dụ chương 1 → `Chuong_0001.director.json`), pipeline tìm kịch bản theo thứ tự ưu tiên sau:

1. `projects/<slug>/director/Chuong_XXXX.director.json` *(ưu tiên cao nhất — thư mục đạo diễn của dự án)*
2. Thư mục chứa file chương đầu vào (`projects/<slug>/chapters/`):
   - `<tên_file_chương>.director.json` (cùng stem với file `.txt`, ví dụ `Chuong_0001.txt` → `Chuong_0001.director.json`)
   - `Chuong_XXXX.director.json` trong `projects/<slug>/chapters/`

> **Google Drive (`input/`):** `DriveSync.pull_chapters()` tự động kéo cả `*.txt` và `*.director.json` từ thư mục đầu vào trên Drive về `projects/<slug>/chapters/`. Do đó bạn có thể đặt `Chuong_0001.director.json` ngay cạnh `Chuong_0001.txt` trong thư mục `input/` trên Drive hoặc đặt cục bộ trong `projects/<slug>/director/`.

### Hành vi khi hợp lệ / không hợp lệ
- **Hợp lệ:** Pipeline bỏ qua Ollama, ghi log `[Đạo diễn] Dùng kịch bản đạo diễn ngoài: <file>`, ánh xạ từng shot sang TTS chunks để lấy thời lượng thực tế.
- **Không hợp lệ:** Pipeline ghi toàn bộ lỗi chi tiết bằng tiếng Việt và tự lùi về đạo diễn Ollama, **trừ khi** cấu hình `director.external_required: true` trong `config/settings.yaml` (khi đó pipeline dừng và báo lỗi).
- **Fingerprint cache:** Fingerprint bước đạo diễn bao gồm hash nội dung file `.director.json`. Chỉ cần sửa kịch bản và chạy lại, pipeline tự phát hiện thay đổi và cập nhật lại cảnh/prompt/ảnh tương ứng.

---

## 2. Cấu trúc JSON Schema (Version 1)

### 2.1. Cấp chương (Root Object)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `schema_version` | `int` | Có | Bắt buộc bằng `1`. |
| `chapter` | `int` | Có | Số thứ tự chương (`>= 1`), phải khớp số chương đang xử lý. |
| `title` | `string` | Có | Tiêu đề chương (ví dụ `"Chương 1: Khởi đầu"`). |
| `summary_vi` | `string` | Có | Tóm tắt nội dung chương bằng tiếng Việt (2–5 câu). |
| `characters_present` | `string[]` | Có | Danh sách **ID nhân vật trong `bible/characters.json`** xuất hiện hoặc có lời thoại/suy nghĩ trong chương. |
| `location_ids` | `string[]` | Có | Danh sách **ID địa điểm trong `bible/locations.json`** xuất hiện trong chương. |
| `outfit_by_character` | `object` | Có | Map `{ "<char_id>": "<outfit_id_hoặc_mô_tả_tiếng_Anh>" }`. Mỗi giá trị có thể là `outfit_id` trong `outfit_states` / khóa trong `trang_phuc_theo_giai_doan` của `characters.json`, **hoặc** chuỗi mô tả trang phục cụ thể bằng tiếng Anh. |
| `props_present` | `string[]` | Không | Danh sách **ID đạo cụ trong `bible/props.json`** xuất hiện trong chương (nếu có). |
| `scenes` | `Scene[]` | Có | Danh sách các cảnh (`>= 1` cảnh). |

### 2.2. Cấp cảnh (`Scene`)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `scene_index` | `int` | Có | Số thứ tự cảnh, đánh số liên tục `1, 2, ..., N`. |
| `text` | `string` | Có | **Đoạn văn bản gốc nguyên văn** thuộc chương đã làm sạch. Ghép liên tiếp `text` của tất cả các cảnh phải **khớp chính xác 100%** văn bản chương đã làm sạch (bỏ qua chuẩn hóa khoảng trắng), đảm bảo TTS đọc đủ trọn vẹn cả chương. |
| `location_id` | `string` | Không | ID địa điểm mặc định của cảnh (nếu khai báo, phải có trong `bible/locations.json`). |
| `summary_vi` | `string` | Không | Tóm tắt ngắn của cảnh (tiếng Việt). |
| `shots` | `Shot[]` | Có | Danh sách `1..n` shot thuộc cảnh này. |

### 2.3. Cấp shot (`Shot`)

Mỗi shot trong `scene.shots` bao phủ một **đoạn con liên tiếp nguyên văn** (`text`) của `scene.text`. Ghép liên tiếp `text` của mọi shot trong một cảnh phải **khớp chính xác 100%** với `scene.text` (bỏ qua chuẩn hóa khoảng trắng).

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `shot_index` | `int` | Không | Số thứ tự shot trong cảnh (1..k) hoặc toàn chương; loader tự đánh số chuẩn khi biên dịch. |
| `text` | `string` | Có | Đoạn văn bản nguyên văn (sub-span liên tiếp của `scene.text`) mà shot này minh họa và gắn với audio TTS. Phải có ít nhất một từ đọc được. |
| `kind` | `enum` | Có | Một trong 5 giá trị: `"narration"`, `"dialogue"`, `"inner_thought"`, `"system_voice"`, `"action"`. |
| `speaker_id` | `string` | Có | ID nhân vật trong `bible/characters.json`, hoặc `"narrator"`, hoặc `"system"`. Xem quy tắc gán ở mục 3. |
| `visible_character_ids` | `string[]` | Có | Danh sách ID nhân vật xuất hiện trên hình (từ `characters.json`), **tối đa 2 nhân vật**, không trùng lặp. Dùng `[]` khi không có nhân vật. |
| `population_mode` | `enum` | Có | Một trong 3 giá trị: `"none"` (`0` nhân vật), `"single"` (`1` nhân vật), `"pair"` (`2` nhân vật). Phải khớp chính xác với độ dài `visible_character_ids`. |
| `positions_en` | `string` | Có | Vị trí trái/phải và hướng cơ thể trong khung hình bằng tiếng Anh (ví dụ `"Han Lap on the left facing right, Truong Thiet on the right facing left"`). Để `""` khi `population_mode == "none"`. |
| `eyeline_en` | `string` | Có | Hướng nhìn / ánh mắt bằng tiếng Anh (ví dụ `"looking intently off-camera right toward Truong Thiet"`). Để `""` khi `population_mode == "none"`. |
| `outfits_en` | `object` | Có | Map `{ "<char_id>": "<outfit_id_hoặc_mô_tả_tiếng_Anh>" }` cho **từng nhân vật trong `visible_character_ids`**. Để `{}` khi `population_mode == "none"`. |
| `props_en` | `string \| PropItem[]` | Có | Đạo cụ xuất hiện kèm **trạng thái cụ thể** bằng tiếng Anh. Có thể viết dạng chuỗi (ví dụ `"carved bamboo fishing rod gripped tightly in right hand, silk line taut in water"`, hoặc `""` nếu không có) **hoặc** mảng object `[{"prop_id": "id_tuy_chon", "name_en": "...", "state_en": "..."}]` (hoặc `[]`). Nếu có `prop_id`, ID đó phải tồn tại trong `bible/props.json`. |
| `location_id` | `string` | Có | ID địa điểm trong `bible/locations.json`. |
| `location_state_en` | `string` | Có | Trạng thái tức thời của bối cảnh bằng tiếng Anh: **thời điểm trong ngày, thời tiết, ánh sáng** (ví dụ `"dusk, thin lakeside mist drifting over dark water, warm orange lantern glow"`). |
| `shot_type` | `enum` | Có | Một trong 8 giá trị: `"wide_shot"`, `"medium_shot"`, `"close_up"`, `"over_shoulder"`, `"insert"`, `"low_angle"`, `"high_angle"`, `"profile"`. |
| `camera_motion_en` | `string` | Có | Chuyển động máy quay cụ thể bằng tiếng Anh (ví dụ `"slow cinematic push-in toward his face"`, `"smooth lateral tracking pan left to right"`). |
| `action_start_en` | `string` | Có | Tư thế / hành động vật lý cụ thể ở **đầu shot** bằng tiếng Anh. |
| `action_end_en` | `string` | Có | Tư thế / hành động vật lý cụ thể ở **cuối shot** bằng tiếng Anh (khác trạng thái đầu để tạo diễn tiến động). |
| `expression_en` | `string` | Có | Biểu cảm khuôn mặt cụ thể bằng tiếng Anh (ví dụ `"narrowed calculating eyes, slight smirk, firm set jaw"`). Để `""` khi `population_mode == "none"`. |
| `image_prompt_en` | `string` | Có | Mô tả đầy đủ bố cục khung hình keyframe bằng tiếng Anh cụ thể, trực quan (không nhồi buzzword chất lượng kiểu `8k, masterpiece` vì `compile()` tự ghép style `donghua_3d` và Bible). |
| `motion_prompt_en` | `string` | Có | Mô tả chuyển động giàu năng lượng, cụ thể cho Wan 2.2 (chuyển động tay/cơ thể, vạt áo/tóc bay theo quán tính, môi trường, ánh sáng). **Cấm** viết kiểu lười như `"subtle breathing, hair moving"`. |
| `lipsync` | `bool` | Có | `true` **CHỈ KHI** nhân vật đang nói thành tiếng trên màn hình (`kind == "dialogue"`, `speaker_id` xuất hiện một mình trong khung hình `population_mode == "single"`). Mọi trường hợp khác bắt buộc `false`. |
| `continuity_note` | `string` | Có | Ghi chú liên tục từ shot trước (giữ địa điểm, ánh sáng, trang phục, đạo cụ, hướng nhìn). Có thể để `""` ở shot đầu tiên. |
| `motion` | `enum` | Không | Tùy chọn: `"wan"` (ép dùng Wan 2.2) hoặc `"still"` (ép dùng Ken Burns tĩnh). Bỏ qua nếu để pipeline tự quyết theo `settings.yaml`. |
| `outfit_changed` | `bool` | Không | Tùy chọn: đặt `true` nếu trong chính shot này truyện mô tả nhân vật thay đổi trang phục. |
| `time_of_day` | `enum` | Không | Tùy chọn: `"day" \| "night" \| "dawn" \| "dusk" \| "indoor"`. Nếu bỏ qua, hệ thống tự suy ra từ `location_state_en`. |

---

## 3. Các quy tắc đạo diễn bắt buộc

Validator (`core/director_script.py`) và lệnh `studio.py director-check` sẽ kiểm tra nghiêm ngặt các quy tắc sau:

1. **Toàn vẹn văn bản chương (Exact Span Coverage):**
   - Tất cả `scene.text` ghép lại phải khớp chính xác văn bản chương sau khi làm sạch theo `core/text_processor.clean_paragraphs` (bỏ qua chuẩn hóa khoảng trắng).
   - Trong mỗi cảnh, tất cả `shot.text` ghép lại phải khớp chính xác `scene.text` (bỏ qua chuẩn hóa khoảng trắng).
   - Không được cắt bớt, thêm lời, tóm tắt hay đảo thứ tự câu trong trường `text`.

2. **Toàn vẹn ID Story Bible:**
   - Mọi ID nhân vật trong `characters_present`, `outfit_by_character`, `visible_character_ids`, `outfits_en`, `speaker_id` (khi không phải `"narrator"` / `"system"`) đều phải tồn tại trong `bible/characters.json`.
   - Mọi `location_id` trong `location_ids`, `scene.location_id`, `shot.location_id` đều phải tồn tại trong `bible/locations.json`.
   - Mọi `prop_id` (nếu khai báo trong `props_present` hoặc `props_en`) phải tồn tại trong `bible/props.json`.

3. **Suy nghĩ nội tâm (`inner_thought`) & Giọng hệ thống (`system_voice`) — KHÔNG BAO GIỜ vẽ người lạ:**
   - `inner_thought`:
     - `speaker_id` **bắt buộc** là ID của nhân vật đang suy nghĩ.
     - `lipsync` **bắt buộc `false`** (suy nghĩ trong đầu không mấp máy miệng).
     - `visible_character_ids` chỉ được là `[]` (cảnh chèn / insert / hiệu ứng môi trường, `population_mode: "none"`) **hoặc** có mặt chính nhân vật `speaker_id` đang suy nghĩ. **Tuyệt đối không vẽ một người lạ hoặc nhân vật khác không phải người đang nghĩ.**
   - `system_voice`:
     - `speaker_id` **bắt buộc** là `"system"`.
     - `lipsync` **bắt buộc `false`**.
     - `visible_character_ids` chỉ được là `[]` (hiệu ứng linh khí / vật thể / cảnh quan — không vẽ giao diện game/hologram trong tiên hiệp) **hoặc** nhân vật chủ thể (ký chủ) có trong `characters_present` đang lắng nghe. Không vẽ người lạ.

4. **Lời thoại (`dialogue`) — Luôn hiển thị người nói:**
   - `speaker_id` **bắt buộc** là ID nhân vật thật trong `characters.json` (không phải `"narrator"` hay `"system"`).
   - `speaker_id` **bắt buộc** nằm trong `visible_character_ids`.
   - Nếu `lipsync: true`: `population_mode` bắt buộc là `"single"` và `visible_character_ids == [speaker_id]` để Wan 2.2 S2V nhép miệng chính xác đúng người nói. Nếu muốn quay 2 người (`population_mode: "pair"`) hoặc quay từ sau vai không rõ miệng, đặt `lipsync: false`.

5. **Luân phiên cỡ cảnh / góc máy (Chống đơn điệu):**
   - **Không bao giờ để 3 shot liên tiếp dùng cùng một `shot_type`** xuyên suốt cả chương.
   - Chủ động luân phiên `wide_shot` → `medium_shot` → `close_up` → `over_shoulder` → `insert` → `low_angle` / `high_angle` / `profile` theo nhịp kể chuyện.

6. **Đồng nhất trang phục:**
   - Giữ nguyên trang phục trong `outfit_by_character` (và Bible) cho từng nhân vật xuyên suốt cả chương, **trừ khi** văn bản chương nói rõ nhân vật thay đồ / khoác áo mới (khi đó đánh dấu `"outfit_changed": true`).

7. **Tuổi ngoại hình & giới tính (đặc biệt cho Tiên hiệp / Donghua 3D):**
   - **Tuổi ngoại hình:** Tu sĩ giữ vẻ ngoài trẻ trung **20–28 tuổi** dù đã sống hàng trăm hay hàng nghìn năm; không mô tả tóc bạc, nếp nhăn, râu dài hay dáng vẻ trung niên/lão giả trừ khi truyện **nói rõ người đó trông già**.
   - **Nhân vật nam:** Phải mô tả nam tính rõ ràng (góc hàm vuông sắc nét, chân mày thẳng dày, vai rộng, ngực phẳng, búi tóc nam / quan miện, không trang điểm, không son môi, không khuyên tai rủ).

---

## 4. Ví dụ đầy đủ một kịch bản hợp lệ

```json
{
  "schema_version": 1,
  "chapter": 1,
  "title": "Chương 1: Khởi đầu bên hồ",
  "summary_vi": "Kế Duyên đi dạo bên hồ Tằng Đầu Thị lúc hoàng hôn, gặp Hoàng lão đầu và trò chuyện ngắn trước khi tự suy ngẫm về cơ duyên tu tiên.",
  "characters_present": ["keduyen", "hoanglaodau"],
  "location_ids": ["tangdauthi"],
  "outfit_by_character": {
    "keduyen": "simple weathered grey-blue linen cultivator hanfu robe with wide sleeves and dark waist sash",
    "hoanglaodau": "worn brown coarse hemp jacket and cloth trousers with straw sandals"
  },
  "scenes": [
    {
      "scene_index": 1,
      "location_id": "tangdauthi",
      "text": "Chương 1: Khởi đầu bên hồ\nHoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
      "shots": [
        {
          "shot_index": 1,
          "text": "Chương 1: Khởi đầu bên hồ\nHoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi.",
          "kind": "narration",
          "speaker_id": "narrator",
          "visible_character_ids": [],
          "population_mode": "none",
          "positions_en": "",
          "eyeline_en": "",
          "outfits_en": {},
          "props_en": [],
          "location_id": "tangdauthi",
          "location_state_en": "dusk, thin mist gliding over calm lake water, warm amber sunset reflection and glowing timber eaves",
          "shot_type": "wide_shot",
          "camera_motion_en": "slow sweeping crane pan across the misty lakeside market town",
          "action_start_en": "golden twilight mist lingers low over the glassy lake surface",
          "action_end_en": "a gentle breeze sends ripples across the water as lakeside lanterns flicker brighter",
          "expression_en": "",
          "image_prompt_en": "Sweeping establishing view of ancient lakeside market town Tang Dau Thi at dusk, timber-framed tiled roofs along a stone embankment, warm paper lanterns lighting up against amber twilight reflections on misty lake water",
          "motion_prompt_en": "Wisps of silver mist drift steadily across the lake, surface ripples shimmer with orange lantern reflections, lakeside reed stalks sway in the evening breeze",
          "lipsync": false,
          "continuity_note": "Opening establishing shot of Tang Dau Thi at dusk",
          "motion": "still"
        },
        {
          "shot_index": 2,
          "text": "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
          "kind": "action",
          "speaker_id": "narrator",
          "visible_character_ids": ["keduyen"],
          "population_mode": "single",
          "positions_en": "Ke Duyen center-left walking toward the right along the stone embankment",
          "eyeline_en": "gazing calmly forward along the misty shoreline",
          "outfits_en": {
            "keduyen": "simple weathered grey-blue linen cultivator hanfu robe with wide sleeves and dark waist sash"
          },
          "props_en": [
            {
              "prop_id": "cancautruc",
              "name_en": "weathered bamboo fishing rod",
              "state_en": "rested casually over his right shoulder with silk line swaying lightly"
            }
          ],
          "location_id": "tangdauthi",
          "location_state_en": "dusk, thin lakeside mist, warm orange lantern glow along stone embankment",
          "shot_type": "medium_shot",
          "camera_motion_en": "smooth lateral tracking shot moving alongside him",
          "action_start_en": "steps forward onto a mossy flagstone with the bamboo rod balanced on his right shoulder",
          "action_end_en": "swings his left sleeve smoothly as he shifts his grip on the rod handle and turns toward the lake",
          "expression_en": "serene poised smile, relaxed clear eyes, composed masculine features",
          "image_prompt_en": "Young masculine cultivator Ke Duyen in his early 20s walking unhurriedly along the stone lakeside embankment of Tang Dau Thi at dusk, resting a weathered bamboo fishing rod over his right shoulder, lantern light catching the edges of his grey-blue robes",
          "motion_prompt_en": "He strides steadily along the flagstones, wide linen sleeves trailing dynamically behind each step, bamboo rod bouncing gently on his shoulder while mist curls around his boots",
          "lipsync": false,
          "continuity_note": "Same Tang Dau Thi lakeside at dusk, carrying lantern glow from shot 1",
          "motion": "wan"
        }
      ]
    },
    {
      "scene_index": 2,
      "location_id": "tangdauthi",
      "text": "“Kế tiên sinh hôm nay câu được gì không?”\nKế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
      "shots": [
        {
          "shot_index": 1,
          "text": "“Kế tiên sinh hôm nay câu được gì không?”",
          "kind": "dialogue",
          "speaker_id": "hoanglaodau",
          "visible_character_ids": ["hoanglaodau"],
          "population_mode": "single",
          "positions_en": "Hoang Lao Dau centered facing slightly left toward Ke Duyen",
          "eyeline_en": "looking warmly off-camera left at Ke Duyen",
          "outfits_en": {
            "hoanglaodau": "worn brown coarse hemp jacket and cloth trousers with straw sandals"
          },
          "props_en": "wooden tobacco pipe held up in his right hand, faint curl of smoke rising",
          "location_id": "tangdauthi",
          "location_state_en": "dusk, warm lantern glow from riverside stalls, faint mist behind",
          "shot_type": "close_up",
          "camera_motion_en": "subtle slow push-in toward his expressive face",
          "action_start_en": "raises his wooden pipe slightly while turning his head with a friendly grin",
          "action_end_en": "nods inquisitively as his hand gestures toward the lakeside path",
          "expression_en": "friendly inquisitive smile, crinkled eyes, animated eyebrows",
          "image_prompt_en": "Close-up of elderly fisherman Hoang Lao Dau standing near a lit wooden stall at Tang Dau Thi at dusk, holding a small wooden pipe as he calls out warmly toward the left of frame",
          "motion_prompt_en": "He lifts his chin and speaks warmly with emphatic brow movement, right hand gesturing lightly with the pipe as a thin wisp of smoke drifts upward in the dusk breeze",
          "lipsync": true,
          "continuity_note": "Same dusk embankment at Tang Dau Thi, cutting to speaker Hoang Lao Dau"
        },
        {
          "shot_index": 2,
          "text": "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
          "kind": "inner_thought",
          "speaker_id": "keduyen",
          "visible_character_ids": ["keduyen"],
          "population_mode": "single",
          "positions_en": "Ke Duyen positioned right-of-center in crisp side contour looking across the lake",
          "eyeline_en": "gazing thoughtfully out toward the distant misty water",
          "outfits_en": {
            "keduyen": "simple weathered grey-blue linen cultivator hanfu robe with wide sleeves and dark waist sash"
          },
          "props_en": "weathered bamboo fishing rod held upright beside his right hand",
          "location_id": "tangdauthi",
          "location_state_en": "dusk, glowing amber horizon reflected in dark lake water, soft rim light",
          "shot_type": "profile",
          "camera_motion_en": "slow orbital arc gliding slightly around his side profile",
          "action_start_en": "stands still with fingers resting lightly on the bamboo shaft, eyes narrowing slightly",
          "action_end_en": "slowly tightens his grip on the rod as his gaze lifts toward the darkening horizon",
          "expression_en": "quietly contemplative, focused dark eyes, lips closed in silent thought",
          "image_prompt_en": "Side profile shot of young masculine cultivator Ke Duyen looking out across misty Lake Tang Dau Thi at dusk, warm twilight rim light tracing his angular jawline and topknot, lips closed in calm inner reflection",
          "motion_prompt_en": "His eyes shift subtly in silent contemplation, loose hair strands and wide grey-blue sleeves flutter softly in the evening wind, fingers tightening purposefully around the bamboo shaft",
          "lipsync": false,
          "continuity_note": "Same Ke Duyen outfit and dusk lakeside light; lips closed because inner thought"
        }
      ]
    }
  ]
}
```
