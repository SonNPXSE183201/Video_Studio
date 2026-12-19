# Kịch bản đạo diễn ngoài (`Chuong_XXXX.director.json`) — v1, v2 và v3

Trong `config/settings.yaml`, `director.source_mode` mặc định là `verbatim` cho chương nguyên văn (v1/v2). Với chương đã chuyển thể, chọn `adapted` và dùng [schema v3](#5-schema-v3-cho-kịch-bản-chuyển-thể).

Tài liệu này quy định chuẩn JSON cho kịch bản đạo diễn ngoài do LLM bên ngoài (ví dụ **agy / Gemini**) biên tập offline cho từng chương truyện:
- **Schema v2 (`schema_version: 2`, khuyến nghị mặc định):** rút gọn **35–45% token đầu ra** bằng cách bỏ trùng lặp giữa các trường cấu trúc và `image_prompt_en`, kế thừa mặc định từ cấp cảnh (`location_id`, `location_state_en`, `time_of_day`, `outfits_en`), và thay `image_prompt_en` bằng `visual_en` ngắn (`<= 35` từ). Khuyến khích xuất **minified JSON** (không thụt lề thừa).
- **Schema v1 (`schema_version: 1`):** vẫn được hỗ trợ đầy đủ 100% không cần chuyển đổi các file cũ.
- **Chất lượng tương đương 100%:** `convert_director_script()` và `SceneDirector.compile()` tự ghép đầy đủ `framing/shot_type + population + ngoại hình & trang phục từng nhân vật (Bible/outfits) + positions/eyeline + action_start->end + expression + props state + location + location_state + visual_en` cho ảnh keyframe, và `action_start->end + camera_motion_en + motion_prompt_en` cho chuyển động Wan 2.2.

---

## 1. Vị trí đặt file, thứ tự tìm kiếm & State bàn giao liên chương

Khi xử lý chương `N` (ví dụ chương 1 → `Chuong_0001.director.json`), pipeline tìm kịch bản theo thứ tự ưu tiên:

1. `projects/<slug>/director/Chuong_XXXX.director.json` *(ưu tiên cao nhất)*
2. Thư mục chứa file chương đầu vào (`projects/<slug>/chapters/`):
   - `<tên_file_chương>.director.json`
   - `Chuong_XXXX.director.json` trong `projects/<slug>/chapters/`

> **Google Drive (`input/`):** `DriveSync.pull_chapters()` tự kéo cả `*.txt` và `*.director.json` từ `<Series>/input/`. Lệnh `studio.py director-batch ... --upload` tự chép `Chuong_XXXX.director.json` lên đúng `<Series>/input/`.

### State bàn giao liên chương (`Chuong_XXXX.state.json`)
- Sau khi `director-check` đạt `[OK]` (hoặc chạy tay `studio.py director-state <du_an> --ch N`), hệ thống tự ghi `projects/<slug>/director/Chuong_XXXX.state.json` chứa:
  - bối cảnh cuối (`location_id`, `location_state_en`, `time_of_day`, ánh sáng);
  - nhân vật đang có mặt và trang phục, vị trí, đạo cụ đang cầm của từng người;
  - tóm tắt 2–3 câu về kết thúc chương và hành động khép màn (`last_action_end_en`).
- Khi chạy `director-pack` cho chương `N+1`, file `Chuong_XXXX.state.json` của chương `N` tự động được nhúng vào prompt pack (~1–2k token) và giữ lại các nhân vật/địa điểm/đạo cụ liên quan trong **Slim Bible**.

### Hành vi khi hợp lệ / không hợp lệ
- **Hợp lệ:** Pipeline bỏ qua Ollama, ghi log `[Đạo diễn] Dùng kịch bản đạo diễn ngoài: <file>`, ánh xạ từng shot sang TTS chunks để lấy thời lượng thực tế.
- **Không hợp lệ trong chế độ `verbatim`**. Pipeline ghi lỗi chi tiết bằng tiếng Việt và tự lùi về Ollama khi `director.external_required: false`. Trong chế độ `adapted`, pipeline luôn dừng nếu thiếu đầu vào hợp lệ.
- **Fingerprint cache:** Fingerprint bước đạo diễn bao gồm phiên bản schema và hash nội dung file `.director.json`.

---

## 2. Cấu trúc JSON Schema (Version 2 — Khuyến nghị)

### 2.1. Cấp chương (Root Object)

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `schema_version` | `int` | Có | `2` (khuyến nghị) hoặc `1` (tương thích ngược). |
| `chapter` | `int` | Có | Số thứ tự chương (`>= 1`), khớp chương đang xử lý. |
| `title` | `string` | Có | Tiêu đề chương (ví dụ `"Chương 1: Khởi đầu"`). |
| `summary_vi` | `string` | Có | Tóm tắt nội dung chương bằng tiếng Việt (2–4 câu). |
| `characters_present` | `string[]` | Có | Danh sách **ID nhân vật trong `bible/characters.json`** xuất hiện hoặc có thoại/suy nghĩ trong chương. |
| `location_ids` | `string[]` | Có | Danh sách **ID địa điểm trong `bible/locations.json`** xuất hiện trong chương. |
| `outfit_by_character` | `object` | Có | Map `{ "<char_id>": "<outfit_id_hoặc_mô_tả_EN>" }`. **Ưu tiên dùng `outfit_id` trong Slim Bible** để tiết kiệm token. |
| `props_present` | `string[]` | Không | Danh sách **ID đạo cụ trong `bible/props.json`** xuất hiện trong chương. |
| `scenes` | `Scene[]` | Có | Danh sách các cảnh (`>= 1` cảnh). |

### 2.2. Cấp cảnh (`Scene`) — Khai báo mặc định để các shot kế thừa

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `scene_index` | `int` | Có | Số thứ tự cảnh liên tục `1, 2, ..., N`. |
| `text` | `string` | Có | **Đoạn văn bản gốc nguyên văn** thuộc chương đã làm sạch. Ghép tất cả `scene.text` phải **khớp 100%** văn bản chương (bỏ qua khoảng trắng). |
| `location_id` | `string` | Khuyến nghị (v2) | ID địa điểm mặc định cho mọi shot trong cảnh. |
| `location_state_en` | `string` | Khuyến nghị (v2) | Trạng thái bối cảnh mặc định của cảnh (thời điểm, thời tiết, ánh sáng). |
| `time_of_day` | `enum` | Không | Mặc định thời điểm: `"day" \| "night" \| "dawn" \| "dusk" \| "indoor"`. |
| `outfits_en` | `object` | Không | Ghi đè trang phục mặc định trong cảnh nếu khác `outfit_by_character`. |
| `summary_vi` | `string` | Không | Tóm tắt 1 câu về cảnh (hỗ trợ trích xuất `ending_summary_vi` cho `.state.json`). |
| `shots` | `Shot[]` | Có | Danh sách `1..n` shot thuộc cảnh này. |

### 2.3. Cấp shot (`Shot`) — Chỉ ghi trường thay đổi

Mỗi shot bao phủ một **đoạn con liên tiếp nguyên văn** (`text`) của `scene.text`. Ghép mọi `shot.text` trong cảnh phải **khớp 100%** với `scene.text`.

| Trường | Kiểu | v2 | Mô tả |
|---|---|---|---|
| `shot_index` | `int` | Tùy chọn | Số thứ tự shot trong cảnh (1..k). |
| `text` | `string` | Bắt buộc | Đoạn văn bản nguyên văn gắn với audio TTS (có ít nhất 1 từ đọc được). |
| `kind` | `enum` | Bắt buộc | `"narration" \| "dialogue" \| "inner_thought" \| "system_voice" \| "action"`. |
| `speaker_id` | `string` | Bắt buộc | ID nhân vật trong Bible, hoặc `"narrator"`, hoặc `"system"`. |
| `visible_character_ids` | `string[]` | Bắt buộc | Tối đa **2 nhân vật**, không trùng lặp (`[]` nếu không có người). |
| `population_mode` | `enum` | Bắt buộc (v2 suy được) | `"none"` (`0`), `"single"` (`1`), `"pair"` (`2`), khớp độ dài `visible_character_ids`. |
| `shot_type` | `enum` | Bắt buộc | `"wide_shot" \| "medium_shot" \| "close_up" \| "over_shoulder" \| "insert" \| "low_angle" \| "high_angle" \| "profile"`. |
| `positions_en` | `string` | Khi có người | Vị trí trái/phải & hướng cơ thể. Bắt buộc cho `pair`; bỏ qua được khi `none`. |
| `eyeline_en` | `string` | Khi có người | Hướng nhìn / ánh mắt. Bỏ qua được khi `none`. |
| `expression_en` | `string` | Khi có người | Biểu cảm khuôn mặt cụ thể. Bỏ qua được khi `none`. |
| `props_en` | `string \| PropItem[]` | Khi có đạo cụ | Đạo cụ kèm trạng thái (`""` hoặc bỏ qua nếu không có). Dạng mảng: `[{"prop_id":"...","name_en":"...","state_en":"..."}]`. |
| `location_id` | `string` | Kế thừa | **Chỉ ghi khi đổi** so với cảnh / shot trước. |
| `location_state_en` | `string` | Kế thừa | **Chỉ ghi khi đổi** ánh sáng/thời tiết so với cảnh / shot trước. |
| `time_of_day` | `enum` | Kế thừa | **Chỉ ghi khi đổi** (`day\|night\|dawn\|dusk\|indoor`). |
| `outfits_en` | `object` | Kế thừa | **Chỉ ghi khi đổi đồ** (kèm `"outfit_changed": true`); mặc định kế thừa `scene.outfits_en` → `outfit_by_character` → Bible. |
| `camera_motion_en` | `string` | Bắt buộc | Chuyển động máy quay cụ thể bằng tiếng Anh. |
| `action_start_en` | `string` | Bắt buộc | Tư thế / hành động vật lý cụ thể ở đầu shot. |
| `action_end_en` | `string` | Bắt buộc | Tư thế / hành động vật lý cụ thể ở cuối shot (khác đầu shot). |
| `visual_en` | `string` | **Bắt buộc (v2)** | **Ngắn `<= 35` từ**: CHỈ ghi chi tiết thị giác riêng của shot chưa có trong các trường cấu trúc (bố cục tiền/hậu cảnh, điểm nhấn ánh sáng, hiệu ứng vật lý). **KHÔNG lặp** trang phục, vị trí, địa điểm, ánh sáng chung, ngoại hình nhân vật hay tag style. |
| `image_prompt_en` | `string` | Tùy chọn (v2) / Bắt buộc (v1) | Bỏ qua trong v2 (dùng `visual_en`). Vẫn hỗ trợ đầy đủ ở v1. |
| `motion_prompt_en` | `string` | Bắt buộc | **Ngắn `<= 25` từ (v2)**: quán tính cơ thể, tay áo/vạt áo/tóc, môi trường cho Wan 2.2 (cấm viết lười `"subtle breathing"`). |
| `lipsync` | `bool` | Mặc định `false` | Chỉ đặt `true` khi `kind == "dialogue"`, `population_mode == "single"` và `visible_character_ids == [speaker_id]`. |
| `continuity_note` | `string` | Tùy chọn (v2) | **Ngắn `<= 15` từ (v2)**: ghi ngắn nối hành động/trạng thái từ shot trước. |
| `motion` | `enum` | Tùy chọn | `"wan"` hoặc `"still"` (bỏ qua nếu để pipeline tự quyết). |
| `outfit_changed` | `bool` | Tùy chọn | Đặt `true` nếu truyện thực sự mô tả đổi đồ ở shot này. |

---

## 3. Quy tắc đạo diễn bắt buộc

Validator (`core/director_script.py`) và `studio.py director-check` kiểm tra nghiêm ngặt:

1. **Toàn vẹn văn bản chương (Exact Span Coverage):** Ghép `scene.text` khớp 100% văn bản chương đã làm sạch; ghép `shot.text` khớp 100% `scene.text` (bỏ qua chuẩn hóa khoảng trắng). Không bỏ sót, thêm từ hay đảo câu.
2. **Toàn vẹn ID Story Bible:** Mọi `char_id`, `location_id`, `prop_id` đều phải tồn tại trong `bible/*.json` (và Slim Bible trong prompt pack).
3. **Suy nghĩ nội tâm (`inner_thought`) & Giọng hệ thống (`system_voice`) — Cấm vẽ người lạ:**
   - `inner_thought`: `speaker_id` là ID người đang nghĩ, `lipsync: false`, chỉ vẽ chính người nghĩ hoặc `[]` (`population_mode: "none"`).
   - `system_voice`: `speaker_id: "system"`, `lipsync: false`, chỉ vẽ hiệu ứng vật lý cổ đại không người (cấm UI game/hologram) hoặc ký chủ trong `characters_present`.
4. **Lời thoại (`dialogue`) — Luôn hiển thị người nói:** `speaker_id` là ID nhân vật thật và phải nằm trong `visible_character_ids`. `lipsync: true` chỉ khi `population_mode: "single"` và `visible_character_ids == [speaker_id]`.
5. **Luân phiên cỡ cảnh / góc máy:** **Cấm 3 shot liên tiếp dùng cùng `shot_type`** xuyên suốt chương.
6. **Đồng nhất trang phục:** Giữ nguyên trang phục trong `outfit_by_character` / Bible xuyên suốt chương, trừ khi truyện nói rõ đổi đồ (kèm `"outfit_changed": true`).
7. **Tuổi ngoại hình & giới tính (Tiên hiệp / Donghua 3D):** Tu sĩ giữ vẻ trẻ **20–28 tuổi** (trừ khi truyện tả già); nhân vật nam **nam tính rõ ràng** (hàm vuông, mày thẳng dày, vai rộng, búi tóc nam, không trang điểm/khuyên tai rủ).
8. **Liền mạch giữa các shot (Rule 8 — Continuity):**
   - `action_start_en` của shot sau nối tiếp đúng `action_end_en` của shot trước (tư thế, vật đang cầm, hướng nhìn) trừ khi đổi cảnh/nhảy thời gian; ghi gọn trong `continuity_note` (`<= 15` từ).
   - Cấm 2 shot liền nhau trùng cả `shot_type` + góc máy + tư thế; mỗi shot mang thông tin hình ảnh mới.
   - Nhịp độ mỗi shot **2–5 giây** (~25–70 ký tự tiếng Việt); tách hành động dài thành chuỗi match-cut (toàn cảnh → trung cảnh → cận tay/đạo cụ → cận mặt).
9. **Chống lặp cảnh trống**. Tối đa 3 shot không người liên tiếp và tối đa 50% số shot trong chương. Các shot không lời vẫn tính vào giới hạn này nếu không có người trên hình.

---

## 4. Ví dụ đầy đủ kịch bản Schema v2 (có thể xuất dạng minified JSON 1 dòng)

```json
{
  "schema_version": 2,
  "chapter": 1,
  "title": "Chương 1: Khởi đầu bên hồ",
  "summary_vi": "Kế Duyên đi dạo bên hồ Tằng Đầu Thị lúc hoàng hôn, trò chuyện với Hoàng lão đầu trước khi tự suy ngẫm về cơ duyên tu tiên.",
  "characters_present": ["keduyen", "hoanglaodau"],
  "location_ids": ["tangdauthi"],
  "props_present": ["cancautruc"],
  "outfit_by_character": {
    "keduyen": "grey_robe_ch1",
    "hoanglaodau": "hemp_ch1"
  },
  "scenes": [
    {
      "scene_index": 1,
      "location_id": "tangdauthi",
      "location_state_en": "dusk, thin mist gliding over dark lake water, warm amber lantern glow",
      "time_of_day": "dusk",
      "summary_vi": "Hoàng hôn buông xuống hồ Tằng Đầu Thị, Kế Duyên vác cần câu trúc dạo dọc bờ đá.",
      "text": "Chương 1: Khởi đầu bên hồ\nHoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
      "shots": [
        {
          "text": "Chương 1: Khởi đầu bên hồ\nHoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi.",
          "kind": "narration",
          "speaker_id": "narrator",
          "visible_character_ids": [],
          "population_mode": "none",
          "shot_type": "wide_shot",
          "camera_motion_en": "slow sweeping crane pan across misty lake",
          "action_start_en": "golden twilight mist lingers low over glassy lake",
          "action_end_en": "evening breeze ripples water as lakeside lanterns brighten",
          "visual_en": "amber sunset mirrored across timber eaves and lakeside reed silhouettes",
          "motion_prompt_en": "silver mist drifts across dark water, ripples shimmer, reeds sway gently",
          "continuity_note": "opening establishing shot",
          "motion": "still"
        },
        {
          "text": "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
          "kind": "action",
          "speaker_id": "narrator",
          "visible_character_ids": ["keduyen"],
          "population_mode": "single",
          "positions_en": "Ke Duyen center-left walking right along stone embankment",
          "eyeline_en": "gazing calmly forward along shoreline",
          "expression_en": "serene poised smile, clear eyes",
          "props_en": [
            {
              "prop_id": "cancautruc",
              "name_en": "weathered bamboo fishing rod",
              "state_en": "rested casually over right shoulder, silk line swaying"
            }
          ],
          "shot_type": "medium_shot",
          "camera_motion_en": "smooth lateral tracking shot alongside him",
          "action_start_en": "steps onto mossy flagstone balancing bamboo rod on right shoulder",
          "action_end_en": "swings left sleeve smoothly while turning toward lake edge",
          "visual_en": "warm lantern rim light glinting along damp stone embankment, mist low around boots",
          "motion_prompt_en": "wide sleeves trail behind each stride, bamboo rod bounces lightly, mist curls",
          "continuity_note": "continues dusk lakeside from shot 1",
          "motion": "wan"
        }
      ]
    },
    {
      "scene_index": 2,
      "location_id": "tangdauthi",
      "location_state_en": "dusk, warm lantern glow from riverside stalls, faint lake mist behind",
      "time_of_day": "dusk",
      "summary_vi": "Hoàng lão đầu cất tiếng hỏi thăm; Kế Duyên trầm ngâm nhìn mặt hồ.",
      "text": "“Kế tiên sinh hôm nay câu được gì không?”\nKế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
      "shots": [
        {
          "text": "“Kế tiên sinh hôm nay câu được gì không?”",
          "kind": "dialogue",
          "speaker_id": "hoanglaodau",
          "visible_character_ids": ["hoanglaodau"],
          "population_mode": "single",
          "positions_en": "Hoang Lao Dau centered facing slightly left toward Ke Duyen",
          "eyeline_en": "looking warmly off-camera left",
          "expression_en": "jovial inquisitive smile, crinkled eyes",
          "props_en": "wooden tobacco pipe held up in right hand, thin smoke curling",
          "shot_type": "close_up",
          "camera_motion_en": "slow push-in toward his face",
          "action_start_en": "raises wooden pipe while turning head with friendly grin",
          "action_end_en": "nods warmly gesturing pipe toward embankment path",
          "visual_en": "blurred timber market stall and glowing paper lanterns in soft bokeh behind",
          "motion_prompt_en": "speaks animatedly, gesturing pipe with rising smoke wisp in breeze",
          "lipsync": true,
          "continuity_note": "same dusk embankment cutting to speaker"
        },
        {
          "text": "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
          "kind": "inner_thought",
          "speaker_id": "keduyen",
          "visible_character_ids": ["keduyen"],
          "population_mode": "single",
          "positions_en": "Ke Duyen right-of-center in side profile facing left across water",
          "eyeline_en": "gazing intently toward distant misty horizon",
          "expression_en": "quietly contemplative, narrowed eyes, lips closed",
          "props_en": "weathered bamboo fishing rod gripped upright in right hand",
          "shot_type": "profile",
          "camera_motion_en": "slow orbital arc around side profile",
          "action_start_en": "stands still with fingers resting on bamboo shaft",
          "action_end_en": "tightens grip on rod and lifts gaze toward darkening horizon",
          "visual_en": "amber twilight rim light carving crisp jawline silhouette against dark water",
          "motion_prompt_en": "loose black strands and sleeves flutter in dusk wind, fingers tighten on shaft",
          "continuity_note": "keeps rod from scene 1, lips closed for thought"
        }
      ]
    }
  ]
}
```

## 5. Schema v3 cho kịch bản chuyển thể

Đặt `source_mode` trong khối `director` hiện có của `config/settings.yaml`.

```yaml
director:
  source_mode: adapted
```

Ví dụ cho chương 1 của dự án `phim_thu` chạy theo thứ tự sau.

```sh
python studio.py adapt-batch phim_thu --ch 1
python studio.py director-batch phim_thu --ch 1
python studio.py plan-dry phim_thu --ch 1
```

Pipeline kiểm tra `adapt/Chuong_0001.beats.json` và `adapt/Chuong_0001.screenplay.json` với chương gốc và Bible trước khi nhận `director/Chuong_0001.director.json` có `schema_version: 3`. Khi biên tập thủ công, dùng `director-pack` để tạo prompt từ screenplay, sau đó chạy `director-check` để kiểm tra và lưu trạng thái bàn giao. Các lệnh đều nhận tên dự án và `--ch 1`.

### Ánh xạ dòng vào shot

Giữ cấu trúc chương, các trường hình ảnh, kế thừa, chuyển động và quy tắc 2–9 của v2. Quy tắc 1 chuyển sang kiểm tra dòng như sau.

- Bỏ `scene.text` và `shot.text`. Mỗi shot cần mảng `line_ids` không rỗng. ID phải tồn tại, không lặp và tăng theo vị trí dòng trong screenplay xuyên suốt mọi cảnh. Mỗi dòng có lời phải xuất hiện đúng một lần.
- Các dòng có lời trong một shot phải cùng `kind` và `speaker_id` với shot. Khi đổi người nói hoặc loại lời, tách shot. Có thể gộp dòng `action` vào shot có lời để minh họa đồng thời. Khi đó chỉ đọc `text_vi` của các dòng có lời và không cộng thêm thời lượng hành động.
- Shot chỉ có `action` dùng `kind: action` và mặc định `speaker_id: narrator` nếu dòng không khai báo người nói. Dùng `duration_sec` của shot (tối thiểu 0,6 giây theo giới hạn dựng phim). Nếu bỏ trường này, hệ thống cộng thời lượng các dòng hành động được tham chiếu. WAV có khoảng lặng tương ứng, không sinh chunk hay phụ đề cho hành động.

Ví dụ hai shot trong một cảnh đã khai báo địa điểm và ánh sáng, với trang phục của `lam` có sẵn trong Bible. Dòng `s1l02` là hành động, dòng `s1l03` là lời của Lam.

```json
[
  {
    "line_ids": ["s1l02"], "kind": "action", "duration_sec": 3,
    "visible_character_ids": [], "shot_type": "insert",
    "camera_motion_en": "push toward wick", "action_start_en": "flame bends",
    "action_end_en": "flame goes out", "visual_en": "charred wick in foreground",
    "motion_prompt_en": "smoke curls above the brass lamp"
  },
  {
    "line_ids": ["s1l03"], "kind": "dialogue", "speaker_id": "lam",
    "visible_character_ids": ["lam"], "shot_type": "close_up", "lipsync": true,
    "positions_en": "center", "eyeline_en": "down at lamp", "expression_en": "startled",
    "camera_motion_en": "slow pull back", "action_start_en": "Lam watches the smoke",
    "action_end_en": "Lam turns toward the door", "visual_en": "faint rim light",
    "motion_prompt_en": "hair swings as Lam turns"
  }
]
```

VieNeu dùng giọng đã chỉ định trong `voice.overrides` hoặc đã lưu trong Bible nếu preset còn hợp lệ. Nhân vật chưa được phân giọng dùng giọng dẫn mặc định Ngọc Huyền. Chế độ `adapted` không tự phân giọng mới. Có thể ép toàn bộ chương dùng giọng dẫn bằng `--voice-mode single`.

### Kiểm tra khô

`python studio.py plan-dry <name> --ch N` đọc kịch bản ngoài theo chế độ hiện hành, không khởi động GPU, Ollama, ComfyUI hay TTS. Lệnh in số cảnh, shot, chunk, tổng số giây ước tính, tỷ lệ shot không người và số shot thoại. Tệp `projects/<name>/adapt/Chuong_XXXX.plan.json` chứa `stats`, `scenes` với các shot và `tts_chunks`. Ước tính gồm nhịp nghỉ và khoảng lặng. Khi dựng thật, pipeline căn lại theo WAV và có thể tách shot dài.
