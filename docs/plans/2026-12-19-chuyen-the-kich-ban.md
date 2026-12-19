# Kế hoạch: Chuyển thể chương truyện → kịch bản phim (nhánh `film-adapt`)

## 1. Vấn đề hiện tại

Pipeline (nhánh `agy-director`) đang làm như sau:
- Lấy **nguyên văn** chương và cắt thành shot.
- Trường `text` của mỗi shot phải khớp nguyên văn 100% (`_match_contiguous_spans`).
- TTS đọc lại toàn bộ chương.

Hậu quả:
- Video dài, ví dụ chương 1 "Ao cá" ra 14:12 với 269 shot.
- Những đoạn tả cảnh hoặc độc thoại dài sinh ra hàng loạt shot trống lặp lại.
- Thoại nhân vật lẫn trong lời kể.
- Nhịp không giống phim.

## 2. Mục tiêu

Quy trình đi qua 4 tầng, mỗi tầng là một file JSON có validator riêng:

```
Chương (txt)
  └─► [A] Phân tích  ─► Chuong_XXXX.beats.json       (sự kiện, nhân vật, bối cảnh, mức quan trọng)
        └─► [B] Biên tập/chuyển thể ─► Chuong_XXXX.screenplay.json (kịch bản phim: lời dẫn viết lại + thoại + hành động)
              └─► [C] Đạo diễn ─► Chuong_XXXX.director.json (v3: shot trỏ tới line_id của screenplay)
                    └─► [D] Pipeline cũ: TTS đọc screenplay, Keyframe, Motion, Lip-sync, Render
```

Nguyên tắc:
- **Trung thành cốt truyện, không trung thành câu chữ.**
  - Mọi dòng trong screenplay đều có `source_refs` (id đoạn gốc) để kiểm chứng.
  - Không được bịa sự kiện hay nhân vật ngoài Bible.
- **Nén có kiểm soát.**
  - Lời dẫn được viết lại ngắn, dạng thuyết minh phim.
  - Mục tiêu nén 35–60% số chữ gốc, cấu hình bằng `adapt.target_ratio`.
- **Show, don't tell.**
  - Đoạn tả cảnh chuyển thành shot hành động không lời (`kind: action`, có `duration_sec`), không đọc TTS.
  - Thoại gán đúng người nói để lip-sync hoặc dùng giọng riêng.
- **Giữ chế độ cũ.**
  - `director.source_mode: verbatim | adapted`, mặc định `verbatim` để không phá dự án đang chạy.

## 3. Schema mới (tóm tắt)

### 3.1 `beats.json` (tầng A)

```json
{"chapter":1,"paragraphs":[{"pid":"p001","text":"..."}],
 "beats":[{"id":"b01","pids":["p001","p002"],"summary_vi":"...","type":"setup|conflict|reveal|action|emotion|system|transition",
           "importance":1-5,"characters":["keduyen"],"location":"aoca","props":["..."]}],
 "keep_quotes":[{"pid":"p014","quote":"...","speaker":"hoanglaodau"}]}
```

- `paragraphs` do code sinh ra (cố định, không cho LLM tự đánh số).
- LLM chỉ điền `beats` và `keep_quotes`.

### 3.2 `screenplay.json` (tầng B)

```json
{"version":1,"chapter":1,"target_ratio":0.5,
 "scenes":[{"id":"s1","location_id":"aoca","time_of_day":"day","beat_ids":["b01","b02"],
   "lines":[
     {"id":"s1l01","kind":"narration","speaker_id":"narrator","text_vi":"...","source_refs":["p001"]},
     {"id":"s1l02","kind":"action","duration_sec":3.0,"visual_vi":"Kế Duyên cúi nhìn mặt ao","source_refs":["p002"]},
     {"id":"s1l03","kind":"dialogue","speaker_id":"hoanglaodau","text_vi":"...","source_refs":["p014"],"verbatim":true},
     {"id":"s1l04","kind":"system_voice","speaker_id":"system","text_vi":"【...】","source_refs":["p020"],"verbatim":true}
   ]}]}
```

Validator `adapt-check` kiểm tra:
- Mọi beat có `importance ≥ 4` đều được phủ bởi ít nhất 1 dòng.
- `source_refs` phải tồn tại và đi đúng thứ tự (không đảo trình tự sự kiện, trừ khi có `flashback: true`).
- `speaker_id` phải có trong Bible.
- Thoại và lời hệ thống có `verbatim: true` thì phải khớp nguyên văn với đoạn gốc (giữ câu thoại "đinh").
- Tỷ lệ chữ nằm trong `[min_ratio, max_ratio]`.
- Không có lời dẫn dài hơn 220 ký tự mỗi dòng.
- Tỷ lệ dòng `action` không lời nằm trong 10–35%.
- Ước lượng thời lượng (chữ/giây theo TTS và `duration_sec`) không vượt `adapt.max_minutes`.

### 3.3 `director.json` v3 (tầng C)

- Thay `text` (nguyên văn) bằng `line_ids: ["s1l01"]`.
- Shot `action` dùng `duration_sec` và không có audio.
- Giữ nguyên các trường hình ảnh và motion của v2.
- Giữ các luật liền mạch và luật chống lặp shot trống.
  - Luật này đang nằm ở dạng chưa commit trong worktree `agy-director`, sẽ được port sang nhánh này.
- `convert_director_script` sinh `tts_chunks` từ `text_vi` của screenplay, thay vì từ đoạn văn gốc.

## 4. Các giai đoạn thực hiện

| # | Việc | Ai làm | Model Codex |
|---|------|--------|-------------|
| P0 | Port luật chống shot trống và viết kế hoạch này | Claude | – |
| P1 | `core/adaptation.py`: chia đoạn có pid, schema beats/screenplay, validator `adapt-check` kèm unit test | Codex | **gpt-6.3-astra** (effort high) – logic validator khó |
| P2 | Prompt pack và CLI `adapt-pack`, `adapt-batch` (A→B mỗi chương một phiên, retry theo lỗi validator, bàn giao state chương trước) | Codex | gpt-6.2-sol – dùng lại khung `director_batch.py` |
| P3 | Director v3: loader/validator nhận `line_ids` và shot `action` không lời; `convert_director_script` sinh chunk từ screenplay; `source_mode` trong pipeline; TTS thoại theo `speaker_id` (giọng mặc định Ngọc Huyền nếu nhân vật chưa có giọng) | Codex | **gpt-6.3-astra** – chạm `director_script.py`, `pipeline.py`, `audio_builder.py` |
| P4 | Bộ kiểm "trung thành": LLM rẻ so screenplay với beats, báo dòng bịa hoặc beat bị mất (`adapt-review`) | Codex | gpt-6-luna (chạy lúc review) |
| P5 | Test đầu–cuối offline (không GPU) bằng chương 1 "Ao cá": beats → screenplay → director v3 → `run --dry-run` ra danh sách chunk và shot, so thời lượng ước tính với bản 14:12 | Claude kiểm, Codex sửa | gpt-6.2-sol |
| P6 | Cập nhật Colab notebook và docs (`docs/ADAPTATION.md`), payload chứa thêm `adapt/` | Codex | gpt-reserve / gpt-6.2-sol |
| P7 | Render thử chương 1 trên Colab A100, so chi phí với số đo cũ (~25 CU) | Claude (cần bạn đồng ý bật runtime) | – |

Ai viết nội dung khi chạy thật (không phải viết code):
- **Biên tập** (tầng A+B) và **đạo diễn** (tầng C) mỗi chương: `codex exec -m gpt-6.3-astra -c model_reasoning_effort=high`. Đây là việc sáng tạo và lập luận nặng nhất.
- **Review** trung thành: `gpt-6-luna`.
- **Duyệt ảnh** `final_grid.jpg` (tùy chọn): `gpt-6.1-terra`, model mạnh về hình ảnh.

Mẫu lệnh Codex:

```
codex exec -m gpt-6.3-astra -c model_reasoning_effort="high" -s workspace-write --skip-git-repo-check "{prompt}"
```

## 5. Cách tôi điều phối Codex

- Mỗi giai đoạn là một phiên `codex exec` riêng trong worktree `AI_Video_Studio_adapt`. Đầu vào gồm:
  - File kế hoạch này.
  - File cần sửa.
  - Tiêu chí xong việc (pytest xanh và lệnh CLI cụ thể chạy được).
- Sau mỗi phiên, Claude chạy `pytest`, đọc diff và review. Chỉ commit khi đạt.
- Không commit `projects/`, `rclone.conf` hay nội dung truyện.

## 6. Rủi ro

- **LLM bịa tình tiết.** Giảm bằng `source_refs`, validator và bước review P4.
- **Nén quá tay làm mất mạch truyện.** Dùng `importance ≥ 4` bắt buộc phủ, và cho chỉnh `target_ratio`.
- **Quota Codex.** Mỗi chương khoảng 2–3 phiên astra. Khi hết quota có thể lùi về `gpt-6.2-sol`; cấu hình `adapt.agent_cmd` riêng cho từng tầng.
- **Tương thích ngược.** `source_mode: verbatim` giữ nguyên hành vi cũ, và test cũ phải vẫn xanh.
