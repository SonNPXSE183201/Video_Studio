"""Unit tests cho 6 nhóm sửa lỗi chất lượng:
1. Làm mới ảnh tham chiếu sau casting & fingerprint theo refs.
2. Cảnh đôi (pair refs đúng thứ tự slot + chống trùng lặp nhân vật/clone + QA).
3. Giọng đọc đơn duy nhất (Ngọc Huyền mặc định, bỏ qua voice_id cũ trong characters.json).
4. Biên tập chi tiết cấp shot (tách shot 2-6s, bám timeline audio, tách shot >5s, shot phản ứng, Wan settings).
5. Nhân vật nam rõ ràng nam tính (positive cues, male negative prompt, VLM kiểm tra giới tính khi casting).
6. Tính nhất quán trang phục giữa các shot/cảnh theo Bible chương.
"""
import copy
import os
import tempfile
import unittest

import numpy as np

from core.audio_builder import AudioBuilder
from core.character_registry import CharacterRegistry
from core.comfy_client import ComfyClient, ImageGenerator
from core.image_qa import ImageQA
from core.location_registry import LocationRegistry
from core.motion_client import MotionGenerator
from core.pipeline import Studio
from core.project import Project
from core.scene_director import ANTI_DUPLICATE_NEGATIVE, SceneDirector
from core.style import load_art_style, load_style
from core.utils import read_yaml, set_log_file, write_json
from core.voice_casting import NARRATOR_VOICE, VoiceCaster


def _write_dummy_png(path: str, color=(120, 140, 180)) -> str:
    from PIL import Image

    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


class _SimpleOllama:
    model = "fake-llm"
    vision_model = "fake-vlm"
    host = "fake"

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def health(self):
        return True

    def has_model(self, name):
        return True

    def unload_all(self):
        pass

    def generate_json(self, prompt, system_prompt="", images=None, model=None, temperature=None, json_schema=None):
        self.calls.append({"prompt": prompt, "images": list(images or [])})
        return self.responses.pop(0) if self.responses else None


class _RecordingImages:
    active_workflow = "qwen_image_edit"
    edit_enabled = True

    def __init__(self):
        self.calls = []

    def settings_fingerprint(self):
        return {"workflow": self.active_workflow}

    def generate(self, positive, negative, seed, output_path, refs=None, ref_roles=None):
        self.calls.append({
            "positive": positive,
            "negative": negative,
            "seed": seed,
            "output_path": output_path,
            "refs": list(refs or []),
            "ref_roles": list(ref_roles or []),
        })
        return _write_dummy_png(output_path, color=(seed % 200 + 30, 100, 150))


class RefRefreshAndPairRefsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Project(self.tmp.name, "Ref Test")
        self.project.create("Ref Test")
        self.chars = CharacterRegistry(self.project.characters_path)
        self.locs = LocationRegistry(self.project.locations_path)
        self.husband = self.chars.upsert_from_analysis(
            {
                "canonical_name": "Kế Duyên",
                "gender": "male",
                "role": "main",
                "appearance_en": "sharp dark eyes, straight nose, black hair",
                "outfit_en": "dark ink-blue embroidered cultivator robe with silver belt",
            },
            1,
        )
        self.wife = self.chars.upsert_from_analysis(
            {
                "canonical_name": "Tô Thanh Tuyết",
                "gender": "female",
                "role": "support",
                "appearance_en": "delicate oval face, luminous eyes, long flowing black hair with jade hairpin",
                "outfit_en": "pale cyan silk hanfu with lotus embroidery",
            },
            1,
        )
        self.loc = self.locs.upsert(
            {"name": "Sảnh Đường", "description_en": "carved timber hall with warm paper lanterns"},
            1,
        )
        self.style = load_style("tien_hiep")
        self.art = load_art_style("donghua_3d")

    def tearDown(self):
        set_log_file(None)
        self.tmp.cleanup()

    def _director(self, responses=None):
        return SceneDirector(
            _SimpleOllama(responses), self.chars, self.locs, self.style, self.art,
            {"era_en": "ancient Chinese xianxia"}, {"batch_size": 6, "max_visible_characters": 2},
        )

    def test_ref_refresh_after_casting_and_fingerprint_redraw(self):
        """Refs chưa có lúc đạo diễn -> sau casting, _render_images làm mới refs & vẽ lại khi ref đổi."""
        director = self._director()
        shot = {
            "index": 1,
            "scene_index": 1,
            "shot_in_scene": 1,
            "text": 'Tô Thanh Tuyết nói: "Phu quân về rồi sao?"',
            "chunk_ids": [0],
            "shot_role": "dialogue",
            "meta": {
                "population_mode": "single",
                "visible_character_ids": [self.wife],
                "focus_character_id": self.wife,
                "speaker_id": self.wife,
                "location_id": self.loc,
                "shot_type": "close_up",
                "subject_en": "Tô Thanh Tuyết speaking warmly",
                "action_en": "turns head and smiles gently",
            },
        }
        # Trước khi casting: chưa có ảnh mẫu -> refs rỗng.
        compiled = director.compile([shot], 1)
        self.assertEqual([], compiled[0]["reference_images"])

        # Giả lập chạy lần 1 khi chưa có ảnh mẫu.
        cfg = copy.deepcopy(read_yaml(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml")))
        cfg["qa"]["enabled"] = False
        studio = Studio(cfg, self.project, {"no_state_sync": True})
        studio.chars = self.chars
        studio.locs = self.locs
        studio.style = self.style
        studio.art = self.art
        rec_images = _RecordingImages()
        studio._images = rec_images
        work = self.project.chapter_dir(1)
        state = {}
        studio._render_images(compiled, 1, work, state, director=director)
        self.assertEqual(1, len(rec_images.calls))
        self.assertEqual([], rec_images.calls[0]["refs"])

        # Sau casting: tạo ảnh mẫu cho người vợ -> gọi lại _render_images phải TỰ LÀM MỚI refs và VẼ LẠI vì fp đổi!
        wife_ref = _write_dummy_png(os.path.join(self.project.refs_dir, self.wife, "ref.png"), color=(200, 120, 140))
        self.chars.set_reference_image(self.wife, os.path.relpath(wife_ref, self.project.root).replace(os.sep, "/"))
        studio._render_images(compiled, 1, work, state, director=director)

        self.assertEqual(2, len(rec_images.calls))
        self.assertEqual([wife_ref], compiled[0]["reference_images"])
        self.assertEqual([wife_ref], rec_images.calls[1]["refs"])

        # Thay đổi nội dung file ref.png -> file_fingerprint đổi -> phải vẽ lại lần 3!
        _write_dummy_png(wife_ref, color=(20, 220, 40))
        studio._render_images(compiled, 1, work, state, director=director)
        self.assertEqual(3, len(rec_images.calls))

    def test_pair_refs_slot_order_and_prompt_role_mapping(self):
        """Cảnh đôi: slot 1 = nhân vật A (trái), slot 2 = nhân vật B (phải), slot 3 = địa điểm hoặc trang phục."""
        ref_h = _write_dummy_png(os.path.join(self.project.refs_dir, self.husband, "ref.png"), color=(60, 80, 160))
        ref_w = _write_dummy_png(os.path.join(self.project.refs_dir, self.wife, "ref.png"), color=(180, 90, 120))
        ref_loc = _write_dummy_png(os.path.join(self.project.refs_dir, "locations", "hall.png"), color=(90, 90, 90))
        ref_outfit = _write_dummy_png(os.path.join(self.project.refs_dir, "outfits", "h_ch1.png"), color=(30, 50, 120))
        self.chars.set_reference_image(self.husband, ref_h)
        self.chars.set_reference_image(self.wife, ref_w)
        self.chars.set_outfit_reference(self.husband, 1, ref_outfit)
        self.locs.set_reference_image(self.loc, ref_loc)

        director = self._director()
        pair_shot = {
            "index": 1,
            "scene_index": 1,
            "shot_in_scene": 1,
            "text": "Kế Duyên nắm tay Tô Thanh Tuyết giữa sảnh đường.",
            "chunk_ids": [0],
            "shot_role": "narration",
            "meta": {
                "population_mode": "pair",
                "visible_character_ids": [self.husband, self.wife],
                "focus_character_id": self.husband,
                "location_id": self.loc,
                "shot_type": "medium_shot",
                "subject_en": "Kế Duyên and Tô Thanh Tuyết facing each other",
                "action_en": "lifts her hands and spins once",
            },
        }
        compiled = director.compile([pair_shot], 1)[0]
        # Slot 1 = char A face, Slot 2 = char B face, Slot 3 = location
        self.assertEqual([ref_h, ref_w, ref_loc], compiled["reference_images"])
        self.assertIn("picture 1 is Kế Duyên (left), picture 2 is Tô Thanh Tuyết (right), they are different people", compiled["positive"])
        self.assertIn(ANTI_DUPLICATE_NEGATIVE, compiled["negative"])
        # Vai trò từng slot khớp chính xác với danh sách ảnh
        self.assertIn("Kế Duyên", compiled["reference_roles"][0])
        self.assertIn("left", compiled["reference_roles"][0])
        self.assertIn("Tô Thanh Tuyết", compiled["reference_roles"][1])
        self.assertIn("right", compiled["reference_roles"][1])
        self.assertIn("location", compiled["reference_roles"][2])

        # ImageGenerator._edit_prompt dùng đúng vai trò theo thứ tự slot (không bị gán cứng picture 2 = outfit!)
        edit_prompt = ImageGenerator._edit_prompt(compiled["positive"], 3, ref_roles=compiled["reference_roles"])
        self.assertIn("picture 1 = Kế Duyên", edit_prompt)
        self.assertIn("picture 2 = Tô Thanh Tuyết", edit_prompt)
        self.assertIn("picture 3 = location", edit_prompt)

        # Khi không có location ref -> slot 3 dùng outfit ref
        self.locs.set_reference_image(self.loc, "")
        compiled2 = director.compile([pair_shot], 1)[0]
        self.assertEqual([ref_h, ref_w, ref_outfit], compiled2["reference_images"])
        self.assertIn("outfit", compiled2["reference_roles"][2])

    def test_outfit_continuity_explicit_in_every_shot(self):
        """Trang phục từ Bible được ghi rõ vào mọi shot cho từng nhân vật và giữ nguyên nếu truyện không đổi đồ."""
        director = self._director([
            {
                "shots": [
                    {
                        "shot_index": 1, "scene_index": 1, "visual_type": "action", "population_mode": "pair",
                        "visible_character_ids": [self.husband, self.wife], "focus_character_id": self.husband,
                        "subject_en": "husband lifts wife and spins once",
                        "action_start_en": "wraps arms around her waist",
                        "action_end_en": "lifts her off the floor and spins once",
                        "location_id": self.loc, "shot_type": "medium_shot",
                    },
                    {
                        "shot_index": 2, "scene_index": 1, "visual_type": "dialogue", "population_mode": "single",
                        "visible_character_ids": [self.wife], "focus_character_id": self.wife,
                        "speaker_id": self.wife, "subject_en": "wife laughing",
                        "outfits": {self.wife: "random red dress"},  # LLM tự bịa đổi màu -> phải giữ nguyên Bible!
                        "outfit_changed": False,
                        "shot_type": "close_up",
                    },
                ]
            }
        ])
        scenes = [{
            "index": 1,
            "chunk_ids": [0, 1],
            "text": "Kế Duyên ôm nàng xoay một vòng. Nàng cười nói.",
            "audio_chunks": [
                {"id": 0, "para": 0, "display": "Kế Duyên ôm Tô Thanh Tuyết xoay một vòng.", "kind": "narration", "pause_after_ms": 300},
                {"id": 1, "para": 1, "display": "“Mau thả thiếp xuống!”", "kind": "dialogue", "dialogue": True, "speaker_id": self.wife, "pause_after_ms": 500},
            ],
        }]
        directed = director.direct(scenes, 1)
        compiled = director.compile(directed, 1)
        self.assertEqual(2, len(compiled))
        # Shot 1 có cả 2 trang phục Bible
        self.assertIn("dark ink-blue embroidered cultivator robe with silver belt", compiled[0]["positive"])
        self.assertIn("pale cyan silk hanfu with lotus embroidery", compiled[0]["positive"])
        # Shot 2 giữ nguyên trang phục Bible của vợ, bỏ qua màu áo LLM bịa
        self.assertIn("pale cyan silk hanfu with lotus embroidery", compiled[1]["positive"])
        self.assertNotIn("random red dress", compiled[1]["positive"])


class MaleIdentityAndQATests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Project(self.tmp.name, "Male Test")
        self.project.create("Male Test")
        self.chars = CharacterRegistry(self.project.characters_path)
        self.locs = LocationRegistry(self.project.locations_path)
        self.male = self.chars.upsert_from_analysis(
            {"canonical_name": "Lâm Phong", "gender": "male", "role": "main",
             "appearance_en": "sharp eyes, straight nose", "outfit_en": "navy blue hanfu"}, 1
        )
        self.female = self.chars.upsert_from_analysis(
            {"canonical_name": "Tô Tình", "gender": "female", "role": "support",
             "appearance_en": "gentle face, long black hair", "outfit_en": "white silk hanfu"}, 1
        )
        self.style = load_style("tien_hiep")
        self.art = load_art_style("donghua_3d")

    def tearDown(self):
        set_log_file(None)
        self.tmp.cleanup()

    def test_male_positive_cues_and_male_negative_prompt(self):
        prompt = self.chars.get_character_prompt(self.male, 1)
        for token in (
            "masculine handsome young man",
            "strong defined jawline",
            "thicker straight eyebrows",
            "broader shoulders",
            "flat chest",
            "Adam's apple",
            "no makeup",
            "no lipstick",
            "male hairstyle with topknot/guan",
        ):
            self.assertIn(token, prompt)

        director = SceneDirector(
            _SimpleOllama(), self.chars, self.locs, self.style, self.art,
            {"era_en": "ancient Chinese xianxia"}, {},
        )
        single_male = {
            "index": 1, "scene_index": 1, "shot_in_scene": 1, "text": "Lâm Phong rút kiếm.", "chunk_ids": [0],
            "meta": {"population_mode": "single", "visible_character_ids": [self.male], "focus_character_id": self.male,
                     "shot_type": "medium_shot", "subject_en": "Lâm Phong draws sword"},
        }
        compiled_male = director.compile([single_male], 1)[0]
        for neg_tok in ("feminine face", "woman", "girl", "makeup", "lipstick", "earrings dangling", "breasts"):
            self.assertIn(neg_tok, compiled_male["negative"])

        # Cảnh đôi nam + nữ: KHÔNG chặn "woman, girl" toàn khung nhưng vẫn giữ masculine cues cho nhân vật nam
        mixed_pair = {
            "index": 2, "scene_index": 2, "shot_in_scene": 1, "text": "Lâm Phong nhìn Tô Tình.", "chunk_ids": [1],
            "meta": {"population_mode": "pair", "visible_character_ids": [self.male, self.female],
                     "focus_character_id": self.male, "shot_type": "medium_shot", "subject_en": "pair talking"},
        }
        compiled_pair = director.compile([mixed_pair], 1)[0]
        self.assertIn("strong defined jawline", compiled_pair["positive"])
        self.assertIn("feminine man", compiled_pair["negative"])
        neg_tokens = [t.strip() for t in compiled_pair["negative"].split(",")]
        self.assertNotIn("woman", neg_tokens)
        self.assertNotIn("girl", neg_tokens)

        # Kiểm tra luật tien_hiep nhấn mạnh nam giới rõ ràng nam tính
        self.assertIn("handsome but clearly masculine", self.style["character_rules_en"])

    def test_casting_applies_male_negative_and_vlm_rejects_wrong_gender(self):
        """Casting phải đưa male negative vào chân dung nam và dùng VLM loại ứng viên sai giới tính."""
        cfg = copy.deepcopy(read_yaml(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml")))
        cfg["casting"].update({"enabled": True, "candidates": 2, "min_mentions": 1, "min_scenes": 1})
        cfg["qa"]["enabled"] = True

        # Ứng viên 1 bị VLM báo "female" -> bị loại; ứng viên 2 được VLM xác nhận "male" -> được chọn!
        ollama = _SimpleOllama([
            {"detected_gender": "female", "reason": "feminine face and lipstick"},
            {"people_count": 1, "matches_scene": 9, "anachronism": False, "deformed": False, "has_text": False},
            {"detected_gender": "male", "reason": "strong jawline, masculine build"},
            {"people_count": 1, "matches_scene": 8, "anachronism": False, "deformed": False, "has_text": False},
        ])
        studio = Studio(cfg, self.project, {"no_state_sync": True})
        studio.ollama = ollama
        studio.chars = self.chars
        studio.locs = self.locs
        studio.style = self.style
        studio.art = self.art
        rec_images = _RecordingImages()
        studio._images = rec_images

        compiled = [{
            "index": 1, "scene_index": 1, "shot_in_scene": 1, "speaker_id": self.male,
            "meta": {"visible_character_ids": [self.male], "population_mode": "single"},
        }]
        studio._casting(compiled, 1)

        # Chân dung casting nam có đủ masculine cues & male negative
        self.assertEqual(2, len(rec_images.calls))
        self.assertIn("masculine handsome young man", rec_images.calls[0]["positive"])
        self.assertIn("feminine face", rec_images.calls[0]["negative"])
        self.assertIn("earrings dangling", rec_images.calls[0]["negative"])

        # File ref.png được chọn phải là bản sao của candidate_2.png (ứng viên nam hợp lệ), không phải candidate_1!
        ref_path = self.chars.get_reference_image(self.male)
        self.assertTrue(ref_path and os.path.exists(ref_path))
        cand1 = os.path.join(self.project.refs_dir, self.male, "candidate_1.png")
        cand2 = os.path.join(self.project.refs_dir, self.male, "candidate_2.png")
        with open(ref_path, "rb") as f_ref, open(cand2, "rb") as f_c2, open(cand1, "rb") as f_c1:
            self.assertEqual(f_ref.read(), f_c2.read())
            self.assertNotEqual(open(ref_path, "rb").read(), f_c1.read())

    def test_image_qa_flags_duplicate_person_and_missing_or_extra_character(self):
        img_path = _write_dummy_png(os.path.join(self.tmp.name, "still.png"))
        scene = {
            "meta": {"population_mode": "pair", "subject_en": "two characters talking", "action_en": "arguing"},
            "character_bible": "lamphong (male); totinh (female)",
            "outfit_bible": "lamphong: navy blue hanfu; totinh: white silk hanfu",
        }
        # 1. Duplicate/cloned faces
        qa_dup = ImageQA(
            _SimpleOllama([{"people_count": 2, "matches_scene": 8, "duplicate_person": True,
                            "missing_character": False, "extra_character": False,
                            "anachronism": False, "deformed": False, "has_text": False}]),
            {"enabled": True, "min_score": 6}, self.style, {},
        )
        r_dup = qa_dup.review(img_path, scene)
        self.assertFalse(r_dup["ok"])
        self.assertTrue(any(e["code"] == "duplicate_person" for e in r_dup["errors"]))
        self.assertIn("duplicate person", r_dup["repair_directives"]["add_negative_en"])

        # 2. Missing character (pair scene only has 1 person)
        qa_miss = ImageQA(
            _SimpleOllama([{"people_count": 1, "matches_scene": 8, "duplicate_person": False,
                            "missing_character": True, "extra_character": False,
                            "anachronism": False, "deformed": False, "has_text": False}]),
            {"enabled": True, "min_score": 6}, self.style, {},
        )
        r_miss = qa_miss.review(img_path, scene)
        self.assertFalse(r_miss["ok"])
        self.assertTrue(any(e["code"] == "missing_character" for e in r_miss["errors"]))

        # 3. Extra character (single scene has 2 people)
        single_scene = {**scene, "meta": {**scene["meta"], "population_mode": "single"}}
        qa_extra = ImageQA(
            _SimpleOllama([{"people_count": 2, "matches_scene": 8, "duplicate_person": False,
                            "missing_character": False, "extra_character": True,
                            "anachronism": False, "deformed": False, "has_text": False}]),
            {"enabled": True, "min_score": 6}, self.style, {},
        )
        r_extra = qa_extra.review(img_path, single_scene)
        self.assertFalse(r_extra["ok"])
        self.assertTrue(any(e["code"] == "extra_character" for e in r_extra["errors"]))


class SingleVoiceEnforcementTests(unittest.TestCase):
    def test_single_voice_default_ignores_existing_character_voice_ids_and_overrides(self):
        """Mặc định voice_mode=single: dù characters.json cũ có voice_id hay chunk có voice, MỌI chunk vẫn dùng Ngọc Huyền."""
        cfg = read_yaml(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml"))
        self.assertEqual("single", cfg["tts"]["voice_mode"])
        self.assertEqual("Ngọc Huyền", cfg["tts"]["narrator_voice"])

        presets = [
            {"id": "Ngọc Huyền", "gender": "female", "region": "north"},
            {"id": "Anh Khôi", "gender": "male", "region": "north"},
            {"id": "Trúc Ly", "gender": "female", "region": "north"},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            reg = CharacterRegistry(os.path.join(tmp, "characters.json"))
            c1 = reg.upsert_from_analysis({"canonical_name": "Kế Duyên", "gender": "male", "role": "main", "voice_id": "Anh Khôi"}, 1)
            c2 = reg.upsert_from_analysis({"canonical_name": "Tô Thanh Tuyết", "gender": "female", "role": "support", "voice_id": "Trúc Ly"}, 1)
            reg.save()
            # Xác nhận characters.json đã lưu sẵn voice_id của dự án cũ
            self.assertEqual("Anh Khôi", reg.get_voice(c1))
            self.assertEqual("Trúc Ly", reg.get_voice(c2))

            caster = VoiceCaster(presets, mode="single", overrides={c1: "Anh Khôi", c2: "Trúc Ly"})
            self.assertEqual(NARRATOR_VOICE, caster.cast_character(c1, reg))
            self.assertEqual(NARRATOR_VOICE, caster.cast_character(c2, reg))

            seen_voices = []

            class _FakeTTS:
                backend = "vieneu"
                sample_rate = 48000
                default_voice = NARRATOR_VOICE

                def synthesize_batch(self, texts, voices=None, **kwargs):
                    seen_voices.extend(voices or [])
                    t = np.linspace(0, 0.6, int(48000 * 0.6), endpoint=False)
                    wav = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
                    return [(wav, 48000) for _ in texts]

            class _NoASR:
                enabled = False
                ignore_terms = []

            builder = AudioBuilder(_FakeTTS(), _NoASR(), {"backend": "vieneu", "voice_mode": "single"}, {"enabled": False}, tmp)
            chunks = [
                {"id": 0, "para": 0, "display": "Trời mưa.", "tts": "Trời mưa.", "pause_after_ms": 200, "kind": "narration"},
                {"id": 1, "para": 1, "display": "Xin chào!", "tts": "Xin chào!", "pause_after_ms": 200,
                 "kind": "dialogue", "speaker_id": c1, "voice": "Anh Khôi"},
                {"id": 2, "para": 2, "display": "Ta đây.", "tts": "Ta đây.", "pause_after_ms": 200,
                 "kind": "dialogue", "speaker_id": c2, "voice": "Trúc Ly"},
                {"id": 3, "para": 3, "display": "Hắn nghĩ thầm.", "tts": "Hắn nghĩ thầm.", "pause_after_ms": 200,
                 "kind": "inner_thought", "speaker_id": c1},
            ]
            tl = builder.build(
                chunks, None, None, "fp-single",
                os.path.join(tmp, "ch.wav"), os.path.join(tmp, "tl.json"),
                voice_resolver=caster, registry=reg,
            )
            self.assertEqual({NARRATOR_VOICE}, set(seen_voices))
            self.assertEqual({NARRATOR_VOICE}, {c["voice"] for c in tl["chunks"]})


class ShotSplittingAndMotionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.chars = CharacterRegistry(os.path.join(self.tmp.name, "characters.json"))
        self.locs = LocationRegistry(os.path.join(self.tmp.name, "locations.json"))
        self.a = self.chars.upsert_from_analysis(
            {"canonical_name": "Kế Duyên", "gender": "male", "role": "main",
             "appearance_en": "young man, black hair", "outfit_en": "grey linen robe"}, 1
        )
        self.b = self.chars.upsert_from_analysis(
            {"canonical_name": "Tô Thanh Tuyết", "gender": "female", "role": "support",
             "appearance_en": "delicate woman, jade hairpin", "outfit_en": "blue silk hanfu"}, 1
        )
        self.loc = self.locs.upsert({"name": "Hồ Nước", "description_en": "misty lotus lake at dawn"}, 1)
        self.style = load_style("tien_hiep")
        self.art = load_art_style("donghua_3d")

    def tearDown(self):
        set_log_file(None)
        self.tmp.cleanup()

    def test_shot_splitting_dialogue_isolation_and_duration_alignment(self):
        """Tách cảnh thành shot 2-6s, thoại quay riêng người nói, shot > 5s tách nhiều keyframe, tổng thời lượng khớp timeline."""
        responses = [{
            "shots": [
                {
                    "shot_index": 1, "scene_index": 1, "visual_type": "action", "population_mode": "single",
                    "visible_character_ids": [self.a], "focus_character_id": self.a,
                    "subject_en": "Kế Duyên striding along the misty lakeside",
                    "action_start_en": "steps onto wooden pier holding bamboo rod",
                    "action_end_en": "swings rod forward to cast line across water",
                    "action_en": "strides onto the wooden pier and casts the bamboo rod across the lake",
                    "action_beats_en": [
                        "steps decisively onto the wooden pier lifting the bamboo rod",
                        "swings the rod forward in a clean arc sending the line across the water",
                    ],
                    "location_id": self.loc, "shot_type": "wide_shot", "camera_motion_en": "tracking pan right",
                },
                {
                    "shot_index": 2, "scene_index": 1, "visual_type": "dialogue", "population_mode": "pair",  # LLM lỡ chọn pair
                    "visible_character_ids": [self.a, self.b], "speaker_id": self.b, "listener_id": self.a,
                    "subject_en": "Tô Thanh Tuyết calling out excitedly",
                    "action_en": "gestures toward the rippling water while speaking",
                    "shot_type": "wide_shot",  # LLM lỡ chọn wide_shot -> phải ép thành medium_shot/close_up cho thoại!
                },
            ]
        }]
        director = SceneDirector(
            _SimpleOllama(responses), self.chars, self.locs, self.style, self.art,
            {"era_en": "ancient Chinese xianxia"},
            {"shot_min_seconds": 2.0, "shot_target_seconds": 4.0, "shot_max_seconds": 5.0, "enable_reaction_shots": True},
        )
        scene = {
            "index": 1,
            "chunk_ids": [0, 1],
            "text": "Kế Duyên bước ra bến gỗ vung cần câu. “Phu quân, cá lớn cắn câu rồi kìa!”",
            "audio_chunks": [
                {"id": 0, "para": 0, "display": "Kế Duyên bước ra bến gỗ vung cần câu thật mạnh ra giữa hồ.", "kind": "narration", "pause_after_ms": 300},
                {"id": 1, "para": 1, "display": "“Phu quân, cá lớn cắn câu rồi kìa, mau kéo lên nhanh kẻo nó chạy mất!”",
                 "kind": "dialogue", "dialogue": True, "speaker_id": self.b, "pause_after_ms": 500},
            ],
        }
        directed = director.direct([scene], 1)
        # 1 cảnh có 2 shot ban đầu (1 narration + 1 dialogue)
        self.assertEqual(2, len(directed[0]["shots"]))
        dlg_shot = directed[0]["shots"][1]
        # Shot thoại luôn quay NGƯỜI NÓI (single, medium_shot hoặc close_up)
        self.assertEqual("single", dlg_shot["meta"]["population_mode"])
        self.assertEqual([self.b], dlg_shot["meta"]["visible_character_ids"])
        self.assertEqual(self.b, dlg_shot["meta"]["speaker_id"])
        self.assertIn(dlg_shot["meta"]["shot_type"], ("medium_shot", "close_up"))

        # Giả lập timeline thực tế: chunk 0 dài 8.4s (>5s), chunk 1 dài 7.6s (>5s), tổng 16.0s
        timeline = {
            "total_duration_ms": 16000,
            "total_duration_sec": 16.0,
            "chunks": [
                {"id": 0, "start_ms": 0, "end_ms": 8400, "kind": "narration", "speaker_id": None},
                {"id": 1, "start_ms": 8400, "end_ms": 16000, "kind": "dialogue", "speaker_id": self.b},
            ],
        }
        aligned = director.align_shots_to_timeline(directed, timeline, 1)
        # Cả 2 shot > 5s đều được tách thành nhiều shot <= 5s với keyframe mới
        self.assertEqual(4, len(aligned))
        self.assertTrue(all(sh["duration"] <= 5.0 + 1e-6 for sh in aligned))
        # Tổng thời lượng mọi shot khớp chính xác timeline audio (0..16000 ms, không khe hở)
        self.assertEqual(0, aligned[0]["start_ms"])
        self.assertEqual(16000, aligned[-1]["end_ms"])
        for prev_sh, cur_sh in zip(aligned, aligned[1:]):
            self.assertEqual(prev_sh["end_ms"], cur_sh["start_ms"])
        self.assertAlmostEqual(16.0, sum(sh["duration"] for sh in aligned), places=3)

        # Shot thoại dài có listener_id -> shot cuối là reaction shot của người nghe (Kế Duyên, không S2V)
        self.assertEqual("dialogue", aligned[2]["meta"]["shot_role"])
        self.assertEqual(self.b, aligned[2]["meta"]["speaker_id"])
        self.assertEqual("reaction", aligned[3]["meta"]["shot_role"])
        self.assertEqual([self.a], aligned[3]["meta"]["visible_character_ids"])
        self.assertIsNone(aligned[3]["meta"]["speaker_id"])

        # Motion prompt phải cụ thể, giàu động từ hành động (không dùng chuỗi rập khuôn "breathing, hair and cloth moving")
        compiled = director.compile(aligned, 1)
        self.assertNotIn("breathing, hair and cloth moving", compiled[0]["motion_prompt"].lower())
        self.assertIn("bamboo rod", compiled[0]["motion_prompt"].lower())

    def test_wan_motion_settings_tuned_and_dynamic_frames(self):
        """Kiểm tra cấu hình Wan 2.2 đã tinh chỉnh (6 steps, shift 8.0, low LoRA 0.85, dynamic frames, reanchor mặc định)."""
        cfg = read_yaml(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml"))["motion"]
        self.assertTrue(cfg["continuity"]["reanchor_each_clip"])
        gen = MotionGenerator(ComfyClient("http://fake"), {**cfg, "model": "wan22_14b"})
        graph = gen.build("shot.png", "action prompt", "neg", 42)
        self.assertEqual(6, graph["17"]["inputs"]["steps"])
        self.assertEqual(3, graph["17"]["inputs"]["end_at_step"])
        self.assertEqual(8.0, graph["14"]["inputs"]["shift"])
        self.assertAlmostEqual(1.0, graph["12"]["inputs"]["strength_model"])
        self.assertAlmostEqual(1.0, graph["13"]["inputs"]["strength_model"])

        # Dynamic frames cho shot ngắn 2.5s vs 5.0s (luôn thỏa 4k+1)
        f_short = gen.frames_for_seconds(2.5)
        f_long = gen.frames_for_seconds(5.0)
        self.assertEqual(0, (f_short - 1) % 4)
        self.assertEqual(0, (f_long - 1) % 4)
        self.assertLess(f_short, f_long)
        self.assertEqual(81, f_long)


if __name__ == "__main__":
    unittest.main()
