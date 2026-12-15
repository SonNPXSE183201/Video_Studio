"""Unit & integration tests cho kịch bản đạo diễn ngoài (Chuong_XXXX.director.json)."""
import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from core.character_registry import CharacterRegistry
from core.director_script import (
    build_director_pack,
    convert_director_script,
    load_and_validate_director_script,
    validate_director_script,
)
from core.drive_sync import DriveSync
from core.location_registry import LocationRegistry
from core.pipeline import Studio
from core.project import Project
from core.prop_registry import PropRegistry
from core.scene_director import ANTI_DUPLICATE_NEGATIVE, SceneDirector
from core.style import load_art_style, load_style
from core.text_processor import clean_paragraphs
from core.utils import read_json, read_yaml, set_log_file, write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLE_CHAPTER_RAW = """NGUYÊN TÁC: Thử nghiệm
Chương 1: Khởi đầu bên hồ

Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.

“Kế tiên sinh hôm nay câu được gì không?”
Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.

【Đinh! Hệ thống kích hoạt thành công.】
"""


def _make_bible(project: Project):
    write_json(
        project.characters_path,
        {
            "keduyen": {
                "ten_chuan": "Kế Duyên",
                "vai_tro": "main",
                "role": "main",
                "gioi_tinh": "male",
                "age_group": "young",
                "tuoi_en": "early 20s",
                "ten_goi_khac": ["Kế tiên sinh"],
                "ngoai_hinh_en": "handsome young cultivator, black topknot hair, calm clear eyes",
                "outfit_states": [
                    {
                        "outfit_id": "grey_robe_ch1",
                        "description_en": "weathered grey-blue linen cultivator hanfu robe with wide sleeves",
                        "valid_from_ch": 1,
                        "valid_to_ch": None,
                        "ref_image_path": "",
                    }
                ],
                "anh_tham_chieu": "",
            },
            "hoanglaodau": {
                "ten_chuan": "Hoàng lão đầu",
                "vai_tro": "support",
                "role": "support",
                "gioi_tinh": "male",
                "age_group": "elder",
                "tuoi_en": "elderly man in his 60s",
                "ten_goi_khac": ["Hoàng lão"],
                "ngoai_hinh_en": "weathered old fisherman, bald head, friendly wrinkles",
                "outfit_states": [
                    {
                        "outfit_id": "hemp_ch1",
                        "description_en": "worn brown coarse hemp jacket and cloth trousers",
                        "valid_from_ch": 1,
                        "valid_to_ch": None,
                        "ref_image_path": "",
                    }
                ],
                "anh_tham_chieu": "",
            },
        },
    )
    write_json(
        project.locations_path,
        {
            "tangdauthi": {
                "name": "Tằng Đầu Thị",
                "aliases": ["hồ Tằng Đầu Thị"],
                "description_en": "ancient lakeside market town with timber tiled houses and stone embankment",
                "ref_image_path": "",
                "location_states": [],
                "first_seen_chapter": 1,
            }
        },
    )
    write_json(
        project.props_path,
        {
            "cancautruc": {
                "name": "Cần câu trúc",
                "aliases": [],
                "category": "artifact",
                "visual_en": "weathered bamboo fishing rod with fine white silk line",
                "ref_image_path": "",
                "ownership": [{"owner_char_id": "keduyen", "valid_from_ch": 1, "valid_to_ch": None}],
                "first_seen_chapter": 1,
            }
        },
    )
    return (
        CharacterRegistry(project.characters_path),
        LocationRegistry(project.locations_path),
        PropRegistry(project.props_path),
    )


def _valid_script() -> dict:
    return {
        "schema_version": 1,
        "chapter": 1,
        "title": "Chương 1: Khởi đầu bên hồ",
        "summary_vi": "Kế Duyên đi dạo bên hồ lúc hoàng hôn, trò chuyện với Hoàng lão đầu và kích hoạt hệ thống.",
        "characters_present": ["keduyen", "hoanglaodau"],
        "location_ids": ["tangdauthi"],
        "props_present": ["cancautruc"],
        "outfit_by_character": {
            "keduyen": "grey_robe_ch1",
            "hoanglaodau": "hemp_ch1",
        },
        "scenes": [
            {
                "scene_index": 1,
                "location_id": "tangdauthi",
                "text": (
                    "Chương 1: Khởi đầu bên hồ\n"
                    "Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. "
                    "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá."
                ),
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
                        "location_state_en": "dusk, thin mist drifting across dark lake water, warm amber lantern glow",
                        "shot_type": "wide_shot",
                        "camera_motion_en": "slow sweeping crane pan across the misty lake",
                        "action_start_en": "golden twilight mist lingers across the calm lake surface",
                        "action_end_en": "evening breeze ripples the dark water as timber eaves glow warmer",
                        "expression_en": "",
                        "image_prompt_en": "Sweeping establishing view of ancient lakeside market town Tang Dau Thi at dusk with misty water and warm lanterns",
                        "motion_prompt_en": "Silver mist curls dynamically across the lake surface while water ripples shimmer with amber lantern reflections",
                        "lipsync": False,
                        "continuity_note": "Opening establishing shot at dusk",
                        "motion": "still",
                    },
                    {
                        "shot_index": 2,
                        "text": "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
                        "kind": "action",
                        "speaker_id": "narrator",
                        "visible_character_ids": ["keduyen"],
                        "population_mode": "single",
                        "positions_en": "Ke Duyen center-left walking right along the stone embankment",
                        "eyeline_en": "looking calmly forward along the misty shoreline",
                        "outfits_en": {"keduyen": "grey_robe_ch1"},
                        "props_en": [
                            {
                                "prop_id": "cancautruc",
                                "name_en": "weathered bamboo fishing rod",
                                "state_en": "balanced casually over right shoulder with silk line swaying",
                            }
                        ],
                        "location_id": "tangdauthi",
                        "location_state_en": "dusk, thin lakeside mist, warm orange lantern glow along stone embankment",
                        "shot_type": "medium_shot",
                        "camera_motion_en": "smooth lateral tracking shot moving beside him",
                        "action_start_en": "steps forward onto mossy flagstones resting bamboo rod on his shoulder",
                        "action_end_en": "swings his wide linen sleeve smoothly as he turns toward the lakeside path",
                        "expression_en": "serene poised smile, composed eyes",
                        "image_prompt_en": "Young masculine cultivator Ke Duyen strolling along the stone lakeside path of Tang Dau Thi at dusk carrying a bamboo fishing rod",
                        "motion_prompt_en": "He strides briskly along the stone embankment, wide hanfu sleeves sweeping back dynamically as mist swirls around his boots",
                        "lipsync": False,
                        "continuity_note": "Same Tang Dau Thi dusk setting from shot 1",
                        "motion": "wan",
                    },
                ],
            },
            {
                "scene_index": 2,
                "location_id": "tangdauthi",
                "text": (
                    "“Kế tiên sinh hôm nay câu được gì không?”\n"
                    "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.\n"
                    "【Đinh! Hệ thống kích hoạt thành công.】"
                ),
                "shots": [
                    {
                        "shot_index": 1,
                        "text": "“Kế tiên sinh hôm nay câu được gì không?”",
                        "kind": "dialogue",
                        "speaker_id": "hoanglaodau",
                        "visible_character_ids": ["hoanglaodau"],
                        "population_mode": "single",
                        "positions_en": "Hoang Lao Dau centered facing slightly left toward Ke Duyen",
                        "eyeline_en": "looking warmly off-camera left toward Ke Duyen",
                        "outfits_en": {"hoanglaodau": "hemp_ch1"},
                        "props_en": "wooden tobacco pipe held up in his right hand with thin smoke curling",
                        "location_id": "tangdauthi",
                        "location_state_en": "dusk, warm lantern glow from riverside stalls",
                        "shot_type": "close_up",
                        "camera_motion_en": "slow push-in toward his face",
                        "action_start_en": "lifts his wooden pipe with a jovial grin",
                        "action_end_en": "nods warmly while gesturing toward the embankment",
                        "expression_en": "friendly inquisitive smile, bright animated eyes",
                        "image_prompt_en": "Close-up of elderly fisherman Hoang Lao Dau near a lit wooden stall at Tang Dau Thi calling out warmly",
                        "motion_prompt_en": "He raises his chin and speaks expressively, hand gesturing briskly with the pipe as smoke drifts upward",
                        "lipsync": True,
                        "continuity_note": "Same dusk embankment cutting to Hoang Lao Dau speaking",
                    },
                    {
                        "shot_index": 2,
                        "text": "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
                        "kind": "inner_thought",
                        "speaker_id": "keduyen",
                        "visible_character_ids": ["keduyen"],
                        "population_mode": "single",
                        "positions_en": "Ke Duyen right-of-center in side profile facing left across the lake",
                        "eyeline_en": "gazing intently across the misty water in thought",
                        "outfits_en": {"keduyen": "grey_robe_ch1"},
                        "props_en": "bamboo fishing rod gripped upright in right hand",
                        "location_id": "tangdauthi",
                        "location_state_en": "dusk, glowing amber twilight rim light over dark water",
                        "shot_type": "profile",
                        "camera_motion_en": "subtle orbital arc around his side profile",
                        "action_start_en": "stands poised with fingers resting on the bamboo shaft, eyes narrowing",
                        "action_end_en": "tightens his grip on the rod and lifts his gaze toward the horizon",
                        "expression_en": "quietly calculating, focused dark eyes, lips firmly closed",
                        "image_prompt_en": "Side profile shot of young masculine cultivator Ke Duyen reflecting silently beside the misty lake at dusk",
                        "motion_prompt_en": "His eyes narrow subtly in thought as wind whips his wide robes and loose black hair strands across the twilight glow",
                        "lipsync": False,
                        "continuity_note": "Same Ke Duyen outfit and dusk lighting; lips closed for inner thought",
                    },
                    {
                        "shot_index": 3,
                        "text": "【Đinh! Hệ thống kích hoạt thành công.】",
                        "kind": "system_voice",
                        "speaker_id": "system",
                        "visible_character_ids": [],
                        "population_mode": "none",
                        "positions_en": "",
                        "eyeline_en": "",
                        "outfits_en": {},
                        "props_en": "faint pale-gold spiritual qi ripple radiating over carved jade pendant",
                        "location_id": "tangdauthi",
                        "location_state_en": "dusk, subtle golden qi light illuminating carved jade against dark timber",
                        "shot_type": "insert",
                        "camera_motion_en": "tight macro push-in on the glowing jade",
                        "action_start_en": "still carved jade surface catches dusk light",
                        "action_end_en": "soft golden qi threads pulse outward from the carved runes into the evening air",
                        "expression_en": "",
                        "image_prompt_en": "Tight macro insert of an ancient carved jade pendant awakening with restrained golden spiritual qi wisps in warm dusk light, no people, no interface",
                        "motion_prompt_en": "Golden spiritual qi wisps swirl gracefully out from the engraved jade grooves as dust motes flare brightly in the dim dusk air",
                        "lipsync": False,
                        "continuity_note": "Physical xianxia effect for system activation without game UI",
                        "motion": "wan",
                    },
                ],
            },
        ],
    }


class _NeverCallOllama:
    model = "forbidden-ollama"
    vision_model = "forbidden-vlm"
    host = "http://127.0.0.1:11434"

    def health(self):
        return False

    def has_model(self, name):
        return False

    def unload_all(self):
        pass

    def generate_json(self, *args, **kwargs):
        raise AssertionError("Không được gọi Ollama khi kịch bản đạo diễn ngoài hợp lệ!")


class _StubAudioTTS:
    backend = "vieneu"
    sample_rate = 24000

    def list_voices(self):
        return [{"id": "Ngọc Huyền", "gender": "female", "region": "north", "style": "natural"}]

    def unload(self):
        pass

    def synthesize(self, text, ref_audio=None, ref_text=None, seed=1234, voice=None):
        dur = max(0.7, min(1.5, len(text) / 35.0))
        sr = self.sample_rate
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        wave = (0.15 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return wave, sr


class _NoopASR:
    enabled = False

    def set_ignore_terms(self, terms):
        pass

    def unload(self):
        pass


class _StubComfy:
    host = "fake"

    def health(self):
        return True

    def free_memory(self):
        pass


class _StubImages:
    active_workflow = "qwen_image_edit"
    edit_enabled = True

    def __init__(self):
        self.calls = []

    def settings_fingerprint(self):
        return {"stub": 1}

    def generate(self, positive, negative, seed, output_path, refs=None, ref_roles=None, width=None, height=None):
        from PIL import Image

        self.calls.append({"output": output_path, "positive": positive, "negative": negative, "refs": refs})
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.new("RGB", (128, 72), (90, 120, 150)).save(output_path)
        return output_path


class _StubMotion:
    ready = True
    s2v_ready = True
    model = "wan22_14b"

    def __init__(self):
        self.chain_calls = []
        self.s2v_calls = []

    def settings_fingerprint(self):
        return {"stub_motion": 1}

    def s2v_fingerprint(self):
        return {"stub_s2v": 1}

    def clips_needed(self, seconds):
        return 1

    def generate_chain(self, image_path, prompts, negative, seed, seconds, output_path, reanchor=True):
        self.chain_calls.append({"output": output_path, "seconds": seconds, "prompts": prompts})
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as h:
            h.write(b"fake-i2v")
        return True

    def generate_s2v(self, image_path, audio_path, prompt, negative, seed, output_path):
        self.s2v_calls.append({"output": output_path, "audio": audio_path, "prompt": prompt})
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as h:
            h.write(b"fake-s2v")
        return True


class DirectorScriptValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.project = Project(self.tmp.name, "Kiểm thử Đạo diễn")
        self.project.create("Kiểm thử Đạo diễn")
        self.chars, self.locs, self.props = _make_bible(self.project)
        self.paragraphs = clean_paragraphs(SAMPLE_CHAPTER_RAW)

    def test_valid_script_passes_and_compiles_with_style_refs_gender_and_antidup(self):
        script = _valid_script()
        res = validate_director_script(script, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertTrue(res.ok, f"Lỗi không mong muốn: {res.errors}")
        self.assertEqual([], res.warnings)
        self.assertEqual(2, res.stats["scenes"])
        self.assertEqual(5, res.stats["shots"])
        self.assertEqual(1, res.stats["lipsync_shots"])

        # Tạo ảnh ref giả cho keduyen để kiểm chứng resolve_references trong compile()
        ref_path = os.path.join(self.project.refs_dir, "keduyen", "ref.png")
        os.makedirs(os.path.dirname(ref_path), exist_ok=True)
        with open(ref_path, "wb") as h:
            h.write(b"PNG")
        self.chars.set_reference_image("keduyen", "refs/keduyen/ref.png")

        directed, chunks = convert_director_script(
            script, self.paragraphs, 1, self.chars, self.locs, self.props
        )
        self.assertEqual(2, len(directed))
        self.assertEqual(5, sum(len(s["shots"]) for s in directed))
        self.assertGreaterEqual(len(chunks), 5)

        style = load_style("tien_hiep")
        art = load_art_style("donghua_3d")
        director = SceneDirector(
            _NeverCallOllama(), self.chars, self.locs, style, art,
            {"title": "Test", "genre": "tien_hiep", "art_style": "donghua_3d"},
            {}, self.props,
        )
        compiled = director.compile(directed, 1)
        self.assertEqual(5, len(compiled))

        # Shot 1: narration empty wide, motion=still -> motion_override=False
        s1 = compiled[0]
        self.assertFalse(s1["motion_override"])
        self.assertIn("no people at all", s1["positive"].lower())
        self.assertIn("donghua", s1["positive"].lower())
        self.assertIn(ANTI_DUPLICATE_NEGATIVE, s1["negative"])

        # Shot 2: action single keduyen, outfit_id resolved, masculine cues, ref attached, motion=wan -> True
        s2 = compiled[1]
        self.assertTrue(s2["motion_override"])
        self.assertIn("weathered grey-blue linen cultivator hanfu robe", s2["positive"])
        self.assertIn("masculine handsome young man", s2["positive"])
        self.assertIn("feminine face", s2["negative"])
        self.assertEqual([os.path.normpath(ref_path)], s2["reference_images"])
        self.assertIn("dusk, thin lakeside mist", s2["positive"])

        # Shot 3: dialogue lipsync=true -> speaker_id set & speech_prompt generated
        s3 = compiled[2]
        self.assertEqual("hoanglaodau", s3["speaker_id"])
        self.assertTrue(bool(s3["speech_prompt"]))
        self.assertIsNone(s3["motion_override"])

        # Shot 4: inner_thought profile -> mapped to profile_shot, lipsync=false -> speaker_id None, no speech_prompt
        s4 = compiled[3]
        self.assertEqual("profile_shot", s4["meta"]["shot_type"])
        self.assertIn("SIDE PROFILE shot", s4["positive"])
        self.assertIsNone(s4["speaker_id"])
        self.assertEqual("", s4["speech_prompt"])
        # Nhưng audio chunk vẫn nhớ speaker_id = keduyen để VoiceCaster dùng nếu per_character
        self.assertEqual("keduyen", s4["audio_chunks"][0]["speaker_id"])
        self.assertEqual("inner_thought", s4["audio_chunks"][0]["kind"])

        # Shot 5: system_voice -> insert empty, no speaker
        s5 = compiled[4]
        self.assertEqual("system", s5["audio_chunks"][0]["kind"])
        self.assertIsNone(s5["speaker_id"])

    def test_bad_bible_ids_rejected_with_vietnamese_errors(self):
        script = _valid_script()
        script["characters_present"].append("nguoi_la_khong_ton_tai")
        script["location_ids"].append("dia_diem_ao")
        script["scenes"][0]["shots"][1]["location_id"] = "dia_diem_ao"
        script["scenes"][0]["shots"][1]["props_en"][0]["prop_id"] = "dao_cu_ao"
        script["scenes"][1]["shots"][0]["speaker_id"] = "ke_nao_do"

        res = validate_director_script(script, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res.ok)
        joined = "\n".join(res.errors)
        self.assertIn("nguoi_la_khong_ton_tai", joined)
        self.assertIn("dia_diem_ao", joined)
        self.assertIn("dao_cu_ao", joined)
        self.assertIn("ke_nao_do", joined)

    def test_text_mismatch_detected_at_chapter_and_scene_level(self):
        # 1) Thiếu chữ ở cuối chương
        script1 = _valid_script()
        script1["scenes"][1]["text"] = "“Kế tiên sinh hôm nay câu được gì không?”\nKế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ."
        script1["scenes"][1]["shots"] = script1["scenes"][1]["shots"][:2]
        res1 = validate_director_script(script1, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res1.ok)
        self.assertTrue(any("thiếu" in e and "văn bản chương" in e for e in res1.errors), res1.errors)

        # 2) Ghép shots trong cảnh không khớp scene.text
        script2 = _valid_script()
        script2["scenes"][0]["shots"][1]["text"] = "Kế Duyên cầm kiếm, bước nhanh."
        res2 = validate_director_script(script2, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res2.ok)
        self.assertTrue(any("không khớp liên tiếp" in e for e in res2.errors), res2.errors)

        # 3) Khác khoảng trắng / xuống dòng / dấu kiểm duyệt vẫn khớp nhờ clean_paragraphs
        script3 = _valid_script()
        script3["scenes"][0]["shots"][0]["text"] = (
            "Chương 1: Khởi đầu bên hồ   Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi."
        )
        res3 = validate_director_script(script3, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertTrue(res3.ok, res3.errors)

    def test_director_semantic_rules_enforced(self):
        # 1) Suy nghĩ nội tâm vẽ người lạ (hoanglaodau thay vì keduyen) + bật lipsync
        script = _valid_script()
        thought = script["scenes"][1]["shots"][1]
        thought["visible_character_ids"] = ["hoanglaodau"]
        thought["outfits_en"] = {"hoanglaodau": "hemp_ch1"}
        thought["lipsync"] = True
        res = validate_director_script(script, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res.ok)
        joined = "\n".join(res.errors)
        self.assertIn("không được vẽ người lạ", joined)
        self.assertIn("lipsync: true", joined)

        # 2) 3 shot liên tiếp dùng cùng shot_type
        script2 = _valid_script()
        script2["scenes"][0]["shots"][0]["shot_type"] = "medium_shot"
        script2["scenes"][0]["shots"][1]["shot_type"] = "medium_shot"
        script2["scenes"][1]["shots"][0]["shot_type"] = "medium_shot"
        res2 = validate_director_script(script2, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res2.ok)
        self.assertTrue(any("3 shot liên tiếp" in e for e in res2.errors), res2.errors)

        # 3) Thoại không hiển thị người nói
        script3 = _valid_script()
        dlg = script3["scenes"][1]["shots"][0]
        dlg["visible_character_ids"] = ["keduyen"]
        dlg["outfits_en"] = {"keduyen": "grey_robe_ch1"}
        res3 = validate_director_script(script3, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res3.ok)
        self.assertTrue(any("phải hiển thị người nói" in e for e in res3.errors), res3.errors)

        # 4) Đổi trang phục không có outfit_changed -> cảnh báo tiếng Việt
        script4 = _valid_script()
        script4["scenes"][0]["shots"][1]["outfits_en"]["keduyen"] = "crimson embroidered battle armor"
        res4 = validate_director_script(script4, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertTrue(res4.ok, res4.errors)
        self.assertTrue(any("trang phục" in w for w in res4.warnings), res4.warnings)


class PipelineExternalDirectorTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def _make_studio(self, tmp, extra_cfg=None, options=None):
        cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
        cfg["upload"]["enabled"] = False
        cfg["qa"]["enabled"] = False
        cfg["casting"]["enabled"] = False
        cfg["motion"]["still_establishing"] = False
        if extra_cfg:
            for k, v in extra_cfg.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        project = Project(tmp, "Tu Tien Test")
        project.create("Tu Tien Test")
        series = project.load_series()
        series["genre"] = "tien_hiep"
        series["themes"] = []
        series["art_style"] = "donghua_3d"
        project.save_series(series)
        _make_bible(project)
        ch_path = os.path.join(project.chapters_dir, "Chuong_0001.txt")
        with open(ch_path, "w", encoding="utf-8") as h:
            h.write(SAMPLE_CHAPTER_RAW)

        opts = {"no_state_sync": True}
        if options:
            opts.update(options)
        studio = Studio(cfg, project, opts)
        studio.ollama = _NeverCallOllama()
        studio.comfy = _StubComfy()
        studio.tts = _StubAudioTTS()
        studio.asr = _NoopASR()
        from core.audio_builder import AudioBuilder
        studio.audio = AudioBuilder(studio.tts, studio.asr, cfg["tts"], cfg["asr"], project.cache_dir)
        studio._images = _StubImages()
        studio._motion = _StubMotion()
        studio.ensure_series()
        return studio, project, ch_path

    def test_pipeline_uses_external_script_skips_ollama_and_tracks_fingerprint(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            studio, project, ch_path = self._make_studio(tmp, options={"until": "motion"})
            script_path = project.director_script_path(1)
            write_json(script_path, _valid_script())

            buf = io.StringIO()
            with redirect_stdout(buf):
                studio.process_chapter(1, ch_path)
            out = buf.getvalue()
            self.assertIn(f"[Đạo diễn] Dùng kịch bản đạo diễn ngoài: {script_path}", out)

            work = project.chapter_dir(1)
            scenes_data = read_json(os.path.join(work, "scenes.json"))
            self.assertEqual("external", scenes_data["source"])
            fp1 = scenes_data["fp"]

            # Thời lượng shot lấy trực tiếp từ TTS chunk timing trong timeline.json
            timeline = read_json(os.path.join(work, "audio", "timeline.json"))
            prompts = read_json(os.path.join(work, "prompts.json"))
            self.assertEqual(5, len(prompts))
            self.assertEqual(0, prompts[0]["start_ms"])
            self.assertEqual(timeline["total_duration_ms"], prompts[-1]["end_ms"])
            for p in prompts:
                self.assertGreater(p["duration"], 0.5)

            # Motion: shot 1 đặt motion="still" -> bỏ qua Wan; shot 3 lipsync=true -> S2V; shot 2,4,5 -> I2V
            self.assertEqual(1, len(studio._motion.s2v_calls))
            self.assertIn("scene_0002_shot_01", studio._motion.s2v_calls[0]["output"])
            chain_outputs = [os.path.basename(c["output"]) for c in studio._motion.chain_calls]
            self.assertNotIn("scene_0001_shot_01.mp4", chain_outputs)
            self.assertIn("scene_0001_shot_02.mp4", chain_outputs)
            self.assertIn("scene_0002_shot_02.mp4", chain_outputs)
            self.assertIn("scene_0002_shot_03.mp4", chain_outputs)

            # Đổi nội dung kịch bản -> fingerprint đổi & scenes.json được cập nhật
            edited = _valid_script()
            edited["scenes"][0]["shots"][0]["camera_motion_en"] = "slow dramatic aerial pull-back over the misty lake"
            write_json(script_path, edited)
            studio.process_chapter(1, ch_path)
            scenes_data2 = read_json(os.path.join(work, "scenes.json"))
            self.assertNotEqual(fp1, scenes_data2["fp"])

    def test_pilot_mode_and_chapter_folder_lookup(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            studio, project, ch_path = self._make_studio(tmp, options={"until": "images", "max_scenes": 1})
            # Đặt file ở thư mục chapters/ (như khi kéo từ Drive input/) thay vì director/
            ch_script = os.path.join(project.chapters_dir, "Chuong_0001.director.json")
            write_json(ch_script, _valid_script())
            self.assertEqual(ch_script, project.find_director_script(1, ch_path))

            studio.process_chapter(1, ch_path)
            work = project.chapter_dir(1)
            pilot_scenes = read_json(os.path.join(work, "scenes_pilot_1.json"))
            self.assertEqual(1, len(pilot_scenes["scenes"]))
            pilot_prompts = read_json(os.path.join(work, "prompts_pilot_1.json"))
            self.assertEqual(2, len(pilot_prompts))  # Cảnh 1 có 2 shot

    def test_invalid_script_respects_external_required_and_falls_back_otherwise(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 1) external_required=True -> raise RuntimeError thay vì gọi Ollama
            studio_req, project_req, ch_path_req = self._make_studio(
                tmp, extra_cfg={"director": {"external_required": True}}, options={"until": "direct"}
            )
            bad = _valid_script()
            bad["schema_version"] = 99
            write_json(project_req.director_script_path(1), bad)
            with self.assertRaises(RuntimeError) as ctx:
                studio_req.process_chapter(1, ch_path_req)
            self.assertIn("không hợp lệ", str(ctx.exception))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 2) external_required=False -> ghi lỗi và lùi về Ollama (ở đây require("ollama") báo Ollama không chạy)
            studio_fb, project_fb, ch_path_fb = self._make_studio(
                tmp, extra_cfg={"director": {"external_required": False}}, options={"until": "direct"}
            )
            bad = _valid_script()
            bad["scenes"][0]["shots"][0]["location_id"] = "sai_id"
            write_json(project_fb.director_script_path(1), bad)
            buf = io.StringIO()
            with redirect_stdout(buf):
                with self.assertRaises(RuntimeError) as ctx:
                    studio_fb.process_chapter(1, ch_path_fb)
            self.assertIn("ollama", str(ctx.exception).lower())
            self.assertIn("Quay lại dùng đạo diễn Ollama", buf.getvalue())


class DriveSyncDirectorJsonTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def test_pull_chapters_pulls_director_json_in_mount_and_rclone_modes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 1) Mount mode
            mount_root = os.path.join(tmp, "drive", "AI_Video_Studio")
            input_dir = os.path.join(mount_root, "Phàm Nhân", "input")
            os.makedirs(input_dir, exist_ok=True)
            with open(os.path.join(input_dir, "Chuong_0001.txt"), "w", encoding="utf-8") as h:
                h.write("Chương 1")
            with open(os.path.join(input_dir, "Chuong_0001.director.json"), "w", encoding="utf-8") as h:
                h.write('{"schema_version": 1}')
            with open(os.path.join(input_dir, "notes.json"), "w", encoding="utf-8") as h:
                h.write('{"ignore": true}')

            ds_mount = DriveSync(
                {"enabled": True, "backend": "mount", "mount_path": mount_root},
                os.path.join(tmp, "mount.log"),
            )
            proj_dir = os.path.join(tmp, "proj_mount")
            self.assertTrue(ds_mount.pull_chapters(proj_dir, "Phàm Nhân"))
            self.assertTrue(os.path.isfile(os.path.join(proj_dir, "chapters", "Chuong_0001.txt")))
            self.assertTrue(os.path.isfile(os.path.join(proj_dir, "chapters", "Chuong_0001.director.json")))
            self.assertFalse(os.path.exists(os.path.join(proj_dir, "chapters", "notes.json")))

            # 2) Rclone mode
            conf = os.path.join(tmp, "rclone.conf")
            with open(conf, "w", encoding="utf-8") as h:
                h.write("[gdrive]\ntype = drive\n")
            ds_rclone = DriveSync(
                {
                    "enabled": True,
                    "backend": "rclone",
                    "remote": "gdrive",
                    "root_folder_id": "ROOT1",
                    "chapters_folder": "input",
                    "config_path": conf,
                },
                os.path.join(tmp, "rclone.log"),
            )
            calls = []
            with mock.patch("shutil.which", return_value="/usr/bin/rclone"), \
                 mock.patch("subprocess.run", side_effect=lambda cmd, **kw: (calls.append(cmd), mock.Mock(returncode=0))[1]):
                self.assertTrue(ds_rclone.pull_chapters(os.path.join(tmp, "proj_rclone"), "Phàm Nhân"))
            self.assertEqual(1, len(calls))
            cmd = calls[0]
            self.assertIn("+ *.txt", cmd)
            self.assertIn("+ *.director.json", cmd)
            self.assertLess(cmd.index("+ *.director.json"), cmd.index("- **"))


class StudioCLIDirectorCommandsTests(unittest.TestCase):
    def test_director_pack_and_director_check_cli(self):
        import studio as studio_cli

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
            cfg["paths"]["projects_dir"] = tmp
            project = Project(tmp, "Demo Truyen")
            project.create("Demo Truyen")
            _make_bible(project)
            ch_path = os.path.join(project.chapters_dir, "Chuong_0001.txt")
            with open(ch_path, "w", encoding="utf-8") as h:
                h.write(SAMPLE_CHAPTER_RAW)

            # director-pack
            pack_args = mock.Mock(name="demo_truyen", ch=1)
            pack_args.name = "demo_truyen"
            buf = io.StringIO()
            with redirect_stdout(buf):
                studio_cli.cmd_director_pack(cfg, pack_args)
            pack_file = os.path.join(project.director_dir, "Chuong_0001.prompt.md")
            self.assertTrue(os.path.isfile(pack_file))
            pack_content = open(pack_file, encoding="utf-8").read()
            self.assertIn("keduyen", pack_content)
            self.assertIn("tangdauthi", pack_content)
            self.assertIn("Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị", pack_content)
            self.assertIn("schema_version", pack_content)

            # director-check (valid -> exit 0)
            script_path = project.director_script_path(1)
            write_json(script_path, _valid_script())
            check_args = mock.Mock(ch=1, file=None)
            check_args.name = "demo_truyen"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                with self.assertRaises(SystemExit) as ex:
                    studio_cli.cmd_director_check(cfg, check_args)
            self.assertEqual(0, ex.exception.code)
            self.assertIn("OK — KỊCH BẢN HỢP LỆ", buf2.getvalue())

            # director-check với --file không hợp lệ -> exit 1
            bad_path = os.path.join(tmp, "bad.director.json")
            bad = _valid_script()
            bad["scenes"][0]["shots"][0]["kind"] = "invalid_kind"
            write_json(bad_path, bad)
            check_bad = mock.Mock(ch=1, file=bad_path)
            check_bad.name = "demo_truyen"
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                with self.assertRaises(SystemExit) as ex_bad:
                    studio_cli.cmd_director_check(cfg, check_bad)
            self.assertEqual(1, ex_bad.exception.code)
            self.assertIn("KHÔNG HỢP LỆ", buf3.getvalue())


if __name__ == "__main__":
    unittest.main()
