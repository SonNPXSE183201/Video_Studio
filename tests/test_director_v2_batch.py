"""Tests cho Schema v2, Slim Bible, end-state handoff (director-state) và batch runner (director-batch)."""
import copy
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from core.character_registry import CharacterRegistry
from core.director_batch import run_director_batch
from core.director_script import (
    build_director_pack,
    convert_director_script,
    extract_director_state,
    filter_slim_bible,
    save_director_state,
    validate_director_script,
)
from core.location_registry import LocationRegistry
from core.project import Project
from core.prop_registry import PropRegistry
from core.scene_director import ANTI_DUPLICATE_NEGATIVE, SceneDirector
from core.style import load_art_style, load_style
from core.text_processor import clean_paragraphs
from core.utils import read_json, read_yaml, set_log_file, write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CH1_RAW = """Chương 1: Khởi đầu bên hồ

Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.

“Kế tiên sinh hôm nay câu được gì không?”
Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.
"""

CH2_RAW = """Chương 2: Đêm sương ven hồ

Sương đêm phủ kín mặt hồ, Kế Duyên khẽ nâng chén trà nóng trên bậc đá.
"""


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
        raise AssertionError("Không được gọi Ollama!")


def _make_rich_bible(project: Project):
    chars = {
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
                    "valid_to_ch": 5,
                    "ref_image_path": "refs/keduyen/outfit1.png",
                },
                {
                    "outfit_id": "silk_robe_ch6",
                    "description_en": "embroidered azure silk immortal robe",
                    "valid_from_ch": 6,
                    "valid_to_ch": None,
                    "ref_image_path": "",
                },
            ],
            "anh_tham_chieu": "refs/keduyen/ref.png",
            "mentions": 120,
            "last_seen_chapter": 1,
            "seed": 987654,
        },
        "hoanglaodau": {
            "ten_chuan": "Hoàng lão đầu",
            "vai_tro": "support",
            "role": "support",
            "gioi_tinh": "male",
            "age_group": "elder",
            "tuoi_en": "elderly man in his 60s",
            "ten_goi_khac": ["Hoàng lão"],
            "ngoai_hinh_en": "weathered old fisherman, bald head, warm crinkled eyes",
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
            "mentions": 20,
            "last_seen_chapter": 1,
        },
        "bachvan": {
            "ten_chuan": "Bạch Vân",
            "vai_tro": "minor",
            "role": "minor",
            "gioi_tinh": "female",
            "age_group": "young",
            "ten_goi_khac": ["Vân cô nương"],
            "ngoai_hinh_en": "graceful young woman in white ribbon",
            "outfit_states": [
                {
                    "outfit_id": "white_dress",
                    "description_en": "flowing pale white silk dress",
                    "valid_from_ch": 1,
                    "valid_to_ch": None,
                }
            ],
            "mentions": 2,
        },
        "lytu": {
            "ten_chuan": "Lý Tứ",
            "vai_tro": "minor",
            "role": "minor",
            "gioi_tinh": "male",
            "age_group": "adult",
            "ten_goi_khac": ["Ly Tu"],
            "ngoai_hinh_en": "burly merchant with square chin",
            "outfit_states": [
                {
                    "outfit_id": "merchant_coat",
                    "description_en": "dark brown cotton merchant coat",
                    "valid_from_ch": 1,
                    "valid_to_ch": None,
                }
            ],
            "mentions": 1,
        },
    }
    # Thêm 10 nhân vật vai chính giả để kiểm tra giới hạn cap main-role
    for idx in range(1, 11):
        chars[f"mainextra{idx}"] = {
            "ten_chuan": f"Chính Nhân {idx}",
            "vai_tro": "main",
            "role": "main",
            "gioi_tinh": "male",
            "age_group": "young",
            "ten_goi_khac": [],
            "ngoai_hinh_en": f"young swordsman #{idx}",
            "outfit_states": [
                {
                    "outfit_id": f"main_out_{idx}",
                    "description_en": f"blue sect robe {idx}",
                    "valid_from_ch": 1,
                    "valid_to_ch": None,
                }
            ],
            "mentions": 50 - idx,
            "last_seen_chapter": 1,
        }

    locs = {
        "tangdauthi": {
            "name": "Tằng Đầu Thị",
            "aliases": ["hồ Tằng Đầu Thị", "Tang Dau Thi"],
            "description_en": "ancient lakeside market town with timber tiled houses and stone embankment",
            "ref_image_path": "refs/locs/tangdauthi.png",
            "location_states": [{"state_en": "quiet lakeside autumn", "valid_from_ch": 1, "valid_to_ch": None}],
            "first_seen_chapter": 1,
        },
        "thanhvancoc": {
            "name": "Thanh Vân Cốc",
            "aliases": ["Vân Cốc"],
            "description_en": "misty mountain valley with jade pavilions",
            "ref_image_path": "",
            "location_states": [],
            "first_seen_chapter": 1,
        },
    }
    props = {
        "cancautruc": {
            "name": "Cần câu trúc",
            "aliases": ["cần trúc"],
            "category": "artifact",
            "visual_en": "weathered bamboo fishing rod with fine white silk line",
            "ref_image_path": "",
            "ownership": [{"owner_char_id": "keduyen", "valid_from_ch": 1, "valid_to_ch": None}],
            "first_seen_chapter": 1,
        },
        "kiemco": {
            "name": "Kiếm Cổ",
            "aliases": ["Huyền Thiết Kiếm"],
            "category": "weapon",
            "visual_en": "ancient dark iron longsword with engraved runes",
            "ref_image_path": "",
            "ownership": [],
            "first_seen_chapter": 1,
        },
    }
    write_json(project.characters_path, chars)
    write_json(project.locations_path, locs)
    write_json(project.props_path, props)
    return (
        CharacterRegistry(project.characters_path),
        LocationRegistry(project.locations_path),
        PropRegistry(project.props_path),
    )


def _valid_v2_script_ch1() -> dict:
    return {
        "schema_version": 2,
        "chapter": 1,
        "title": "Chương 1: Khởi đầu bên hồ",
        "summary_vi": "Kế Duyên đi dạo bên hồ Tằng Đầu Thị lúc hoàng hôn và trò chuyện ngắn với Hoàng lão đầu.",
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
                "location_state_en": "dusk, thin lakeside mist drifting over dark water, warm orange lantern glow",
                "time_of_day": "dusk",
                "summary_vi": "Hoàng hôn phủ xuống hồ Tằng Đầu Thị, Kế Duyên vác cần câu trúc bước dọc bờ đá.",
                "text": (
                    "Chương 1: Khởi đầu bên hồ\n"
                    "Hoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi. "
                    "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá."
                ),
                "shots": [
                    {
                        "text": "Chương 1: Khởi đầu bên hồ\nHoàng hôn buông xuống mặt hồ Tằng Đầu Thị, sương mỏng lững lờ trôi.",
                        "kind": "narration",
                        "speaker_id": "narrator",
                        "visible_character_ids": [],
                        "population_mode": "none",
                        "shot_type": "wide_shot",
                        "camera_motion_en": "slow sweeping crane pan across misty lake",
                        "action_start_en": "twilight mist lingers across glassy lake surface",
                        "action_end_en": "evening breeze ripples dark water under glowing eaves",
                        "visual_en": "amber sunset mirrored across timber roofs and lakeside reed silhouettes",
                        "motion_prompt_en": "silver mist drifts over dark water, ripples shimmer, reeds sway",
                        "continuity_note": "opening establishing shot",
                        "motion": "still",
                    },
                    {
                        # Kế thừa location_id, location_state_en, time_of_day, outfits_en từ scene/chapter!
                        "text": "Kế Duyên cầm cần câu trúc, thong thả bước dọc bờ đá.",
                        "kind": "action",
                        "speaker_id": "narrator",
                        "visible_character_ids": ["keduyen"],
                        "population_mode": "single",
                        "positions_en": "Ke Duyen center-left walking right along stone embankment",
                        "eyeline_en": "gazing calmly forward along misty shoreline",
                        "expression_en": "serene poised smile, calm eyes",
                        "props_en": [
                            {
                                "prop_id": "cancautruc",
                                "name_en": "weathered bamboo fishing rod",
                                "state_en": "balanced over right shoulder with silk line swaying",
                            }
                        ],
                        "shot_type": "medium_shot",
                        "camera_motion_en": "smooth lateral tracking shot beside him",
                        "action_start_en": "steps onto mossy flagstone resting bamboo rod on right shoulder",
                        "action_end_en": "swings left sleeve smoothly while turning toward lake edge",
                        "visual_en": "amber lantern rim light glinting on wet flagstones, swirling knee-high mist",
                        "motion_prompt_en": "wide sleeves sweep behind each stride, bamboo rod bounces lightly",
                        "continuity_note": "continues dusk embankment from shot 1",
                        "motion": "wan",
                    },
                ],
            },
            {
                "scene_index": 2,
                "location_id": "tangdauthi",
                "location_state_en": "dusk, warm lantern glow from riverside stalls, faint lake mist",
                "time_of_day": "dusk",
                "summary_vi": "Hoàng lão đầu hỏi thăm Kế Duyên; Kế Duyên trầm ngâm nhìn mặt hồ.",
                "text": (
                    "“Kế tiên sinh hôm nay câu được gì không?”\n"
                    "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ."
                ),
                "shots": [
                    {
                        "text": "“Kế tiên sinh hôm nay câu được gì không?”",
                        "kind": "dialogue",
                        "speaker_id": "hoanglaodau",
                        "visible_character_ids": ["hoanglaodau"],
                        "population_mode": "single",
                        "positions_en": "Hoang Lao Dau centered facing left toward Ke Duyen",
                        "eyeline_en": "looking warmly off-camera left",
                        "expression_en": "jovial inquisitive smile, crinkled eyes",
                        "props_en": "wooden tobacco pipe raised in right hand with thin smoke",
                        "shot_type": "close_up",
                        "camera_motion_en": "slow push-in toward his face",
                        "action_start_en": "lifts wooden pipe while turning head with friendly grin",
                        "action_end_en": "nods warmly gesturing pipe toward embankment",
                        "visual_en": "blurred lit wooden stall and warm paper lanterns behind",
                        "motion_prompt_en": "speaks expressively, gesturing pipe as thin smoke curls upward",
                        "lipsync": True,
                        "continuity_note": "same dusk embankment cutting to speaker",
                    },
                    {
                        "text": "Kế Duyên thầm nghĩ, cơ duyên lần này e là không nhỏ.",
                        "kind": "inner_thought",
                        "speaker_id": "keduyen",
                        "visible_character_ids": ["keduyen"],
                        "population_mode": "single",
                        "positions_en": "Ke Duyen right-of-center in side profile facing left over lake",
                        "eyeline_en": "gazing thoughtfully toward distant misty horizon",
                        "expression_en": "contemplative focused dark eyes, lips closed",
                        "props_en": [
                            {
                                "prop_id": "cancautruc",
                                "name_en": "weathered bamboo fishing rod",
                                "state_en": "gripped upright in right hand",
                            }
                        ],
                        "shot_type": "profile",
                        "camera_motion_en": "slow orbital arc around side profile",
                        "action_start_en": "stands poised with fingers resting on bamboo shaft",
                        "action_end_en": "tightens grip on rod and lifts gaze toward horizon",
                        "visual_en": "golden twilight rim light carving crisp profile against dark water",
                        "motion_prompt_en": "loose hair and wide sleeves flutter in wind, grip tightens",
                        "continuity_note": "keeps bamboo rod, lips closed for thought",
                    },
                ],
            },
        ],
    }


def _valid_v2_script_ch2() -> dict:
    return {
        "schema_version": 2,
        "chapter": 2,
        "title": "Chương 2: Đêm sương ven hồ",
        "summary_vi": "Màn đêm buông xuống mặt hồ, Kế Duyên ngồi thưởng trà nóng trên bậc đá ven bờ.",
        "characters_present": ["keduyen"],
        "location_ids": ["tangdauthi"],
        "outfit_by_character": {"keduyen": "grey_robe_ch1"},
        "scenes": [
            {
                "scene_index": 1,
                "location_id": "tangdauthi",
                "location_state_en": "night, dense cool mist over dark water, warm lantern beside stone steps",
                "time_of_day": "night",
                "summary_vi": "Kế Duyên nâng chén trà nóng dưới màn sương đêm bên hồ.",
                "text": "Chương 2: Đêm sương ven hồ\nSương đêm phủ kín mặt hồ, Kế Duyên khẽ nâng chén trà nóng trên bậc đá.",
                "shots": [
                    {
                        "text": "Chương 2: Đêm sương ven hồ",
                        "kind": "narration",
                        "speaker_id": "narrator",
                        "visible_character_ids": [],
                        "population_mode": "none",
                        "shot_type": "wide_shot",
                        "camera_motion_en": "slow crane glide over misty night lake",
                        "action_start_en": "thick night fog blankets calm black water",
                        "action_end_en": "pale moonlight breaks faintly across drifting mist",
                        "visual_en": "lantern reflection trembling on still night water beside stone steps",
                        "motion_prompt_en": "dense silver fog drifts steadily across water under faint moonlight",
                        "continuity_note": "continues lakeside from chapter 1 now at night",
                    },
                    {
                        "text": "Sương đêm phủ kín mặt hồ, Kế Duyên khẽ nâng chén trà nóng trên bậc đá.",
                        "kind": "action",
                        "speaker_id": "narrator",
                        "visible_character_ids": ["keduyen"],
                        "population_mode": "single",
                        "positions_en": "Ke Duyen seated center-left on stone steps facing right",
                        "eyeline_en": "looking gently down at steaming teacup",
                        "expression_en": "calm relaxed smile, serene eyes",
                        "props_en": "ceramic teacup steaming warmly in right hand",
                        "shot_type": "medium_shot",
                        "camera_motion_en": "gentle push-in toward seated figure",
                        "action_start_en": "rests teacup on knee while fog swirls over stone steps",
                        "action_end_en": "lifts steaming ceramic teacup smoothly toward lips",
                        "visual_en": "wisps of white tea steam catching amber lantern glow in night mist",
                        "motion_prompt_en": "steam curls upward from cup as sleeves shift smoothly",
                        "continuity_note": "keeps chapter 1 grey robe by stone steps",
                    },
                ],
            }
        ],
    }


class SchemaV2ValidateAndCompileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.project = Project(self.tmp.name, "V2 Test")
        self.project.create("V2 Test")
        self.chars, self.locs, self.props = _make_rich_bible(self.project)
        self.paragraphs = clean_paragraphs(CH1_RAW)

    def test_v2_validates_inherits_scene_defaults_and_compiles_full_prompts(self):
        script = _valid_v2_script_ch1()
        res = validate_director_script(script, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertTrue(res.ok, f"Lỗi không mong muốn: {res.errors}")
        self.assertEqual([], res.warnings)
        self.assertEqual(2, res.stats["schema_version"])
        self.assertEqual(4, res.stats["shots"])

        directed, chunks = convert_director_script(
            script, self.paragraphs, 1, self.chars, self.locs, self.props
        )
        self.assertEqual(2, len(directed))
        self.assertGreaterEqual(len(chunks), 4)

        style = load_style("tien_hiep")
        art = load_art_style("donghua_3d")
        director = SceneDirector(
            _NeverCallOllama(),
            self.chars,
            self.locs,
            style,
            art,
            {"title": "V2 Test", "genre": "tien_hiep", "art_style": "donghua_3d"},
            {},
            self.props,
        )
        compiled = director.compile(directed, 1)
        self.assertEqual(4, len(compiled))

        # Shot 2: không lặp location_id / location_state_en / outfits_en trong JSON nhưng compile() phải có đủ!
        s2 = compiled[1]
        pos = s2["positive"]
        # Outfit (từ outfit_by_character -> Bible grey_robe_ch1)
        self.assertIn("weathered grey-blue linen cultivator hanfu robe with wide sleeves", pos)
        # Position & eyeline
        self.assertIn("Ke Duyen center-left walking right along stone embankment", pos)
        self.assertIn("gazing calmly forward along misty shoreline", pos)
        # Action start -> end
        self.assertIn("steps onto mossy flagstone resting bamboo rod on right shoulder", pos)
        self.assertIn("swings left sleeve smoothly while turning toward lake edge", pos)
        # Expression & props state
        self.assertIn("serene poised smile, calm eyes", pos)
        self.assertIn("balanced over right shoulder with silk line swaying", pos)
        # Location & inherited location_state
        self.assertIn("ancient lakeside market town with timber tiled houses", pos)
        self.assertIn("dusk, thin lakeside mist drifting over dark water, warm orange lantern glow", pos)
        # Short visual_en
        self.assertIn("amber lantern rim light glinting on wet flagstones, swirling knee-high mist", pos)
        # Masculine cues + style + anti-dup negative
        self.assertIn("masculine handsome young man", pos)
        self.assertIn(ANTI_DUPLICATE_NEGATIVE, s2["negative"])

        # Motion prompt: chứa action_start->end + camera_motion_en + motion_prompt_en
        mp = s2["motion_prompt"]
        self.assertIn("steps onto mossy flagstone resting bamboo rod on right shoulder", mp)
        self.assertIn("swings left sleeve smoothly while turning toward lake edge", mp)
        self.assertIn("smooth lateral tracking shot beside him", mp)
        self.assertIn("wide sleeves sweep behind each stride, bamboo rod bounces lightly", mp)

    def test_v2_word_limit_warnings_and_missing_visual_error(self):
        script = _valid_v2_script_ch1()
        # Quá 35 từ visual_en, quá 25 từ motion_prompt_en, quá 15 từ continuity_note -> cảnh báo (vẫn ok)
        s0 = script["scenes"][0]["shots"][0]
        s0["visual_en"] = " ".join(["mist"] * 40)
        s0["motion_prompt_en"] = " ".join(["wind"] * 30)
        s0["continuity_note"] = " ".join(["keep"] * 20)
        res = validate_director_script(script, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertTrue(res.ok, res.errors)
        joined_w = "\n".join(res.warnings)
        self.assertIn("visual_en", joined_w)
        self.assertIn("motion_prompt_en", joined_w)
        self.assertIn("continuity_note", joined_w)

        # Thiếu cả visual_en lẫn image_prompt_en -> lỗi
        script_bad = _valid_v2_script_ch1()
        del script_bad["scenes"][0]["shots"][0]["visual_en"]
        res_bad = validate_director_script(script_bad, self.paragraphs, 1, self.chars, self.locs, self.props)
        self.assertFalse(res_bad.ok)
        self.assertTrue(any("visual_en" in e for e in res_bad.errors), res_bad.errors)


class SlimBibleAndStateHandoffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.project = Project(self.tmp.name, "Slim Bible Demo")
        self.project.create("Slim Bible Demo")
        self.chars, self.locs, self.props = _make_rich_bible(self.project)

    def test_slim_bible_filters_by_name_alias_ascii_prev_state_and_capped_mains(self):
        # Văn bản chứa: "Ke tien sinh" (không dấu khớp alias của keduyen), "Ly Tu" (không dấu),
        # "ho Tang Dau Thi" (không dấu khớp alias của tangdauthi), "can truc" (không dấu khớp alias của cancautruc).
        text = "Ke tien sinh gap Ly Tu ben ho Tang Dau Thi, tren tay cam mot chiec can truc."
        prev_state = {
            "chapter": 1,
            "present_characters": ["hoanglaodau"],
            "last_location": {"location_id": "thanhvancoc"},
            "active_prop_ids": ["kiemco"],
            "characters": {"hoanglaodau": {"holding_prop_ids": []}},
        }
        slim = filter_slim_bible(
            chapter_text=text,
            chapter=2,
            chars=self.chars,
            locs=self.locs,
            props=self.props,
            prev_state=prev_state,
            max_main_characters=3,
        )
        char_ids = set(slim["character_ids"])
        # Khớp không dấu qua alias & tên
        self.assertIn("keduyen", char_ids)
        self.assertIn("lytu", char_ids)
        # Mang sang từ prev_state
        self.assertIn("hoanglaodau", char_ids)
        # Nhân vật phụ không xuất hiện -> bị loại!
        self.assertNotIn("bachvan", char_ids)
        # Main-role bị giới hạn tối đa 3 (keduyen + 2 mainextra có mentions cao nhất, không phải tất cả 10)
        main_extra_included = [cid for cid in char_ids if cid.startswith("mainextra")]
        self.assertEqual(2, len(main_extra_included))

        # Địa điểm & đạo cụ: gồm cả khớp không dấu lẫn mang sang từ prev_state
        self.assertEqual({"tangdauthi", "thanhvancoc"}, set(slim["location_ids"]))
        self.assertEqual({"cancautruc", "kiemco"}, set(slim["prop_ids"]))

        # Kiểm tra format compact: có outfit đúng chương 2 (grey_robe_ch1, không phải silk_robe_ch6), không có full JSON metadata
        kd = next(c for c in slim["characters"] if c["id"] == "keduyen")
        self.assertEqual("Kế Duyên", kd["name"])
        self.assertEqual("male", kd["gender"])
        self.assertEqual("young", kd["age_group"])
        self.assertEqual("main", kd["role"])
        self.assertEqual("grey_robe_ch1", kd["outfit_id"])
        self.assertIn("grey-blue linen", kd["outfit_en"])
        self.assertNotIn("seed", kd)
        self.assertNotIn("anh_tham_chieu", kd)
        self.assertNotIn("outfit_states", kd)

        # Kiểm tra chuyển sang chương 6 -> lấy đúng outfit_states valid cho chương 6
        slim_ch6 = filter_slim_bible(
            chapter_text="Kế Duyên bước đi.",
            chapter=6,
            chars=self.chars,
            locs=self.locs,
            props=self.props,
            max_main_characters=2,
        )
        kd6 = next(c for c in slim_ch6["characters"] if c["id"] == "keduyen")
        self.assertEqual("silk_robe_ch6", kd6["outfit_id"])
        self.assertIn("azure silk immortal robe", kd6["outfit_en"])

    def test_state_extraction_and_pack_includes_prev_state_and_token_estimate(self):
        ch1_path = os.path.join(self.project.chapters_dir, "Chuong_0001.txt")
        ch2_path = os.path.join(self.project.chapters_dir, "Chuong_0002.txt")
        with open(ch1_path, "w", encoding="utf-8") as h:
            h.write(CH1_RAW)
        with open(ch2_path, "w", encoding="utf-8") as h:
            h.write(CH2_RAW)

        script1 = _valid_v2_script_ch1()
        state_path, state = save_director_state(
            self.project, 1, script1, self.chars, self.locs, self.props
        )
        self.assertTrue(os.path.isfile(state_path))
        self.assertEqual("tangdauthi", state["last_location"]["location_id"])
        self.assertEqual("dusk", state["last_location"]["time_of_day"])
        self.assertIn("warm lantern glow", state["last_location"]["lighting_en"])
        self.assertEqual(["hoanglaodau", "keduyen"], state["present_characters"])
        self.assertEqual(["keduyen"], state["last_shot_characters"])
        self.assertEqual("grey_robe_ch1", state["characters"]["keduyen"]["outfit_raw"])
        self.assertIn("side profile", state["characters"]["keduyen"]["position_en"])
        self.assertIn("cancautruc", state["characters"]["keduyen"]["holding_prop_ids"])
        self.assertTrue(len(state["characters"]["keduyen"]["holding_props"]) >= 1)
        self.assertTrue(len(state["ending_summary_vi"]) > 30)

        # Tạo prompt pack cho chương 2 -> phải nhúng state chương 1 và giữ lại hoanglaodau + cancautruc từ state!
        style = load_style("tien_hiep")
        art = load_art_style("donghua_3d")
        series = self.project.load_series()
        pack_path, info = build_director_pack(
            project=self.project,
            chapter=2,
            chapter_path=ch2_path,
            style=style,
            art=art,
            series=series,
            repo_root=ROOT,
        )
        self.assertTrue(info["has_prev_state"])
        self.assertEqual(int(round(info["pack_chars"] / 3.5)), info["estimated_tokens"])
        content = open(pack_path, encoding="utf-8").read()
        self.assertIn("Chuong_0001.state.json", content)
        self.assertIn("BẮT BUỘC tiếp nối", content)
        self.assertIn("hoanglaodau", content)  # mang sang từ state dù chương 2 không nhắc tên!
        self.assertIn("cancautruc", content)   # đạo cụ mang sang từ state!
        self.assertNotIn("bachvan", content)   # nhân vật phụ không liên quan bị lọc bỏ!

    def test_director_check_auto_writes_state_and_director_state_cli(self):
        import studio as studio_cli

        cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
        cfg["paths"]["projects_dir"] = self.tmp.name
        ch1_path = os.path.join(self.project.chapters_dir, "Chuong_0001.txt")
        with open(ch1_path, "w", encoding="utf-8") as h:
            h.write(CH1_RAW)
        write_json(self.project.director_script_path(1), _valid_v2_script_ch1())

        # director-pack in ước lượng token chars/3.5
        pack_args = mock.Mock(ch=1)
        pack_args.name = self.project.slug
        buf_pack = io.StringIO()
        with redirect_stdout(buf_pack):
            studio_cli.cmd_director_pack(cfg, pack_args)
        self.assertIn("tokens @ chars/3.5", buf_pack.getvalue())

        # director-check tự động ghi Chuong_0001.state.json
        check_args = mock.Mock(ch=1, file=None)
        check_args.name = self.project.slug
        buf_check = io.StringIO()
        with redirect_stdout(buf_check):
            with self.assertRaises(SystemExit) as ex:
                studio_cli.cmd_director_check(cfg, check_args)
        self.assertEqual(0, ex.exception.code)
        state_file = self.project.director_state_path(1)
        self.assertTrue(os.path.isfile(state_file))
        self.assertIn("Chuong_0001.state.json", buf_check.getvalue())

        # Xóa rồi chạy riêng director-state
        os.remove(state_file)
        st_args = mock.Mock(ch=1, file=None)
        st_args.name = self.project.slug
        buf_st = io.StringIO()
        with redirect_stdout(buf_st):
            with self.assertRaises(SystemExit) as ex2:
                studio_cli.cmd_director_state(cfg, st_args)
        self.assertEqual(0, ex2.exception.code)
        self.assertTrue(os.path.isfile(state_file))


class DirectorBatchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
        self.cfg["paths"]["projects_dir"] = self.tmp.name
        self.mount_root = os.path.join(self.tmp.name, "drive_mount")
        os.makedirs(self.mount_root, exist_ok=True)
        self.cfg["upload"]["enabled"] = True
        self.cfg["upload"]["backend"] = "mount"
        self.cfg["upload"]["mount_path"] = self.mount_root

        self.project = Project(self.tmp.name, "Batch Truyen")
        self.project.create("Batch Truyen")
        series = self.project.load_series()
        series["genre"] = "tien_hiep"
        series["themes"] = []
        series["art_style"] = "donghua_3d"
        self.project.save_series(series)
        _make_rich_bible(self.project)

        with open(os.path.join(self.project.chapters_dir, "Chuong_0001.txt"), "w", encoding="utf-8") as h:
            h.write(CH1_RAW)
        with open(os.path.join(self.project.chapters_dir, "Chuong_0002.txt"), "w", encoding="utf-8") as h:
            h.write(CH2_RAW)

        # Lưu fixture scripts để fake agent copy
        self.fixtures_dir = os.path.join(self.tmp.name, "fixtures")
        os.makedirs(self.fixtures_dir, exist_ok=True)
        write_json(os.path.join(self.fixtures_dir, "ch1_valid.json"), _valid_v2_script_ch1())
        write_json(os.path.join(self.fixtures_dir, "ch2_valid.json"), _valid_v2_script_ch2())
        bad_ch2 = _valid_v2_script_ch2()
        bad_ch2["scenes"][0]["shots"][0]["kind"] = "broken_kind"
        write_json(os.path.join(self.fixtures_dir, "ch2_bad.json"), bad_ch2)

        self.calls_log = os.path.join(self.tmp.name, "agent_calls.jsonl")
        self.fake_agent = os.path.join(self.tmp.name, "fake_agent.py")
        with open(self.fake_agent, "w", encoding="utf-8") as h:
            h.write(
                """import json, os, shutil, sys

mode = sys.argv[1]
fixtures = sys.argv[2]
calls_log = sys.argv[3]
prompt_arg = sys.argv[4]

ch = int(os.environ["AI_STUDIO_CHAPTER"])
attempt = int(os.environ["AI_STUDIO_ATTEMPT"])
pack_file = os.environ["AI_STUDIO_PACK_FILE"]
out_file = os.environ["AI_STUDIO_OUTPUT_FILE"]
prompt_file = os.environ["AI_STUDIO_PROMPT_FILE"]

prompt_body = open(prompt_file, encoding="utf-8").read() if os.path.isfile(prompt_file) else ""
pack_body = open(pack_file, encoding="utf-8").read() if os.path.isfile(pack_file) else ""
with open(calls_log, "a", encoding="utf-8") as logf:
    logf.write(json.dumps({
        "chapter": ch,
        "attempt": attempt,
        "prompt_arg": prompt_arg,
        "has_prev_state_in_pack": "Chuong_0001.state.json" in pack_body,
        "has_error_hint": "broken_kind" in prompt_body or "Fix the existing" in prompt_body,
    }, ensure_ascii=False) + "\\n")

if mode == "ok":
    src = os.path.join(fixtures, f"ch{ch}_valid.json")
    shutil.copyfile(src, out_file)
elif mode == "retry_ch2":
    if ch == 2 and attempt == 1:
        shutil.copyfile(os.path.join(fixtures, "ch2_bad.json"), out_file)
    else:
        shutil.copyfile(os.path.join(fixtures, f"ch{ch}_valid.json"), out_file)
elif mode == "fail_ch1":
    if ch == 1:
        shutil.copyfile(os.path.join(fixtures, "ch2_bad.json"), out_file)
    else:
        shutil.copyfile(os.path.join(fixtures, f"ch{ch}_valid.json"), out_file)
"""
            )

    def _agent_cmd(self, mode: str) -> str:
        py = sys.executable.replace("\\", "/")
        script = self.fake_agent.replace("\\", "/")
        fix = self.fixtures_dir.replace("\\", "/")
        clog = self.calls_log.replace("\\", "/")
        return f'"{py}" "{script}" {mode} "{fix}" "{clog}" "{{prompt}}"'

    def _read_calls(self):
        if not os.path.isfile(self.calls_log):
            return []
        with open(self.calls_log, encoding="utf-8") as h:
            return [json.loads(line) for line in h if line.strip()]

    def test_batch_success_state_handoff_upload_and_skip_existing(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            summary = run_director_batch(
                cfg=self.cfg,
                project=self.project,
                chapters=[1, 2],
                repo_root=ROOT,
                agent_cmd=self._agent_cmd("ok"),
                upload=True,
                retries=1,
                skip_existing=False,
            )
        self.assertTrue(summary["ok"])
        self.assertEqual([1, 2], summary["succeeded"])
        self.assertEqual([], summary["skipped"])

        # Chương 1 ghi state xong trước khi pack chương 2 chạy -> pack chương 2 nhận được state chương 1!
        calls = self._read_calls()
        self.assertEqual(2, len(calls))
        self.assertFalse(calls[0]["has_prev_state_in_pack"])
        self.assertTrue(calls[1]["has_prev_state_in_pack"])

        # Kiểm tra state & Drive mount <Series>/input/
        self.assertTrue(os.path.isfile(self.project.director_state_path(1)))
        self.assertTrue(os.path.isfile(self.project.director_state_path(2)))
        uploaded_ch1 = os.path.join(self.mount_root, "Batch Truyen", "input", "Chuong_0001.director.json")
        uploaded_ch2 = os.path.join(self.mount_root, "Batch Truyen", "input", "Chuong_0002.director.json")
        self.assertTrue(os.path.isfile(uploaded_ch1))
        self.assertTrue(os.path.isfile(uploaded_ch2))

        # Kiểm tra batch_log.csv: 2 dòng, đủ cột token ước lượng
        with open(self.project.director_batch_log_path(), encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
        self.assertEqual(2, len(rows))
        self.assertEqual("ok", rows[0]["status"])
        self.assertEqual("True", rows[0]["uploaded"])
        self.assertGreater(int(rows[0]["input_tokens_est"]), 0)
        self.assertGreater(int(rows[0]["output_tokens_est"]), 0)

        # Chạy lại với --skip-existing -> KHÔNG gọi lại fake agent!
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            summary2 = run_director_batch(
                cfg=self.cfg,
                project=self.project,
                chapters=[1, 2],
                repo_root=ROOT,
                agent_cmd=self._agent_cmd("ok"),
                upload=False,
                retries=1,
                skip_existing=True,
            )
        self.assertTrue(summary2["ok"])
        self.assertEqual([], summary2["succeeded"])
        self.assertEqual([1, 2], summary2["skipped"])
        self.assertEqual(2, len(self._read_calls()))  # Không tăng thêm lần gọi nào

    def test_batch_retry_fixes_and_hard_failure_stops_then_resumes(self):
        # 1) Chương 2 lỗi ở lần 1 -> retry gửi danh sách lỗi -> thành công ở lần 2
        buf = io.StringIO()
        with redirect_stdout(buf):
            summary = run_director_batch(
                cfg=self.cfg,
                project=self.project,
                chapters=[1, 2],
                repo_root=ROOT,
                agent_cmd=self._agent_cmd("retry_ch2"),
                upload=False,
                retries=1,
                skip_existing=False,
            )
        self.assertTrue(summary["ok"])
        self.assertEqual([1, 2], summary["succeeded"])
        calls = self._read_calls()
        self.assertEqual(3, len(calls))  # ch1(1) + ch2(1 fail) + ch2(2 fix)
        self.assertEqual(2, calls[2]["attempt"])
        self.assertTrue(calls[2]["has_error_hint"])

        with open(self.project.director_batch_log_path(), encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
        self.assertEqual("2", rows[-1]["attempts"])

        # 2) Lỗi cứng sau khi hết retry -> dừng batch ngay tại chương 1 (không chạy chương 2)
        os.remove(self.project.director_script_path(1))
        os.remove(self.project.director_script_path(2))
        os.remove(self.calls_log)
        buf_fail = io.StringIO()
        with redirect_stdout(buf_fail):
            res_fail = run_director_batch(
                cfg=self.cfg,
                project=self.project,
                chapters=[1, 2],
                repo_root=ROOT,
                agent_cmd=self._agent_cmd("fail_ch1"),
                upload=False,
                retries=1,
                skip_existing=False,
            )
        self.assertFalse(res_fail["ok"])
        self.assertEqual(1, res_fail["failed_chapter"])
        fail_calls = self._read_calls()
        # Chỉ chạy ch1 (attempt 1 + retry 1), tuyệt đối không chạy ch2
        self.assertEqual([1, 1], [c["chapter"] for c in fail_calls])

        # 3) Sau khi sửa bằng lệnh ok + --skip-existing (ch1 đang lỗi trên đĩa nên KHÔNG bị bỏ qua, được chạy lại + chạy tiếp ch2)
        buf_resume = io.StringIO()
        with redirect_stdout(buf_resume):
            res_resume = run_director_batch(
                cfg=self.cfg,
                project=self.project,
                chapters=[1, 2],
                repo_root=ROOT,
                agent_cmd=self._agent_cmd("ok"),
                upload=False,
                retries=1,
                skip_existing=True,
            )
        self.assertTrue(res_resume["ok"])
        self.assertEqual([1, 2], res_resume["succeeded"])


if __name__ == "__main__":
    unittest.main()
