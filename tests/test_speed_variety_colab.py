"""Unit tests cho tối ưu tốc độ (A), đa dạng khung hình (B), và hỗ trợ Google Colab (C)."""
import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from core.character_registry import CharacterRegistry
from core.comfy_client import ComfyClient, ImageGenerator
from core.drive_sync import DriveSync
from core.hardware import (
    COLAB_LOCAL_HOME,
    DEFAULT_LOCAL_HOME,
    DEFAULT_VIENEU_VENV,
    apply_quality,
    code_dir,
    is_colab,
    local_home,
    vieneu_venv_path,
)
from core.image_qa import ImageQA
from core.location_registry import LocationRegistry
from core.pipeline import Studio
from core.project import Project
from core.scene_director import SceneDirector
from core.style import load_art_style, load_style
from core.tts_engine import TTSEngine
from core.utils import read_yaml, set_log_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_dummy_png(path: str, color=(100, 120, 160)) -> str:
    from PIL import Image

    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


class _FakeOllama:
    model = "fake-llm"
    vision_model = "fake-vlm"
    host = "fake"

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.qa_prompts = []
        self.unloaded = 0

    def health(self):
        return True

    def has_model(self, name):
        return True

    def unload_all(self):
        self.unloaded += 1

    def generate_json(self, prompt, system_prompt="", images=None, model=None, temperature=None, json_schema=None):
        if images:
            self.qa_prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return {
            "people_count": 1,
            "matches_scene": 8,
            "anachronism": False,
            "deformed": False,
            "has_text": False,
            "duplicate_person": False,
            "missing_character": False,
            "extra_character": False,
        }


class _TrackingComfy(ComfyClient):
    def __init__(self):
        super().__init__("http://fake")
        self.free_calls = 0

    def health(self):
        return True

    def free_memory(self):
        self.free_calls += 1


class _RecordingImages:
    active_workflow = "qwen_image_edit"
    edit_enabled = True

    def __init__(self):
        self.calls = []

    def settings_fingerprint(self):
        return {"wf": self.active_workflow}

    def generate(self, positive, negative, seed, output_path, refs=None, ref_roles=None, width=None, height=None):
        self.calls.append({"output": output_path, "width": width, "height": height, "seed": seed})
        return _write_dummy_png(output_path)


class _RecordingMotion:
    ready = True
    s2v_ready = False
    model = "wan22_14b"

    def __init__(self):
        self.chain_calls = []

    def settings_fingerprint(self):
        return {"model": self.model}

    def s2v_fingerprint(self):
        return {"s2v": 1}

    def clips_needed(self, seconds):
        return 1

    def generate_chain(self, image_path, prompts, negative, seed, seconds, output_path, reanchor=True):
        self.chain_calls.append({"image": image_path, "output": output_path, "seconds": seconds})
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as handle:
            handle.write(b"fake-mp4")
        return True


class ColabAndPathOverridesTests(unittest.TestCase):
    def test_is_colab_and_path_overrides(self):
        # Mặc định không có env Colab -> False, dùng đường dẫn RunPod
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "AI_STUDIO_IS_COLAB", "COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION",
                "AI_STUDIO_LOCAL_HOME", "AI_STUDIO_VIENEU_VENV", "VIENEU_VENV",
                "CODE_DIR", "AI_STUDIO_CODE_DIR",
            )
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(is_colab())
            self.assertEqual(DEFAULT_LOCAL_HOME, local_home())
            self.assertEqual(DEFAULT_VIENEU_VENV, vieneu_venv_path(DEFAULT_VIENEU_VENV))

        # Phát hiện Colab qua COLAB_RELEASE_TAG -> /content/runtime & /content/runtime/vieneu-venv
        with mock.patch.dict(os.environ, {**clean_env, "COLAB_RELEASE_TAG": "release-colab-2026"}, clear=True):
            self.assertTrue(is_colab())
            self.assertEqual(COLAB_LOCAL_HOME, local_home())
            self.assertEqual(os.path.join(COLAB_LOCAL_HOME, "vieneu-venv"), vieneu_venv_path(DEFAULT_VIENEU_VENV))
            # TTSEngine tự nhận venv Colab ngay cả khi settings.yaml ghi /opt/vieneu-venv
            tts = TTSEngine({"backend": "vieneu", "vieneu": {"venv_path": DEFAULT_VIENEU_VENV}})
            self.assertEqual(os.path.join(COLAB_LOCAL_HOME, "vieneu-venv"), tts._vieneu.venv_path)

        # Ghi đè tường minh qua env: AI_STUDIO_LOCAL_HOME, AI_STUDIO_VIENEU_VENV, CODE_DIR
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "AI_STUDIO_LOCAL_HOME": "/custom/runtime",
                "AI_STUDIO_VIENEU_VENV": "/custom/vieneu",
                "CODE_DIR": "/custom/code",
            },
            clear=True,
        ):
            self.assertEqual("/custom/runtime", local_home())
            self.assertEqual("/custom/vieneu", vieneu_venv_path(DEFAULT_VIENEU_VENV))
            self.assertEqual("/custom/code", code_dir())
            tts = TTSEngine({"backend": "vieneu", "vieneu": {"venv_path": DEFAULT_VIENEU_VENV}})
            self.assertEqual("/custom/vieneu", tts._vieneu.venv_path)

    def test_colab_quality_tier_skips_72b_to_protect_disk(self):
        cfg = read_yaml(os.path.join(ROOT, "config", "settings.yaml"))
        with mock.patch.dict(os.environ, {"AI_STUDIO_IS_COLAB": "1"}):
            tuned, tier, _ = apply_quality(cfg, {"vram_gb": 96, "ram_gb": 160, "disk_free_gb": 180})
            self.assertNotEqual("tối đa", tier)
            self.assertNotIn("72b", tuned["ollama"]["model"].lower())


class MountBackendAndCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def test_mount_backend_auto_detection_and_layout_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            mount_root = os.path.join(tmp, "drive_mount", "AI_Video_Studio")
            missing_mount = os.path.join(tmp, "does_not_exist")
            log_file = os.path.join(tmp, "upload.log")

            # auto -> rclone khi mount_path không tồn tại
            ds_rclone = DriveSync({"enabled": True, "backend": "auto", "mount_path": missing_mount}, log_file)
            self.assertEqual("rclone", ds_rclone.resolve_backend())

            # auto -> mount khi mount_path tồn tại
            os.makedirs(mount_root, exist_ok=True)
            ds = DriveSync(
                {"enabled": True, "backend": "auto", "mount_path": mount_root, "checkpoint_work": True},
                log_file,
            )
            self.assertEqual("mount", ds.resolve_backend())
            self.assertTrue(ds.available())
            self.assertEqual([os.path.join(mount_root, "Phàm Nhân", "_state")], ds.state_destination("Phàm Nhân"))

            # 1) upload video vào <Series>/chapters và review
            local_mp4 = os.path.join(tmp, "Chuong_0001.mp4")
            with open(local_mp4, "wb") as h:
                h.write(b"video-data")
            self.assertTrue(ds.upload(local_mp4, "Phàm Nhân/chapters", delete_after=True))
            self.assertFalse(os.path.exists(local_mp4))
            dst_mp4 = os.path.join(mount_root, "Phàm Nhân", "chapters", "Chuong_0001.mp4")
            self.assertTrue(os.path.isfile(dst_mp4))
            self.assertEqual(b"video-data", open(dst_mp4, "rb").read())

            # 2) push_state chỉ chép file bền vững, bỏ qua file nặng
            proj_dir = os.path.join(tmp, "proj_src")
            proj = Project(proj_dir, "Phàm Nhân")
            proj.create("Phàm Nhân")
            os.makedirs(os.path.join(proj.root, "work", "ch0001", "images"), exist_ok=True)
            with open(os.path.join(proj.bible_dir, "characters.json"), "w", encoding="utf-8") as h:
                h.write('{"hanlap": {"ten_chuan": "Hàn Lập"}}')
            with open(os.path.join(proj.root, "work", "ch0001", "images", "heavy.png"), "wb") as h:
                h.write(b"PNG-HEAVY")
            self.assertTrue(ds.push_state(proj.root, "Phàm Nhân"))
            state_dir = os.path.join(mount_root, "Phàm Nhân", "_state")
            self.assertTrue(os.path.isfile(os.path.join(state_dir, "bible", "characters.json")))
            self.assertFalse(os.path.exists(os.path.join(state_dir, "work", "ch0001", "images", "heavy.png")))

            # 3) pull_state + pull_chapters từ <Series>/input
            input_dir = os.path.join(mount_root, "Phàm Nhân", "input")
            os.makedirs(input_dir, exist_ok=True)
            with open(os.path.join(input_dir, "Chuong_0001.txt"), "w", encoding="utf-8") as h:
                h.write("Chương 1: Mở đầu")
            with open(os.path.join(input_dir, "ignore.md"), "w", encoding="utf-8") as h:
                h.write("not a chapter")

            proj_restored = os.path.join(tmp, "proj_restored")
            self.assertTrue(ds.pull_state(proj_restored, "Phàm Nhân", include_chapters=True))
            self.assertTrue(os.path.isfile(os.path.join(proj_restored, "bible", "characters.json")))
            self.assertTrue(os.path.isfile(os.path.join(proj_restored, "chapters", "Chuong_0001.txt")))
            self.assertFalse(os.path.exists(os.path.join(proj_restored, "chapters", "ignore.md")))

            # 4) checkpoint push / pull / delete cho work/ch0001
            ch_src = os.path.join(proj.root, "work", "ch0001")
            os.makedirs(os.path.join(ch_src, "motion"), exist_ok=True)
            os.makedirs(os.path.join(ch_src, "audio"), exist_ok=True)
            with open(os.path.join(ch_src, "state.json"), "w", encoding="utf-8") as h:
                h.write('{"images": {"1": {"fp": "abc"}}}')
            with open(os.path.join(ch_src, "images", "scene_0001_shot_01.png"), "wb") as h:
                h.write(b"IMG1")
            with open(os.path.join(ch_src, "motion", "scene_0001_shot_01.mp4"), "wb") as h:
                h.write(b"MP41")
            with open(os.path.join(ch_src, "audio", "chapter.wav"), "wb") as h:
                h.write(b"WAV1")
            with open(os.path.join(ch_src, "state.json.tmp"), "w", encoding="utf-8") as h:
                h.write("skip")

            self.assertTrue(ds.push_checkpoint(ch_src, "Phàm Nhân", 1))
            cp_dir = os.path.join(mount_root, "Phàm Nhân", "_checkpoint", "ch0001")
            self.assertTrue(os.path.isfile(os.path.join(cp_dir, "state.json")))
            self.assertTrue(os.path.isfile(os.path.join(cp_dir, "images", "scene_0001_shot_01.png")))
            self.assertTrue(os.path.isfile(os.path.join(cp_dir, "motion", "scene_0001_shot_01.mp4")))
            self.assertTrue(os.path.isfile(os.path.join(cp_dir, "audio", "chapter.wav")))
            self.assertFalse(os.path.exists(os.path.join(cp_dir, "state.json.tmp")))

            ch_restored = os.path.join(proj_restored, "work", "ch0001")
            self.assertTrue(ds.pull_checkpoint(ch_restored, "Phàm Nhân", 1))
            self.assertEqual(b"IMG1", open(os.path.join(ch_restored, "images", "scene_0001_shot_01.png"), "rb").read())
            self.assertEqual(b"MP41", open(os.path.join(ch_restored, "motion", "scene_0001_shot_01.mp4"), "rb").read())
            self.assertEqual(b"WAV1", open(os.path.join(ch_restored, "audio", "chapter.wav"), "rb").read())

            self.assertTrue(ds.delete_checkpoint("Phàm Nhân", 1))
            self.assertFalse(os.path.exists(cp_dir))

    def test_checkpoint_work_auto_follows_is_colab(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = DriveSync({"enabled": True, "checkpoint_work": "auto"}, os.path.join(tmp, "u.log"))
            with mock.patch.dict(os.environ, {"AI_STUDIO_IS_COLAB": "1"}):
                self.assertTrue(ds.checkpoint_work_enabled())
            with mock.patch.dict(os.environ, {"AI_STUDIO_IS_COLAB": "0"}):
                self.assertFalse(ds.checkpoint_work_enabled())


class QACharactersOnlyAndVramTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def test_qa_characters_only_skips_empty_shots_and_high_vram_keeps_comfy(self):
        cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
        self.assertTrue(cfg["qa"]["characters_only"])
        self.assertEqual(1, cfg["qa"]["max_rounds"])
        self.assertEqual(1344, cfg["image"]["width"])
        self.assertEqual(768, cfg["image"]["height"])
        self.assertEqual(1664, cfg["casting"]["width"])
        self.assertEqual(928, cfg["casting"]["height"])

        import core.hardware as hw_mod
        self.addCleanup(setattr, hw_mod, "_CACHE", None)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = Project(tmp, "QA Test")
            project.create("QA Test")
            style = load_style("tien_hiep")
            art = load_art_style("donghua_3d")

            compiled = [
                {
                    "index": 1, "scene_index": 1, "shot_in_scene": 1, "text": "Núi non mây mù.",
                    "positive": "misty mountains", "negative": "text", "seed": 11,
                    "reference_images": [], "reference_roles": [],
                    "meta": {"population_mode": "none", "visible_character_ids": [], "subject_en": "misty mountain"},
                },
                {
                    "index": 2, "scene_index": 1, "shot_in_scene": 2, "text": "Kế Duyên đứng trên đỉnh núi.",
                    "positive": "Ke Duyen standing", "negative": "text", "seed": 22,
                    "reference_images": [], "reference_roles": [],
                    "meta": {"population_mode": "single", "visible_character_ids": ["keduyen"], "subject_en": "Ke Duyen"},
                },
            ]

            # 1) GPU 96 GB (>= 80 GB): ComfyUI KHÔNG bị unload khi gọi VLM QA; chỉ chấm shot có nhân vật
            with mock.patch.dict(os.environ, {"AI_STUDIO_VRAM_GB": "96", "AI_STUDIO_RAM_GB": "160"}):
                import core.hardware as hw_mod
                hw_mod._CACHE = None
                studio_96 = Studio(copy.deepcopy(cfg), project, {"no_state_sync": True})
                fake_ollama = _FakeOllama()
                fake_comfy = _TrackingComfy()
                studio_96.ollama = fake_ollama
                studio_96.comfy = fake_comfy
                studio_96.style = style
                studio_96.art = art
                studio_96._images = _RecordingImages()
                state_96 = {}
                work = project.chapter_dir(1)
                studio_96._render_images(compiled, 1, work, state_96)

                # Chỉ gọi VLM 1 lần (cho shot 2 có nhân vật), bỏ qua shot 1 (population=none)
                self.assertEqual(1, len(fake_ollama.qa_prompts))
                self.assertTrue(state_96["images"]["1"]["qa"]["skipped"])
                self.assertEqual("no_visible_characters", state_96["images"]["1"]["qa"]["reason"])
                self.assertFalse(state_96["images"]["2"]["qa"].get("skipped", False))
                # VRAM 96 GB >= 80 GB -> không gọi comfy.free_memory()
                self.assertEqual(0, fake_comfy.free_calls)

            # 2) GPU 48 GB (< 80 GB): ComfyUI PHẢI được unload khi gọi VLM QA
            with mock.patch.dict(os.environ, {"AI_STUDIO_VRAM_GB": "48", "AI_STUDIO_RAM_GB": "64"}):
                import core.hardware as hw_mod
                hw_mod._CACHE = None
                studio_48 = Studio(copy.deepcopy(cfg), project, {"no_state_sync": True})
                fake_ollama2 = _FakeOllama()
                fake_comfy2 = _TrackingComfy()
                studio_48.ollama = fake_ollama2
                studio_48.comfy = fake_comfy2
                studio_48.style = style
                studio_48.art = art
                studio_48._images = _RecordingImages()
                state_48 = {}
                work2 = project.chapter_dir(2)
                studio_48._render_images(compiled, 2, work2, state_48)

                self.assertEqual(1, len(fake_ollama2.qa_prompts))
                self.assertGreaterEqual(fake_comfy2.free_calls, 1)
            set_log_file(None)

    def test_keyframe_resolution_scene_vs_casting(self):
        cfg = read_yaml(os.path.join(ROOT, "config", "settings.yaml"))["image"]
        gen = ImageGenerator(ComfyClient("http://fake"), cfg, load_art_style("donghua_3d"))
        scene_vals = gen._values("qwen_image_edit", "pos", "neg", 1, [])
        cast_vals = gen._values("qwen_image_edit", "pos", "neg", 1, [], width=1664, height=928)
        self.assertEqual((1344, 768), (scene_vals["width"], scene_vals["height"]))
        self.assertEqual((1664, 928), (cast_vals["width"], cast_vals["height"]))


class ShotMergeAndVarietyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.chars = CharacterRegistry(os.path.join(self.tmp.name, "characters.json"))
        self.locs = LocationRegistry(os.path.join(self.tmp.name, "locations.json"))
        self.a = self.chars.upsert_from_analysis({"canonical_name": "Kế Duyên", "gender": "male", "role": "main"}, 1)
        self.b = self.chars.upsert_from_analysis({"canonical_name": "Tô Thanh Tuyết", "gender": "female", "role": "support"}, 1)
        self.loc1 = self.locs.upsert({"name": "Hồ Nước", "description_en": "misty lake"}, 1)
        self.loc2 = self.locs.upsert({"name": "Sảnh Đường", "description_en": "timber hall"}, 1)
        self.style = load_style("tien_hiep")
        self.art = load_art_style("donghua_3d")

    def tearDown(self):
        self.tmp.cleanup()

    def test_shot_merge_merges_short_narration_same_chars_loc_keeps_dialogue_separate(self):
        shots = [
            # Hai shot dẫn truyện ngắn (< 2.5s), cùng nhân vật & địa điểm -> GỘP THÀNH 1 (3.1s)
            {
                "index": 1, "scene_index": 1, "shot_in_scene": 1, "chunk_ids": [0],
                "text": "Kế Duyên bước tới bờ hồ.", "shot_role": "narration",
                "start_ms": 0, "end_ms": 1500, "duration": 1.5,
                "meta": {"shot_role": "narration", "visible_character_ids": [self.a], "location_id": self.loc1, "time_of_day": "day", "action_en": "steps to lake"},
            },
            {
                "index": 2, "scene_index": 1, "shot_in_scene": 2, "chunk_ids": [1],
                "text": "Hắn cầm cần câu lên.", "shot_role": "narration",
                "start_ms": 1500, "end_ms": 3100, "duration": 1.6,
                "meta": {"shot_role": "narration", "visible_character_ids": [self.a], "location_id": self.loc1, "time_of_day": "day", "action_en": "lifts fishing rod"},
            },
            # Shot dẫn truyện ngắn nhưng KHÁC địa điểm -> KHÔNG GỘP
            {
                "index": 3, "scene_index": 1, "shot_in_scene": 3, "chunk_ids": [2],
                "text": "Trong sảnh đường đèn sáng rực.", "shot_role": "narration",
                "start_ms": 3100, "end_ms": 4700, "duration": 1.6,
                "meta": {"shot_role": "narration", "visible_character_ids": [self.a], "location_id": self.loc2, "time_of_day": "day", "action_en": "enters hall"},
            },
            # Shot dẫn truyện ngắn nhưng KHÁC nhân vật -> KHÔNG GỘP
            {
                "index": 4, "scene_index": 1, "shot_in_scene": 4, "chunk_ids": [3],
                "text": "Tô Thanh Tuyết mỉm cười.", "shot_role": "narration",
                "start_ms": 4700, "end_ms": 6200, "duration": 1.5,
                "meta": {"shot_role": "narration", "visible_character_ids": [self.b], "location_id": self.loc2, "time_of_day": "day", "action_en": "smiles warmly"},
            },
            # Hai shot THOẠI ngắn liên tiếp cùng người nói & địa điểm -> KHÔNG GỘP (mỗi câu thoại 1 shot)
            {
                "index": 5, "scene_index": 1, "shot_in_scene": 5, "chunk_ids": [4],
                "text": "“Phu quân!”", "shot_role": "dialogue",
                "start_ms": 6200, "end_ms": 7400, "duration": 1.2,
                "meta": {"shot_role": "dialogue", "speaker_id": self.b, "visible_character_ids": [self.b], "location_id": self.loc2, "time_of_day": "day"},
            },
            {
                "index": 6, "scene_index": 1, "shot_in_scene": 6, "chunk_ids": [5],
                "text": "“Chàng về rồi!”", "shot_role": "dialogue",
                "start_ms": 7400, "end_ms": 8800, "duration": 1.4,
                "meta": {"shot_role": "dialogue", "speaker_id": self.b, "visible_character_ids": [self.b], "location_id": self.loc2, "time_of_day": "day"},
            },
        ]
        merged = SceneDirector.merge_short_narration_shots(shots, min_sec=2.5, max_sec=5.0)
        self.assertEqual(5, len(merged))
        self.assertEqual([0, 1], merged[0]["chunk_ids"])
        self.assertAlmostEqual(3.1, merged[0]["duration"], places=2)
        self.assertEqual([2], merged[1]["chunk_ids"])
        self.assertEqual([3], merged[2]["chunk_ids"])
        # Hai câu thoại vẫn tách riêng
        self.assertEqual([4], merged[3]["chunk_ids"])
        self.assertEqual([5], merged[4]["chunk_ids"])

    def test_shot_variety_rotation_breaks_three_identical_consecutive_shots(self):
        # LLM cố tình trả 5 shot liên tiếp giống hệt nhau trong cùng 1 cảnh
        raw_shots = [
            {
                "index": i + 1, "scene_index": 1, "shot_in_scene": i + 1, "chunk_ids": [i],
                "text": f"Câu {i + 1}", "shot_role": "narration",
                "meta": {
                    "shot_role": "narration",
                    "population_mode": "single",
                    "visible_character_ids": [self.a],
                    "focus_character_id": self.a,
                    "location_id": self.loc1,
                    "shot_type": "medium_shot",
                    "camera_angle": "eye_level",
                    "camera_motion_en": "slow push-in",
                    "action_start_en": "standing quietly",
                    "props_en": "jade sword",
                },
            }
            for i in range(5)
        ]
        varied = SceneDirector.enforce_shot_variety(raw_shots)
        types = [s["meta"]["shot_type"] for s in varied]
        angles = [s["meta"]["camera_angle"] for s in varied]
        moves = [s["meta"]["camera_motion_en"] for s in varied]

        # Không bao giờ có 3 shot liên tiếp cùng (shot_type, visible_chars, pose) hay cùng shot_type
        for i in range(2, len(varied)):
            self.assertFalse(types[i] == types[i - 1] == types[i - 2], f"3 shot_type trùng liên tiếp: {types}")
            self.assertFalse(angles[i] == angles[i - 1] == angles[i - 2], f"3 camera_angle trùng liên tiếp: {angles}")
            self.assertFalse(moves[i] == moves[i - 1] == moves[i - 2], f"3 camera_motion trùng liên tiếp: {moves}")
        self.assertGreaterEqual(len(set(types)), 3)
        self.assertGreaterEqual(len(set(angles)), 3)
        self.assertGreaterEqual(len(set(moves)), 3)

        # Kiểm tra _base.yaml có đủ framing cho các shot_type mới
        framing = self.style["shot_framing"]
        for key in ("establishing_wide", "over_shoulder", "over_shoulder_reaction", "insert", "low_angle", "high_angle", "profile_shot", "three_quarter"):
            self.assertIn(key, framing)

        # Shot thoại liên tiếp cùng 1 người nói: chỉ xoay medium_shot <-> close_up (giữ S2V rõ mặt) và đổi camera_angle
        dlg_shots = [
            {
                "index": i + 1, "scene_index": 2, "shot_in_scene": i + 1, "chunk_ids": [i],
                "text": f"Thoại {i + 1}", "shot_role": "dialogue",
                "meta": {
                    "shot_role": "dialogue",
                    "population_mode": "single",
                    "visible_character_ids": [self.b],
                    "speaker_id": self.b,
                    "shot_type": "medium_shot",
                    "camera_angle": "three_quarter",
                    "action_start_en": "speaking softly",
                },
            }
            for i in range(4)
        ]
        varied_dlg = SceneDirector.enforce_shot_variety(dlg_shots)
        dlg_types = [s["meta"]["shot_type"] for s in varied_dlg]
        self.assertTrue(all(t in ("medium_shot", "close_up") for t in dlg_types))
        self.assertGreater(len(set(dlg_types)), 1)


class StillEstablishingMotionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def test_still_establishing_skips_wan_for_empty_narration_establishing_shots(self):
        cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
        cfg["motion"]["still_establishing"] = True
        cfg["motion"]["lipsync"] = False
        cfg["upload"]["enabled"] = False

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = Project(tmp, "Still Test")
            project.create("Still Test")
            work = project.chapter_dir(1)

            compiled = [
                # Shot 1: narration + population=none + wide_shot -> BỎ QUA Wan (dùng Ken Burns)
                {
                    "index": 1, "scene_index": 1, "shot_in_scene": 1, "chunk_ids": [0],
                    "motion_prompt": "clouds drift", "motion_negative": "", "seed": 1,
                    "motion_override": None,
                    "meta": {"shot_role": "narration", "population_mode": "none", "visible_character_ids": [], "shot_type": "wide_shot", "visual_type": "environment"},
                },
                # Shot 2: narration + population=none + establishing_wide nhưng motion_override=True -> VẪN CHẠY Wan
                {
                    "index": 2, "scene_index": 1, "shot_in_scene": 2, "chunk_ids": [1],
                    "motion_prompt": "river flows", "motion_negative": "", "seed": 2,
                    "motion_override": True,
                    "meta": {"shot_role": "narration", "population_mode": "none", "visible_character_ids": [], "shot_type": "establishing_wide", "visual_type": "environment"},
                },
                # Shot 3: narration có nhân vật -> VẪN CHẠY Wan
                {
                    "index": 3, "scene_index": 1, "shot_in_scene": 3, "chunk_ids": [2],
                    "motion_prompt": "hero walks", "motion_negative": "", "seed": 3,
                    "motion_override": None,
                    "meta": {"shot_role": "narration", "population_mode": "single", "visible_character_ids": ["keduyen"], "shot_type": "medium_shot", "visual_type": "character"},
                },
            ]
            for s in compiled:
                _write_dummy_png(Studio._shot_image_path(work, s))

            studio = Studio(cfg, project, {"no_state_sync": True})
            studio.comfy = _TrackingComfy()
            rec_motion = _RecordingMotion()
            studio._motion = rec_motion
            state = {"images": {str(s["index"]): {"fp": f"fp{s['index']}", "attempt": 0} for s in compiled}}
            durations = {1: 3.0, 2: 3.0, 3: 3.0}

            clips = studio._render_motion(compiled, durations, 1, work, state)
            self.assertNotIn(1, clips)
            self.assertIn(2, clips)
            self.assertIn(3, clips)
            self.assertEqual(2, len(rec_motion.chain_calls))

            # Tắt still_establishing -> cả 3 shot đều chạy Wan
            cfg2 = copy.deepcopy(cfg)
            cfg2["motion"]["still_establishing"] = False
            studio2 = Studio(cfg2, project, {"no_state_sync": True})
            studio2.comfy = _TrackingComfy()
            rec_motion2 = _RecordingMotion()
            studio2._motion = rec_motion2
            clips2 = studio2._render_motion(compiled, durations, 1, work, {"images": state["images"]})
            self.assertEqual({1, 2, 3}, set(clips2.keys()))
            set_log_file(None)


class ColabArtifactsAndScriptsTests(unittest.TestCase):
    def test_colab_notebook_docs_and_start_services_script(self):
        # 1) Notebook hợp lệ nbformat 4 với 7 cell code
        nb_path = os.path.join(ROOT, "colab", "AI_Video_Studio_Colab.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        nb = json.loads(open(nb_path, encoding="utf-8").read())
        self.assertEqual(4, nb["nbformat"])
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(7, len(code_cells))
        all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("https://github.com/SonNPXSE183201/Video_Studio", all_source)
        self.assertIn("INSTALL_PROFILE", all_source)
        self.assertIn("minimal", all_source)
        self.assertIn("/content/runtime", all_source)
        self.assertIn("start_services.sh", all_source)
        self.assertIn("runtime.unassign", all_source)

        # 2) Hướng dẫn Colab tiếng Việt
        doc_path = os.path.join(ROOT, "docs", "HUONG_DAN_COLAB.md")
        self.assertTrue(os.path.isfile(doc_path))
        doc = open(doc_path, encoding="utf-8").read()
        self.assertIn("200", doc)
        self.assertIn("_checkpoint", doc)

        # 3) pod/start_services.sh & pod/setup_pod.sh dùng LF và có đủ hook
        for rel in ("pod/start_services.sh", "pod/setup_pod.sh"):
            raw = open(os.path.join(ROOT, *rel.split("/")), "rb").read()
            self.assertNotIn(b"\r\n", raw, f"{rel} phải dùng LF")
        start_txt = open(os.path.join(ROOT, "pod", "start_services.sh"), encoding="utf-8").read()
        self.assertIn("COMFY_EXTRA_ARGS", start_txt)
        self.assertNotIn('print("--fast fp8_matrix_mult"', start_txt)
        self.assertNotIn('print("--use-sage-attention', start_txt)
        self.assertIn("(8, 9)", start_txt)
        setup_txt = open(os.path.join(ROOT, "pod", "setup_pod.sh"), encoding="utf-8").read()
        self.assertIn("INSTALL_PROFILE", setup_txt)
        self.assertIn("sageattention", setup_txt)
        self.assertIn("start_services.sh", setup_txt)


if __name__ == "__main__":
    unittest.main()
