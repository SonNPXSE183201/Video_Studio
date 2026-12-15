"""Integration tests for wiring Workstreams A-D, pilot mode, VieNeu voices, Drive layout, and CLI."""
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from core.drive_sync import DriveSync
from core.pipeline import Studio
from core.project import Project
from core.style import list_art_styles
from core.utils import read_json, read_yaml, set_log_file, write_yaml
from core.voice_casting import NARRATOR_VOICE
import studio as studio_cli
from tests.test_e2e import (
    CHAPTER,
    FAKE_VIENEU_PRESETS,
    FakeASR,
    FakeComfy,
    FakeImages,
    FakeMotion,
    FakeOllama,
    probe,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _base_cfg():
    cfg = copy.deepcopy(read_yaml(os.path.join(ROOT, "config", "settings.yaml")))
    cfg.setdefault("director", {})["external_required"] = False  # test luồng Ollama dự phòng
    cfg["video"].update({
        "resolution": [640, 360],
        "fps": 12,
        "encoder": "libx264",
        "x264_preset": "ultrafast",
        "ken_burns": {"zoom": 1.1, "supersample": 1},
    })
    cfg["video"]["bgm"]["enabled"] = False
    cfg["upload"]["enabled"] = False
    cfg["qa"]["enabled"] = False
    cfg["casting"]["enabled"] = True
    cfg["casting"]["candidates"] = 1
    cfg["casting"]["min_scenes"] = 1
    cfg["casting"]["min_mentions"] = 1
    cfg["motion"]["still_establishing"] = False
    return cfg


class BatchFakeTTS:
    """Fake VieNeu TTS exercising the batched synthesize_batch + VoiceCaster path."""

    backend = "vieneu"
    sample_rate = 48000
    default_voice = NARRATOR_VOICE

    def __init__(self):
        self.batch_calls = []

    def list_voices(self, force_load=False):
        return list(FAKE_VIENEU_PRESETS)

    def synthesize_batch(self, texts, voice=None, ref_audio=None, ref_text=None, seed=1234, voices=None, sampling_override=None):
        chosen = list(voices) if voices is not None else [voice or self.default_voice] * len(texts)
        self.batch_calls.append({"texts": list(texts), "voices": chosen, "seed": seed})
        out = []
        sr = self.sample_rate
        for text in texts:
            seconds = max(0.5, len(text) / 18.0)
            t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
            sig = (0.25 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
            out.append((sig, sr))
        return out

    def unload(self, stop_worker=True):
        pass


class SettingsAndDriveLayoutTests(unittest.TestCase):
    def test_settings_defaults_match_contract(self):
        cfg = read_yaml(os.path.join(ROOT, "config", "settings.yaml"))
        self.assertEqual("vieneu", cfg["tts"]["backend"])
        self.assertEqual("single", cfg["tts"]["voice_mode"])
        self.assertEqual("Ngọc Huyền", cfg["tts"]["narrator_voice"])
        self.assertEqual("donghua_3d", cfg["series"]["default_art_style"])
        self.assertIn("anime_cn", list_art_styles())
        self.assertIn("donghua_3d", list_art_styles())
        self.assertEqual("1zhjUmFAQ8lqrx_0pgXdAG_45G7kssl7i", cfg["upload"]["root_folder_id"])
        self.assertEqual("AI_Video_Studio", cfg["upload"]["base_folder"])
        self.assertTrue(cfg["upload"]["state_sync"])
        self.assertEqual("_state", cfg["upload"]["state_subfolder"])
        self.assertIn("continuity", cfg["motion"])
        self.assertTrue(cfg["motion"]["still_establishing"])
        self.assertIn("min_disk_free_gb", cfg["runpod"])

    def test_drive_destinations_under_ai_video_studio_folder(self):
        cfg = read_yaml(os.path.join(ROOT, "config", "settings.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            drive = DriveSync(cfg["upload"], os.path.join(tmp, "upload.log"))
            root_id = "1zhjUmFAQ8lqrx_0pgXdAG_45G7kssl7i"
            self.assertEqual(
                ["gdrive:AI_Video_Studio/Phàm Nhân/chapters", "--drive-root-folder-id", root_id],
                drive.destination("Phàm Nhân/chapters"),
            )
            self.assertEqual(
                ["gdrive:AI_Video_Studio/Phàm Nhân/review", "--drive-root-folder-id", root_id],
                drive.destination("Phàm Nhân/review"),
            )
            self.assertEqual(
                ["gdrive:AI_Video_Studio/Phàm Nhân/_state", "--drive-root-folder-id", root_id],
                drive.state_destination("Phàm Nhân"),
            )

    def test_new_project_defaults_to_donghua_3d(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Project(tmp, "Tu Tiên Mới")
            project.create("Tu Tiên Mới")
            series = project.load_series()
            self.assertEqual("donghua_3d", series["art_style"])


class VoiceAndDriveStateIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def _make_sample_project(self, tmp):
        project = Project(tmp, "Tiên Hiệp Test")
        project.create("Tiên Hiệp Test")
        text = (
            "Chương 1: Đêm ở Tằng Đầu Thị\n\n"
            "Màn đêm buông xuống trên hồ nước lặng sóng. Kế Duyên cầm cần câu trúc đứng bên bờ.\n\n"
            'Kế Duyên nói: "Kế Duyên ta thấy hôm nay cá cắn câu sớm hơn mọi khi."\n\n'
            'Hoàng lão đầu cười đáp: "Tiểu tử, ngươi lại câu được cá lớn rồi sao?"\n\n'
            'Một tên tiểu nhị qua đường nói: "Khách quan cẩn thận trơn trượt!"\n'
        )
        with open(os.path.join(project.chapters_dir, "Chuong_0001.txt"), "w", encoding="utf-8") as handle:
            handle.write(text)
        return project

    def test_vieneu_per_character_voice_casting_and_speaker_track_and_drive_sync(self):
        cfg = _base_cfg()
        cfg["upload"]["enabled"] = True
        cfg["upload"]["state_sync"] = True
        cfg["asr"]["enabled"] = False
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = self._make_sample_project(tmp)
            studio = Studio(cfg, project, {"until": "motion", "voice_mode": "per_character"})
            fake_tts = BatchFakeTTS()
            studio.tts = studio.audio.tts = fake_tts
            studio.ollama, studio.comfy = FakeOllama(), FakeComfy()
            studio._images, studio._motion = FakeImages(), FakeMotion()

            pull_calls = []
            push_calls = []
            studio.drive.available = lambda: True
            studio.drive.pull_state = lambda pdir, sname, include_chapters=True: (pull_calls.append(sname) or False)
            studio.drive.push_state = lambda pdir, sname: (push_calls.append(sname) or True)
            studio.drive.upload = lambda path, sub="", delete_after=False: True

            self.assertTrue(studio.run(finish=False))

            # 1. PropRegistry wired & saved
            self.assertTrue(os.path.exists(project.props_path))
            self.assertIn("cancautruc", studio.props.props)

            # 2. VoiceCaster locked character voices (never Ngọc Huyền) and persisted them
            reloaded_chars = read_json(project.characters_path)
            keduyen_voice = reloaded_chars["keduyen"].get("voice_id")
            self.assertTrue(keduyen_voice)
            self.assertNotEqual(NARRATOR_VOICE, keduyen_voice)
            self.assertIn(keduyen_voice, {p["id"] for p in FAKE_VIENEU_PRESETS})

            # 3. synthesize_batch received narrator voice for narration & character voice for dialogue
            all_voices = [v for call in fake_tts.batch_calls for v in call["voices"]]
            self.assertIn(NARRATOR_VOICE, all_voices)
            self.assertIn(keduyen_voice, all_voices)

            # 4. Timeline contains speaker_id, kind, voice
            timeline = read_json(os.path.join(project.work_dir, "ch0001", "audio", "timeline.json"))
            self.assertTrue(any(c.get("speaker_id") == "keduyen" and c.get("voice") == keduyen_voice for c in timeline["chunks"]))
            self.assertTrue(any(c.get("kind") == "narration" and c.get("voice") == NARRATOR_VOICE for c in timeline["chunks"]))

            # 5. Speaker-track S2V lip-sync resampled to 16 kHz mono
            self.assertTrue(studio._motion.s2v_calls)
            self.assertTrue(all(call["sr"] == 16000 for call in studio._motion.s2v_calls))

            # 6. Drive pull_state at start; push_state after voice cast / ref casting / chapter / finally
            self.assertEqual(1, len(pull_calls))
            self.assertGreaterEqual(len(push_calls), 3)

    def test_vieneu_single_voice_mode_and_no_state_sync(self):
        cfg = _base_cfg()
        cfg["upload"]["enabled"] = True
        cfg["asr"]["enabled"] = False
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = self._make_sample_project(tmp)
            studio = Studio(cfg, project, {"until": "audio", "voice_mode": "single", "no_state_sync": True})
            fake_tts = BatchFakeTTS()
            studio.tts = studio.audio.tts = fake_tts
            studio.ollama, studio.comfy = FakeOllama(), FakeComfy()

            pull_calls, push_calls = [], []
            studio.drive.available = lambda: True
            studio.drive.pull_state = lambda *a, **kw: pull_calls.append(a) or True
            studio.drive.push_state = lambda *a, **kw: push_calls.append(a) or True

            self.assertTrue(studio.run(finish=False))
            all_voices = [v for call in fake_tts.batch_calls for v in call["voices"]]
            self.assertTrue(all_voices)
            self.assertEqual({NARRATOR_VOICE}, set(all_voices))
            self.assertEqual([], pull_calls)
            self.assertEqual([], push_calls)

    def test_motion_continuity_reanchor_and_continuation_wiring(self):
        cfg = _base_cfg()
        cfg["asr"]["enabled"] = False
        cfg["motion"]["lipsync"] = False
        cfg["motion"]["continuity"] = {
            "enabled": True,
            "first_last_frame": True,
            "reanchor_each_clip": True,
            "first_last_node": "WanFirstLastFrameToVideo",
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = self._make_sample_project(tmp)
            write_yaml(project.overrides_path, {
                "chapters": {1: {"scenes": {2: {"continuation": True}}}}
            })
            studio = Studio(cfg, project, {"until": "motion"})
            fake_tts = BatchFakeTTS()
            studio.tts = studio.audio.tts = fake_tts
            studio.ollama, studio.comfy = FakeOllama(), FakeComfy()
            studio._images, studio._motion = FakeImages(), FakeMotion()

            self.assertTrue(studio.run(finish=False))
            self.assertTrue(studio._motion.chain_calls)
            self.assertTrue(all(c["reanchor"] is True for c in studio._motion.chain_calls))
            self.assertEqual(1, len(studio._motion.continuation_calls))


@unittest.skipUnless(shutil.which("ffmpeg") and os.path.exists(CHAPTER), "cần ffmpeg và chương mẫu")
class PilotModeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_log_file, None)

    def test_pilot_mode_max_scenes_renders_uploads_and_does_not_mark_done(self):
        cfg = _base_cfg()
        cfg["upload"]["enabled"] = True
        cfg["asr"]["enabled"] = False
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            project = Project(tmp, "Pilot Series")
            project.create("Pilot Series")
            with open(CHAPTER, encoding="utf-8") as handle:
                paragraphs = [p for p in handle.read().split("\n") if p.strip()][:40]
            with open(os.path.join(project.chapters_dir, "Chuong_0001.txt"), "w", encoding="utf-8") as handle:
                handle.write("\n\n".join(paragraphs))

            studio = Studio(cfg, project, {"max_scenes": 3, "no_state_sync": True})
            fake_tts = BatchFakeTTS()
            studio.tts = studio.audio.tts = fake_tts
            studio.ollama, studio.comfy = FakeOllama(), FakeComfy()
            studio._images, studio._motion = FakeImages(), FakeMotion()

            uploads = []
            studio.drive.available = lambda: True
            studio.drive.upload = lambda path, sub="", delete_after=False: (
                uploads.append((os.path.basename(path), sub)) or True
            )

            self.assertTrue(studio.run(finish=True))

            # Pilot đếm 3 SCENES và render đầy đủ toàn bộ các shot của 3 cảnh đó
            pilot_scenes = read_json(os.path.join(project.work_dir, "ch0001", "scenes_pilot_3.json"))["scenes"]
            pilot_prompts = read_json(os.path.join(project.work_dir, "ch0001", "prompts_pilot_3.json"))
            self.assertEqual(3, len(pilot_scenes))
            self.assertGreaterEqual(len(pilot_prompts), 3)
            scene_draws = [p for p in studio._images.calls if "scene_" in p]
            self.assertEqual(len(pilot_prompts), len(scene_draws))
            self.assertEqual(len(pilot_prompts), studio._motion.calls + len(studio._motion.s2v_calls))

            # Audio only synthesized for chunks belonging to those 3 scenes
            expected_chunk_count = sum(len(s["chunk_ids"]) for s in pilot_scenes)
            pilot_timeline = read_json(os.path.join(project.work_dir, "ch0001", "audio", "timeline_pilot_3.json"))
            self.assertEqual(expected_chunk_count, len(pilot_timeline["chunks"]))
            self.assertLess(expected_chunk_count, 20)

            # Output video is Chuong_0001_pilot.mp4 and matches pilot timeline duration
            pilot_mp4 = project.chapter_pilot_video_path(1)
            self.assertTrue(pilot_mp4.endswith("Chuong_0001_pilot.mp4"))
            self.assertTrue(os.path.exists(pilot_mp4))
            self.assertFalse(os.path.exists(project.chapter_video_path(1)))
            streams = probe(pilot_mp4)
            self.assertAlmostEqual(pilot_timeline["total_duration_sec"], streams["video"], delta=0.3)
            self.assertAlmostEqual(streams["audio"], streams["video"], delta=0.3)

            # Pilot video uploaded to <Series>/chapters, and chapter is NOT marked .done
            self.assertIn(("Chuong_0001_pilot.mp4", "Pilot Series/chapters"), uploads)
            self.assertFalse(project.is_done(1))
            self.assertFalse(os.path.exists(project.episodes_state_path))


class CLIIntegrationTests(unittest.TestCase):
    def test_cli_voices_and_sync_commands(self):
        cfg = _base_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            cfg["paths"]["projects_dir"] = tmp
            # voices command
            buf = io.StringIO()
            with mock.patch("core.tts_engine.TTSEngine.list_voices", return_value=list(FAKE_VIENEU_PRESETS)), \
                 mock.patch("core.tts_engine.TTSEngine.unload"), \
                 redirect_stdout(buf):
                studio_cli.cmd_voices(cfg, mock.Mock())
            output = buf.getvalue()
            self.assertIn("Ngọc Huyền", output)
            self.assertIn("narrator", output)
            self.assertIn("Anh Khôi", output)

            # sync pull creates project folder if missing and invokes pull_state
            import argparse

            pull_args = []
            with mock.patch("core.drive_sync.DriveSync.pull_state", side_effect=lambda p, s, include_chapters=True: (pull_args.append((p, s)) or True)):
                with self.assertRaises(SystemExit) as cm:
                    studio_cli.cmd_sync(cfg, argparse.Namespace(name="Phàm Nhân", action="pull", chapters_folder=None))
                self.assertEqual(0, cm.exception.code)
            self.assertEqual(1, len(pull_args))
            self.assertEqual("Phàm Nhân", pull_args[0][1])

            # sync push invokes push_state
            push_args = []
            with mock.patch("core.drive_sync.DriveSync.push_state", side_effect=lambda p, s: (push_args.append((p, s)) or True)):
                with self.assertRaises(SystemExit) as cm:
                    studio_cli.cmd_sync(cfg, argparse.Namespace(name="Phàm Nhân", action="push", chapters_folder=None))
                self.assertEqual(0, cm.exception.code)
            self.assertEqual(1, len(push_args))


if __name__ == "__main__":
    unittest.main()
