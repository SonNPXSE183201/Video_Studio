"""Dữ liệu giả cho kiểm thử chuyển thể và CLI, chỉ tạo tệp trong thư mục tạm."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from core.adaptation import (
    load_and_validate_adaptation, split_paragraphs_with_pid, validate_beats, validate_screenplay,
)
from core.project import Project
from core.utils import write_json


RAW = """Tác giả: Thử nghiệm
Buổi sáng, căn phòng ngập nắng.
***
An nhấn nút khởi động máy.
An nói thật to: “Bắt đầu nhé!”
An tự hỏi liệu máy có chạy.
Máy báo: 【Đã sẵn sàng.】
"""


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.paragraphs = split_paragraphs_with_pid(RAW)
        self.data = {
            "chapter": 7, "paragraphs": self.paragraphs,
            "beats": [
                {"id": "b1", "type": "setup", "pids": ["p001"], "importance": 1,
                 "summary_vi": "Phòng sáng.", "characters": [], "location": "phong"},
                {"id": "b2", "type": "action", "pids": ["p002"], "importance": 4,
                 "summary_vi": "Bật máy.", "characters": ["an"], "location": "phong"},
                {"id": "b3", "type": "system", "pids": ["p003", "p004", "p005"], "importance": 5,
                 "summary_vi": "Máy phản hồi.", "characters": ["an"], "location": "phong"},
            ],
            "keep_quotes": [{"pid": "p003", "quote": "Bắt   đầu nhé!", "speaker": "an"}],
        }
        self.lines = [
            {"id": "l1", "kind": "narration", "text_vi": "Nắng tràn vào phòng.",
             "speaker_id": "narrator", "source_refs": ["p001"]},
            {"id": "l2", "kind": "action", "visual_vi": "An nhấn nút.",
             "duration_sec": 3, "source_refs": ["p002"]},
            {"id": "l3", "kind": "dialogue", "text_vi": "Bắt đầu nhé!", "verbatim": True,
             "speaker_id": "an", "source_refs": ["p003"]},
            {"id": "l4", "kind": "inner_thought", "text_vi": "Máy chạy chứ?",
             "speaker_id": "an", "source_refs": ["p004"]},
            {"id": "l5", "kind": "system_voice", "text_vi": "【Đã sẵn sàng.】", "verbatim": True,
             "speaker_id": "system", "source_refs": ["p005"]},
        ]
        self.sp = {"version": 1, "chapter": 7, "scenes": [
            {"id": "s1", "beat_ids": ["b1", "b2", "b3"], "lines": self.lines[:4]},
            {"id": "s2", "beat_ids": ["b3"], "lines": self.lines[4:]},
        ]}

    def beats(self):
        return validate_beats(self.data, self.paragraphs, {"an"}, {"phong"})

    def screenplay(self, **cfg):
        return validate_screenplay(self.sp, self.data["beats"], self.paragraphs, {"an"}, cfg)

    def assert_error(self, result, *parts):
        self.assertFalse(result.ok)
        self.assertTrue(any(all(part in msg for part in parts) for msg in result.errors), result.errors)

    def test_stable_pids_after_cleaning(self):
        self.assertEqual(self.paragraphs, split_paragraphs_with_pid(RAW.replace("\n", "\r\n\r\n")))
        self.assertEqual(self.paragraphs[0], {"pid": "p001", "text": "Buổi sáng, căn phòng ngập nắng."})
        self.assertEqual(self.paragraphs[1]["pid"], "p002")
        self.assertEqual(self.paragraphs[-1]["pid"], "p005")
        self.assertEqual(split_paragraphs_with_pid("a\n" * 101)[100]["pid"], "p101")

    def test_valid_files_and_stats(self):
        self.assertTrue(self.beats().ok)
        self.assertEqual(self.beats().warnings, [])
        result = self.screenplay()
        self.assertTrue(result.ok, result.errors)
        st = result.stats
        self.assertEqual(st["original_chars"], 137)
        self.assertEqual(st["screenplay_chars"], 59)
        self.assertAlmostEqual(st["ratio"], 59 / 137)
        self.assertAlmostEqual(st["estimated_minutes"], (59 / 14 + 3) / 60)
        self.assertEqual(st["action_ratio"], 0.2)
        self.assertEqual(st["missing_important_beats"], 0)

    def test_beat_fields(self):
        original = self.data["beats"][1]
        for key, value, hint in [
            ("id", "b1", "trùng"), ("id", "", "id"), ("type", "other", "type"),
            ("pids", [], "pids"), ("pids", ["p099"], "p099"), ("pids", [None], "pid"),
            ("characters", ["ai"], "ai"), ("characters", "an", "characters"),
            *(("importance", value, "importance") for value in (0, 6, 1.5, True, "5")),
        ]:
            with self.subTest(key=key, value=value):
                self.data["beats"][1] = {**original, key: value}
                self.assert_error(self.beats(), "Beat 2", hint)

    def test_location_and_missing_paragraph_are_warnings(self):
        self.data["beats"][0].update(location="san", pids=["p002"])
        result = self.beats()
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(len(result.warnings), 2)
        self.assertIn("san", result.warnings[0])
        self.assertIn("p001", result.warnings[1])

    def test_keep_quotes_must_match_specific_pid(self):
        for pid, quote in [("p002", "Bắt đầu nhé!"), ("p003", "Bắt đầu đi!"),
                           ("p003", "  "), ("p099", "Bắt đầu nhé!")]:
            with self.subTest(pid=pid, quote=quote):
                self.data["keep_quotes"] = [{"pid": pid, "quote": quote}]
                self.assert_error(self.beats(), "keep_quotes", pid)

    def test_coverage_uses_lines_including_actions(self):
        self.lines[1]["source_refs"] = ["p001"]
        result = self.screenplay()
        self.assert_error(result, "b2", "p002")
        self.assertEqual(result.stats["missing_important_beats"], 1)
        self.data["beats"][1]["importance"] = 3
        self.assertTrue(self.screenplay().ok)
        self.data["beats"][1]["importance"] = 4
        self.lines[0]["source_refs"].append("p002")
        self.assertTrue(self.screenplay().ok)

    def test_line_fields(self):
        for i, key, value, hint in [
            (0, "kind", "unknown", "kind"), (0, "source_refs", [], "source_refs"),
            (0, "source_refs", "p001", "source_refs"), (0, "source_refs", ["p001", "p999"], "p999"),
            (1, "duration_sec", 1.49, "duration_sec"), (1, "duration_sec", 8.1, "duration_sec"),
            (1, "duration_sec", "3", "duration_sec"), (1, "duration_sec", None, "duration_sec"),
            (1, "visual_vi", " ", "visual_vi"), (1, "text_vi", "", "text_vi"),
            (1, "speaker_id", "ghost", "speaker_id"), (2, "speaker_id", "ghost", "speaker_id"),
            (4, "speaker_id", None, "speaker_id"),
            *((i, "text_vi", " ", "text_vi") for i in (0, 2, 3, 4)),
        ]:
            with self.subTest(i=i, key=key, value=value):
                line = self.lines[i]
                old = line.copy()
                line[key] = value
                self.assert_error(self.screenplay(), line["id"], hint)
                line.clear()
                line.update(old)

    def test_duplicate_or_missing_id_across_scenes(self):
        self.lines[4]["id"] = "l1"
        self.assert_error(self.screenplay(), "s2", "trùng", "l1")
        del self.lines[4]["id"]
        self.assert_error(self.screenplay(), "s2", "id")

    def test_verbatim_dialogue_and_system(self):
        for i in (2, 4):
            with self.subTest(i=i):
                line = self.lines[i]
                old = line.copy()
                line["text_vi"] = "Lời biên tập."
                self.assert_error(self.screenplay(), line["id"], "nguyên văn")
                line["verbatim"] = False
                if line["kind"] == "system_voice":
                    # Lời hệ thống 【】 luôn bắt buộc nguyên văn.
                    self.assert_error(self.screenplay(), line["id"], "verbatim=true")
                else:
                    self.assertTrue(self.screenplay().ok)
                line.update(old)
        self.lines[2].update(text_vi="Bắt   đầu nhé!", source_refs=["p002", "p003"])
        self.assertTrue(self.screenplay().ok)
        self.lines[2]["source_refs"] = ["p002"]
        self.assert_error(self.screenplay(), "l3", "nguyên văn")

    def test_order_across_scenes_only_first_reference_counts(self):
        self.lines[3]["source_refs"] = ["p004", "p005"]
        self.lines[4]["source_refs"] = ["p002", "p005"]
        self.assertTrue(self.screenplay().ok)
        self.lines[4]["source_refs"][0] = "p001"
        self.assert_error(self.screenplay(), "l5", "p004", "p001", "flashback")
        self.lines[4]["flashback"] = "false"
        self.assert_error(self.screenplay(), "l5", "flashback")
        self.lines[4]["flashback"] = True
        self.assertTrue(self.screenplay().ok)

    def test_duration_and_ratio_boundaries(self):
        for seconds in (1.5, 8):
            self.lines[1]["duration_sec"] = seconds
            cfg = dict(min_ratio=59/137, max_ratio=59/137, action_ratio=[0.2, 0.2],
                       chars_per_sec=59, max_minutes=(1 + seconds)/60)
            result = self.screenplay(**cfg)
            self.assertTrue(result.ok, result.errors)
            self.assertEqual(result.stats["estimated_minutes"], cfg["max_minutes"])
            cfg["max_minutes"] -= 0.001
            self.assert_error(self.screenplay(**cfg), "phút")

    def test_config(self):
        for cfg, message in [
            ({"min_ratio": 0.5}, "Tỷ lệ chữ"), ({"max_ratio": 0.4}, "Tỷ lệ chữ"),
            ({"action_ratio": (0.21, 0.3)}, "action"), ({"action_ratio": (0, 0.19)}, "action"),
            ({"chars_per_sec": 0}, "chars_per_sec"), ({"max_line_chars": 10}, "l1"),
            ({"action_ratio": [0.2]}, "action_ratio"), ({"max_minutes": "10"}, "max_minutes"),
            ({"min_ratio": 0.8, "max_ratio": 0.2}, "tối thiểu"),
            ({"adapt": {"max_line_chars": 10}}, "l1"),
        ]:
            with self.subTest(cfg=cfg):
                self.assert_error(self.screenplay(**cfg), message)

    def test_defaults_and_narration_limit(self):
        self.lines[0]["text_vi"] = "A"
        self.assert_error(self.screenplay(), "35%")
        self.lines[0]["text_vi"] = "A" * 220
        self.assert_error(self.screenplay(), "60%")
        self.assertTrue(self.screenplay(max_ratio=3).ok)
        self.lines[0]["text_vi"] += "A"
        self.assert_error(self.screenplay(max_ratio=3), "l1", "220")
        self.lines[0]["kind"] = "inner_thought"
        self.assertTrue(self.screenplay(max_ratio=3).ok)
        self.lines[0]["text_vi"] = "A" * 8400
        self.assert_error(self.screenplay(max_ratio=100), "10 phút")

    def test_default_action_range(self):
        action = self.lines[1]
        self.sp["scenes"][0]["lines"].remove(action)
        self.assert_error(self.screenplay(), "action", "10%")
        self.sp["scenes"][0]["lines"].extend([action, {**action, "id": "l6"}, {**action, "id": "l7"}])
        self.assert_error(self.screenplay(), "action", "35%")

    def test_bad_structure_returns_errors(self):
        for data in [None, {}, {"beats": [2]}, {"beats": [], "keep_quotes": "abc"}]:
            self.assertFalse(validate_beats(data, self.paragraphs, set(), set()).ok)
        for sp in [[], {}, {"scenes": [None]}, {"scenes": [{"lines": [1]}]}]:
            self.assertFalse(validate_screenplay(sp, self.data, self.paragraphs, {"an"}, {}).ok)

    def make_project(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Project(tmp.name, "demo")
        self.chapter = Path(self.project.chapters_dir) / "Bai_7.txt"
        self.chapter.parent.mkdir(parents=True)
        self.chapter.write_text(RAW, encoding="utf-8")
        write_json(self.project.characters_path, {"an": {"ten_chuan": "An"}})
        write_json(self.project.locations_path, {"phong": {"name": "Phòng"}})
        root = Path(self.project.root) / "adapt"
        self.beats_path = root / "Chuong_0007.beats.json"
        self.sp_path = root / "Chuong_0007.screenplay.json"
        write_json(str(self.beats_path), self.data)
        write_json(str(self.sp_path), self.sp)
        self.config = Path(tmp.name) / "settings.yaml"
        self.cfg = {"paths": {"projects_dir": tmp.name}}

    def test_loader_uses_original_and_bibles(self):
        self.make_project()
        result = load_and_validate_adaptation(self.project, 7)
        self.assertTrue(result.ok, result.errors)
        self.assertFalse(result.warnings)
        self.assertEqual(result.stats["beats"], 3)
        self.assertEqual(result.stats["lines"], 5)
        self.chapter.write_text(RAW.replace("Bắt đầu", "Kết thúc"), encoding="utf-8")
        result = load_and_validate_adaptation(self.project, 7)
        self.assert_error(result, "paragraphs")
        self.assert_error(result, "keep_quotes", "p003")

    def test_loader_bad_files(self):
        self.make_project()
        self.assert_error(load_and_validate_adaptation(self.project, 8), "chương 8")
        self.sp_path.write_text("{\n!", encoding="utf-8")
        self.beats_path.unlink()
        result = load_and_validate_adaptation(self.project, 7)
        self.assert_error(result, self.sp_path.name, "dòng 2", "cột 1")
        self.assert_error(result, self.beats_path.name)
        write_json(str(self.beats_path), {**self.data, "chapter": 2})
        self.sp_path.unlink()
        result = load_and_validate_adaptation(self.project, 7)
        self.assert_error(result, self.beats_path.name, "chapter")
        self.assert_error(result, self.sp_path.name)

    def test_loader_reports_errors_from_both_files(self):
        self.make_project()
        self.data["beats"][0]["characters"] = ["binh"]
        self.lines[2]["text_vi"] = "Bắt đầu ngay!"
        write_json(str(self.beats_path), self.data)
        write_json(str(self.sp_path), self.sp)
        result = load_and_validate_adaptation(self.project, 7)
        self.assert_error(result, "b1", "binh")
        self.assert_error(result, "l3", "nguyên văn")
        self.beats_path.unlink()
        result = load_and_validate_adaptation(self.project, 7)
        self.assert_error(result, self.beats_path.name)
        self.assert_error(result, "l3", "nguyên văn")
        self.assertNotIn("missing_important_beats", result.stats)

    def run_cli(self):
        self.config.write_text(json.dumps(self.cfg), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(Path(__file__).resolve().parents[1] / "studio.py"),
             "--config", str(self.config), "adapt-check", "demo", "--ch", "7"],
            capture_output=True, encoding="utf-8", timeout=30,
        )

    def test_cli_only_warns_for_unknown_location_and_respects_config(self):
        self.make_project()
        self.data["beats"][1]["location"] = "san"
        write_json(str(self.beats_path), self.data)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in ("[OK]", "CẢNH BÁO", "san", "59/137", "20.00%", "phút"):
            self.assertIn(token, result.stdout)
        self.cfg["adapt"] = {"max_line_chars": 10}
        result = self.run_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("KHÔNG HỢP LỆ", result.stdout)
        self.assertIn("l1", result.stdout)
        self.assertIn("10 ký tự", result.stdout)
        self.assertEqual(set(self.sp_path.parent.iterdir()), {self.beats_path, self.sp_path})
