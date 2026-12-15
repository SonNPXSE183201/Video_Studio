"""Unit tests cho Workstream D: container-disk-only pod, Drive state sync, project state paths, hardware disk check."""
import os
import tempfile
import unittest
from unittest import mock

from core.drive_sync import DriveSync
from core.hardware import DISK_WARN_GB, check_disk_space, detect, disk_usage_gb, warn_if_low_disk
from core.project import (
    Project,
    is_persistent_state_path,
    list_persistent_state_paths,
    state_rclone_filters,
)


class HardwareDiskTests(unittest.TestCase):
    def test_disk_space_warns_below_60gb(self):
        with mock.patch.dict(os.environ, {"AI_STUDIO_DISK_FREE_GB": "42.5"}):
            info = check_disk_space("/")
            self.assertEqual(42.5, info["free_gb"])
            self.assertEqual(DISK_WARN_GB, info["min_free_gb"])
            self.assertTrue(info["low"])
            self.assertIn("42.5 GB", info["warning"])
            self.assertIn("60 GB", info["warning"])

    def test_disk_space_ok_at_or_above_60gb(self):
        with mock.patch.dict(os.environ, {"AI_STUDIO_DISK_FREE_GB": "120.0"}):
            info = check_disk_space("/")
            self.assertEqual(120.0, info["free_gb"])
            self.assertFalse(info["low"])
            self.assertEqual("", info["warning"])

    def test_detect_reports_disk_fields_and_logs_warning_when_low(self):
        import core.hardware as hw_mod

        self.addCleanup(setattr, hw_mod, "_CACHE", None)
        with mock.patch.dict(
            os.environ,
            {"AI_STUDIO_DISK_FREE_GB": "35.0", "AI_STUDIO_VRAM_GB": "48", "AI_STUDIO_RAM_GB": "94"},
        ):
            with mock.patch("core.hardware.log") as mock_log:
                hw = detect(refresh=True)
                self.assertEqual(35.0, hw["disk_free_gb"])
                self.assertGreater(hw["disk_total_gb"], 0)
                self.assertTrue(hw["disk_low"])
                self.assertTrue(mock_log.called)
        with mock.patch.dict(
            os.environ,
            {"AI_STUDIO_DISK_FREE_GB": "180.0", "AI_STUDIO_VRAM_GB": "48", "AI_STUDIO_RAM_GB": "94"},
        ):
            hw2 = detect(refresh=True)
            self.assertFalse(hw2["disk_low"])

    def test_warn_if_low_disk_uses_existing_ancestor_for_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "does_not_exist", "nested")
            with mock.patch.dict(os.environ, {"AI_STUDIO_DISK_FREE_GB": "25.0"}):
                with mock.patch("core.hardware.log") as mock_log:
                    info = warn_if_low_disk(missing)
                    self.assertTrue(info["low"])
                    self.assertTrue(mock_log.called)
            stats = disk_usage_gb(missing)
            self.assertGreater(stats["total_gb"], 0)


class ProjectPersistentStateTests(unittest.TestCase):
    def test_is_persistent_state_path_policy(self):
        should_include = [
            "series.yaml",
            "series.json",
            "overrides.yaml",
            "voice_map.json",
            "bible/characters.json",
            "bible/locations.json",
            "bible/props.json",
            "bible/glossary.json",
            "bible/voice_map.json",
            "bible/summaries.json",
            "refs/linh_phong.png",
            "refs/outfits/linh_phong_ch1.jpg",
            "refs/locations/thanh_van_tong.webp",
            "refs/props/phi_kiem.png",
            "voice/voice.wav",
            "voice/voice.txt",
            "work/episodes.json",
            "work/summaries.json",
            "work/ch0001/.done",
            "work/ch0001/state.json",
            "work/ch0001/scenes.json",
            "work/ch0001/prompts.json",
            "work/ch0001/summary.json",
            "work/ch0001/summary.txt",
            "work/ch0001/chapter_summary.json",
        ]
        should_exclude = [
            "work/_cache/abc.wav",
            "work/ch0001/images/scene_001.png",
            "work/ch0001/motion/scene_001.mp4",
            "work/ch0001/audio/full.wav",
            "work/ch0001/render/chapter.mp4",
            "output/episodes/Tap_001.mp4",
            "output/chapters/Chuong_0001.mp4",
            "output/storyboards/Chuong_0001.jpg",
            "logs/studio.log",
            "chapters/Chuong_0001.txt",
            "bible/characters.json.tmp",
            "refs/test.part",
            "refs/clip.mp4",
            "work/ch0001/state.json.uploaded",
            "random_file.bin",
        ]
        for rel in should_include:
            self.assertTrue(is_persistent_state_path(rel), f"Phải giữ lại: {rel}")
        for rel in should_exclude:
            self.assertFalse(is_persistent_state_path(rel), f"Phải loại trừ: {rel}")

    def test_project_lists_only_persistent_state_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Project(tmp, "Phàm Nhân Tu Tiên")
            project.create("Phàm Nhân Tu Tiên")
            # Tạo cả file bền vững và file trung gian nặng
            files_to_create = {
                "bible/characters.json": "{}",
                "bible/locations.json": "{}",
                "bible/props.json": "{}",
                "bible/voice_map.json": "{}",
                "refs/han_lap.png": "PNG",
                "refs/outfits/han_lap_ch1.png": "PNG",
                "refs/locations/that_huyen_mon.jpg": "JPG",
                "refs/props/chuong_thien_binh.png": "PNG",
                "work/episodes.json": "{}",
                "work/ch0001/.done": "{}",
                "work/ch0001/state.json": "{}",
                "work/ch0001/summary.json": "{}",
                # File nặng phải bị loại
                "chapters/Chuong_0001.txt": "Chương 1",
                "work/_cache/tts_1.wav": "WAV",
                "work/ch0001/images/scene_001.png": "BIG",
                "work/ch0001/motion/scene_001.mp4": "BIG",
                "work/ch0001/audio/chapter.wav": "BIG",
                "work/ch0001/render/chapter.mp4": "BIG",
                "output/episodes/Tap_001.mp4": "BIG",
                "logs/studio.log": "LOG",
                "bible/characters.json.tmp": "TMP",
            }
            for rel, content in files_to_create.items():
                full = os.path.join(project.root, *rel.split("/"))
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as handle:
                    handle.write(content)

            paths = project.persistent_state_paths()
            self.assertEqual(paths, list_persistent_state_paths(project.root))
            self.assertIn("series.yaml", paths)
            self.assertIn("overrides.yaml", paths)
            self.assertIn("bible/glossary.json", paths)
            self.assertIn("bible/props.json", paths)
            self.assertIn("bible/voice_map.json", paths)
            self.assertIn("refs/han_lap.png", paths)
            self.assertIn("refs/outfits/han_lap_ch1.png", paths)
            self.assertIn("work/ch0001/.done", paths)
            self.assertIn("work/ch0001/summary.json", paths)

            for heavy in (
                "chapters/Chuong_0001.txt",
                "work/_cache/tts_1.wav",
                "work/ch0001/images/scene_001.png",
                "work/ch0001/motion/scene_001.mp4",
                "work/ch0001/audio/chapter.wav",
                "work/ch0001/render/chapter.mp4",
                "output/episodes/Tap_001.mp4",
                "logs/studio.log",
                "bible/characters.json.tmp",
            ):
                self.assertNotIn(heavy, paths)

            self.assertGreater(project.persistent_state_size_bytes(), 0)

    def test_state_rclone_filters_order(self):
        filters = state_rclone_filters()
        self.assertEqual("- **", filters[-1])
        self.assertIn("- /work/ch*/images/**", filters)
        self.assertIn("- /work/ch*/motion/**", filters)
        self.assertIn("- /work/ch*/audio/**", filters)
        self.assertIn("- /work/ch*/render/**", filters)
        self.assertIn("- /output/**", filters)
        self.assertIn("+ /bible/**", filters)
        self.assertIn("+ /refs/**", filters)
        self.assertIn("+ /work/ch*/.done", filters)
        # Các rule loại trừ thư mục nặng phải đứng trước rule include
        self.assertLess(filters.index("- /work/ch*/images/**"), filters.index("+ /bible/**"))


class DriveSyncStateTests(unittest.TestCase):
    def _make_drive(self, tmp, extra_cfg=None):
        conf = os.path.join(tmp, "rclone.conf")
        with open(conf, "w", encoding="utf-8") as handle:
            handle.write("[gdrive]\ntype = drive\n")
        cfg = {
            "enabled": True,
            "remote": "gdrive",
            "root_folder_id": "ROOT123",
            "config_path": conf,
        }
        if extra_cfg:
            cfg.update(extra_cfg)
        return DriveSync(cfg, os.path.join(tmp, "upload.log"))

    def test_state_destination_and_chapters_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = self._make_drive(tmp, {"chapters_folder": "input_chapters"})
            self.assertEqual(
                ["gdrive:Phàm Nhân/_state", "--drive-root-folder-id", "ROOT123"],
                drive.state_destination("Phàm Nhân"),
            )
            self.assertEqual(
                ["gdrive:Phàm Nhân/input_chapters", "--drive-root-folder-id", "ROOT123"],
                drive.chapters_source("Phàm Nhân"),
            )
            # Remote đầy đủ (chứa dấu :)
            self.assertEqual(
                ["gdrive:KhoTruyen/PhamNhan"],
                drive.chapters_source("Phàm Nhân", chapters_folder="gdrive:KhoTruyen/PhamNhan/"),
            )
            # Dùng chapters_folder_id riêng
            drive2 = self._make_drive(tmp, {"chapters_folder_id": "CHAP_ID_99"})
            self.assertEqual(
                ["gdrive:", "--drive-root-folder-id", "CHAP_ID_99"],
                drive2.chapters_source("Phàm Nhân"),
            )
            # Chưa cấu hình -> None
            drive3 = self._make_drive(tmp)
            self.assertIsNone(drive3.chapters_source("Phàm Nhân"))

    def test_push_state_invokes_rclone_with_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "proj")
            os.makedirs(project_dir, exist_ok=True)
            drive = self._make_drive(tmp)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", return_value="/usr/bin/rclone"), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                ok = drive.push_state(project_dir, "Tiên Nghịch")

            self.assertTrue(ok)
            self.assertEqual(1, len(calls))
            cmd = calls[0]
            self.assertEqual(["rclone", "copy", project_dir, "gdrive:Tiên Nghịch/_state"], cmd[:4])
            self.assertIn("--drive-root-folder-id", cmd)
            self.assertIn("ROOT123", cmd)
            self.assertIn("--filter", cmd)
            self.assertIn("+ /bible/**", cmd)
            self.assertIn("- /work/ch*/images/**", cmd)

    def test_pull_state_pulls_state_and_optional_chapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "proj_fresh")
            drive = self._make_drive(tmp, {"chapters_folder": "chapters"})
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", return_value="/usr/bin/rclone"), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                ok = drive.pull_state(project_dir, "Tiên Nghịch")

            self.assertTrue(ok)
            self.assertTrue(os.path.isdir(project_dir))
            self.assertTrue(os.path.isdir(os.path.join(project_dir, "chapters")))
            self.assertEqual(2, len(calls))
            # Lệnh 1: kéo _state
            self.assertEqual(["rclone", "copy", "gdrive:Tiên Nghịch/_state", project_dir], calls[0][:4])
            # Lệnh 2: kéo chapters (*.txt)
            self.assertEqual(
                ["rclone", "copy", "gdrive:Tiên Nghịch/chapters", os.path.join(project_dir, "chapters")],
                calls[1][:4],
            )
            self.assertIn("+ *.txt", calls[1])

    def test_pull_state_without_chapters_config_only_pulls_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "proj_no_ch")
            drive = self._make_drive(tmp)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", return_value="/usr/bin/rclone"), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                ok = drive.pull_state(project_dir, "Tiên Nghịch")

            self.assertTrue(ok)
            self.assertEqual(1, len(calls))

    def test_push_pull_return_false_when_disabled_or_missing_rclone(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "proj")
            os.makedirs(project_dir, exist_ok=True)
            drive = self._make_drive(tmp, {"enabled": False})
            self.assertFalse(drive.push_state(project_dir, "S"))
            self.assertFalse(drive.pull_state(project_dir, "S"))
            drive_enabled = self._make_drive(tmp)
            with mock.patch("shutil.which", return_value=None):
                self.assertFalse(drive_enabled.push_state(project_dir, "S"))
                self.assertFalse(drive_enabled.pull_state(project_dir, "S"))


class ShellScriptsHygieneTests(unittest.TestCase):
    def test_scripts_have_lf_and_expected_hooks(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in ("pod/setup_pod.sh", "pod/bootstrap.sh", "run.sh", "setup.sh"):
            path = os.path.join(root, *rel.split("/"))
            with open(path, "rb") as handle:
                raw = handle.read()
            self.assertNotIn(b"\r\n", raw, f"{rel} không được có CRLF")
        with open(os.path.join(root, "pod", "setup_pod.sh"), encoding="utf-8") as handle:
            setup_text = handle.read()
        self.assertIn("setup_vieneu.sh", setup_text)
        self.assertIn("HF_HUB_ENABLE_HF_TRANSFER", setup_text)
        self.assertIn("/opt/ai-video-studio-runtime", setup_text)
        self.assertIn("TỔNG KẾT THỜI GIAN", setup_text)


if __name__ == "__main__":
    unittest.main()
