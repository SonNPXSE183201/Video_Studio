"""Mỗi bộ truyện là một dự án độc lập trong projects/<slug>/."""
import fnmatch
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from core.utils import read_json, read_yaml, slugify, write_json, write_yaml

SERIES_HEADER = """# ==========================================================================
# HỒ SƠ BỘ TRUYỆN - tool tự điền khi chạy lần đầu (genre/art_style: auto).
# Muốn đổi thể loại/phong cách: sửa giá trị rồi chạy lại `studio.py run`.
# Danh sách thể loại, chủ đề, phong cách vẽ: python studio.py styles
#
# themes: chủ đề cộng thêm vào thể loại, ví dụ [kinh_doanh, quan_truong, dau_tri]
# genre_by_chapter: đổi thời đại theo chương (truyện trọng sinh kéo dài nhiều năm), ví dụ:
#   genre_by_chapter:
#     "1-150": do_thi_tq_1990s
#     "151-400": do_thi_tq_2000s
#     "401-": do_thi_tq_2010s
# ==========================================================================
"""

DEFAULT_SERIES: Dict[str, Any] = {
    "title": "",
    "drive_folder": "",            # tên thư mục trên Drive; để trống = dùng title
    "genre": "auto",
    "themes": "auto",
    "genre_by_chapter": {},
    "art_style": "donghua_3d",
    "setting_en": "",
    "era_en": "",
    "analysis_note": "",
    "voice": {
        "mode": "",                # để trống = dùng settings.yaml (single) | single | per_character
        "overrides": {},
        "ref_audio": "assets/voices/default.wav",
        "ref_text": "assets/voices/default.txt",
    },
    "chapters_per_episode": 10,
    "watermark": "",
}

OVERRIDES_TEMPLATE = """# Sửa tay từng cảnh mà không cần UI. Ví dụ:
# chapters:
#   3:
#     scenes:
#       12:
#         subject_en: "a young man in a white shirt stands at a bus stop in the rain"
#         location_id: "tram_xe_buyt"
#         characters: ["lamphong"]
#         extra_en: "night, neon reflections"
#         motion: true          # ép tạo/không tạo chuyển động cho cảnh này
# Sau khi sửa: python studio.py redo <du_an> --ch 3 --scene 12 --stage image
chapters: {}
"""


def chapter_number(path: str, fallback: int) -> int:
    match = re.search(r"\d+", os.path.basename(path))
    return int(match.group()) if match else fallback


# Quy tắc lọc trạng thái bền vững cho rclone (`--filter`), áp dụng theo thứ tự (khớp đầu tiên thắng).
# Chỉ đồng bộ bible JSON, ảnh tham chiếu (nhân vật/trang phục/địa điểm/đạo cụ), voice map,
# series.yaml/json, glossary, dấu `.done` và tóm tắt chương; TUYỆT ĐỐI không đồng bộ file nặng.
STATE_RCLONE_FILTERS: Tuple[str, ...] = (
    "- *.tmp",
    "- *.part",
    "- *.uploaded",
    "- *.mp4",
    "- *.mkv",
    "- *.mov",
    "- *.avi",
    "- /work/_cache/**",
    "- /work/ch*/images/**",
    "- /work/ch*/motion/**",
    "- /work/ch*/audio/**",
    "- /work/ch*/render/**",
    "- /output/**",
    "- /logs/**",
    "- /chapters/**",
    "+ /series.yaml",
    "+ /series.json",
    "+ /overrides.yaml",
    "+ /voice_map.json",
    "+ /bible/**",
    "+ /refs/**",
    "+ /voice/**",
    "+ /work/episodes.json",
    "+ /work/summaries.json",
    "+ /work/chapter_summaries.json",
    "+ /work/ch*/.done",
    "+ /work/ch*/state.json",
    "+ /work/ch*/scenes.json",
    "+ /work/ch*/prompts.json",
    "+ /work/ch*/summary.json",
    "+ /work/ch*/summary.txt",
    "+ /work/ch*/chapter_summary.json",
    "- **",
)

_HEAVY_EXTENSIONS = (".tmp", ".part", ".uploaded", ".mp4", ".mkv", ".mov", ".avi")
_ROOT_STATE_FILES = frozenset({"series.yaml", "series.json", "overrides.yaml", "voice_map.json"})
_WORK_ROOT_STATE_FILES = frozenset({"episodes.json", "summaries.json", "chapter_summaries.json"})
_CHAPTER_STATE_FILES = frozenset({
    ".done",
    "state.json",
    "scenes.json",
    "prompts.json",
    "summary.json",
    "summary.txt",
    "chapter_summary.json",
})
_HEAVY_TOP_DIRS = frozenset({"output", "logs", "chapters"})
_HEAVY_CHAPTER_SUBDIRS = frozenset({"images", "motion", "audio", "render"})


def state_rclone_filters() -> List[str]:
    """Danh sách quy tắc `--filter` của rclone để đồng bộ trạng thái bền vững lên/từ Drive."""
    return list(STATE_RCLONE_FILTERS)


def is_persistent_state_path(rel_path: str) -> bool:
    """Kiểm tra một đường dẫn tương đối trong thư mục dự án có thuộc trạng thái bền vững không."""
    norm = str(rel_path or "").replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return False
    lower = norm.lower()
    if lower.endswith(_HEAVY_EXTENSIONS):
        return False
    parts = norm.split("/")
    top = parts[0]
    if top in _HEAVY_TOP_DIRS:
        return False
    if len(parts) == 1:
        return top in _ROOT_STATE_FILES
    if top in ("bible", "refs", "voice"):
        return True
    if top == "work":
        if len(parts) == 2:
            return parts[1] in _WORK_ROOT_STATE_FILES
        if len(parts) == 3 and fnmatch.fnmatch(parts[1], "ch*"):
            return parts[2] in _CHAPTER_STATE_FILES
    return False


def list_persistent_state_paths(project_dir: str) -> List[str]:
    """Liệt kê tất cả file trạng thái bền vững hiện có trong `project_dir` (đường dẫn tương đối `/`)."""
    if not project_dir or not os.path.isdir(project_dir):
        return []
    result: List[str] = []
    for root, dirs, files in os.walk(project_dir):
        rel_root = os.path.relpath(root, project_dir).replace("\\", "/")
        if rel_root == ".":
            dirs[:] = sorted(d for d in dirs if d not in _HEAVY_TOP_DIRS)
        elif rel_root == "work":
            dirs[:] = sorted(d for d in dirs if d != "_cache")
        elif rel_root.startswith("work/") and "/" not in rel_root[5:]:
            dirs[:] = sorted(d for d in dirs if d not in _HEAVY_CHAPTER_SUBDIRS)
        else:
            dirs.sort()
        for fname in sorted(files):
            rel = fname if rel_root == "." else f"{rel_root}/{fname}"
            if is_persistent_state_path(rel):
                result.append(rel)
    result.sort()
    return result


class Project:
    def __init__(self, projects_dir: str, name: str):
        self.slug = slugify(name)
        self.root = os.path.join(projects_dir, self.slug)
        self.chapters_dir = os.path.join(self.root, "chapters")
        self.director_dir = os.path.join(self.root, "director")
        self.bible_dir = os.path.join(self.root, "bible")
        self.refs_dir = os.path.join(self.root, "refs")
        self.work_dir = os.path.join(self.root, "work")
        self.output_dir = os.path.join(self.root, "output")
        self.logs_dir = os.path.join(self.root, "logs")
        self.cache_dir = os.path.join(self.work_dir, "_cache")
        self.series_path = os.path.join(self.root, "series.yaml")
        self.overrides_path = os.path.join(self.root, "overrides.yaml")
        self.characters_path = os.path.join(self.bible_dir, "characters.json")
        self.locations_path = os.path.join(self.bible_dir, "locations.json")
        self.props_path = os.path.join(self.bible_dir, "props.json")
        self.glossary_path = os.path.join(self.bible_dir, "glossary.json")
        self.voice_map_path = os.path.join(self.bible_dir, "voice_map.json")
        self.summaries_path = os.path.join(self.bible_dir, "summaries.json")
        self.episodes_state_path = os.path.join(self.work_dir, "episodes.json")

    # ------------------------------------------------------------------ setup
    def exists(self) -> bool:
        return os.path.isdir(self.root)

    def create(
        self,
        title: str,
        import_from: Optional[str] = None,
        default_art_style: Optional[str] = None,
    ) -> List[str]:
        for path in (
            self.chapters_dir,
            self.director_dir,
            self.bible_dir,
            self.refs_dir,
            self.work_dir,
            self.output_dir,
            self.logs_dir,
            self.cache_dir,
        ):
            os.makedirs(path, exist_ok=True)
        if not os.path.exists(self.series_path):
            series = dict(DEFAULT_SERIES)
            series["voice"] = dict(DEFAULT_SERIES["voice"])
            series["title"] = title
            if default_art_style:
                series["art_style"] = default_art_style
            write_yaml(self.series_path, series, SERIES_HEADER)
        if not os.path.exists(self.overrides_path):
            with open(self.overrides_path, "w", encoding="utf-8") as handle:
                handle.write(OVERRIDES_TEMPLATE)
        if not os.path.exists(self.glossary_path):
            write_json(
                self.glossary_path,
                {
                    "_huong_dan": "Cách đọc riêng cho TTS. Ví dụ: \"Lv\": \"cấp\", \"VIP\": \"vi ai pi\"",
                },
            )
        imported: List[str] = []
        if import_from and os.path.isdir(import_from):
            for name in sorted(os.listdir(import_from)):
                src = os.path.join(import_from, name)
                if os.path.isfile(src) and name.lower().endswith(".txt"):
                    dst = os.path.join(self.chapters_dir, name)
                    if not os.path.exists(dst):
                        # copyfile: volume Global của RunPod không cho chmod (copy2 sẽ lỗi)
                        shutil.copyfile(src, dst)
                        imported.append(name)
        return imported

    def ensure_dirs(self) -> None:
        for path in (self.director_dir, self.bible_dir, self.refs_dir, self.work_dir, self.output_dir, self.logs_dir, self.cache_dir):
            os.makedirs(path, exist_ok=True)

    # ---------------------------------------------------------------- series
    def load_series(self) -> Dict[str, Any]:
        data = read_yaml(self.series_path, {}) or {}
        merged = dict(DEFAULT_SERIES)
        merged.update(data)
        voice = dict(DEFAULT_SERIES["voice"])
        voice.update(data.get("voice") or {})
        merged["voice"] = voice
        return merged

    def save_series(self, series: Dict[str, Any]) -> None:
        write_yaml(self.series_path, series, SERIES_HEADER)

    def load_overrides(self) -> Dict[str, Any]:
        return read_yaml(self.overrides_path, {}) or {}

    def scene_override(self, chapter: int, scene_index: int) -> Dict[str, Any]:
        chapters = (self.load_overrides().get("chapters") or {})
        chapter_data = chapters.get(chapter) or chapters.get(str(chapter)) or {}
        scenes = chapter_data.get("scenes") or {}
        return scenes.get(scene_index) or scenes.get(str(scene_index)) or {}

    def shot_override(self, chapter: int, shot_index: int) -> Dict[str, Any]:
        chapters = (self.load_overrides().get("chapters") or {})
        chapter_data = chapters.get(chapter) or chapters.get(str(chapter)) or {}
        shots = chapter_data.get("shots") or {}
        return shots.get(shot_index) or shots.get(str(shot_index)) or {}

    def load_glossary(self) -> Dict[str, str]:
        data = read_json(self.glossary_path, {}) or {}
        return {k: str(v) for k, v in data.items() if not k.startswith("_")}

    # -------------------------------------------------------------- chapters
    def chapter_files(self) -> List[Tuple[int, str]]:
        if not os.path.isdir(self.chapters_dir):
            return []
        files = [
            os.path.join(self.chapters_dir, f)
            for f in os.listdir(self.chapters_dir)
            if f.lower().endswith(".txt")
        ]
        numbered = [(chapter_number(p, i + 1), p) for i, p in enumerate(sorted(files))]
        numbered.sort(key=lambda item: (item[0], item[1]))
        return numbered

    def chapter_file(self, chapter: int) -> Optional[str]:
        for number, path in self.chapter_files():
            if number == int(chapter):
                return path
        return None

    def director_script_path(self, chapter: int) -> str:
        return os.path.join(self.director_dir, f"Chuong_{int(chapter):04d}.director.json")

    def director_state_path(self, chapter: int) -> str:
        return os.path.join(self.director_dir, f"Chuong_{int(chapter):04d}.state.json")

    def director_pack_path(self, chapter: int) -> str:
        return os.path.join(self.director_dir, f"Chuong_{int(chapter):04d}.prompt.md")

    def director_batch_log_path(self) -> str:
        return os.path.join(self.director_dir, "batch_log.csv")

    def find_director_script(self, chapter: int, chapter_path: Optional[str] = None) -> Optional[str]:
        """Tìm kịch bản đạo diễn ngoài theo thứ tự:
        1) projects/<slug>/director/Chuong_XXXX.director.json
        2) thư mục đầu vào chứa chương (cùng tên file hoặc Chuong_XXXX.director.json)
        """
        fname = f"Chuong_{int(chapter):04d}.director.json"
        candidates: List[str] = [self.director_script_path(chapter)]
        search_dirs: List[str] = []
        if chapter_path:
            stem_candidate = os.path.splitext(chapter_path)[0] + ".director.json"
            candidates.append(stem_candidate)
            ch_parent = os.path.dirname(os.path.abspath(chapter_path))
            candidates.append(os.path.join(ch_parent, fname))
            search_dirs.append(ch_parent)
        chapters_abs = os.path.abspath(self.chapters_dir)
        candidates.append(os.path.join(chapters_abs, fname))
        if chapters_abs not in search_dirs:
            search_dirs.append(chapters_abs)

        seen = set()
        for cand in candidates:
            norm = os.path.normcase(os.path.abspath(cand))
            if norm in seen:
                continue
            seen.add(norm)
            if os.path.isfile(cand):
                return cand

        # Dự phòng: tìm file *.director.json có cùng số chương trong thư mục đầu vào
        for folder in search_dirs:
            if not os.path.isdir(folder):
                continue
            for entry in sorted(os.listdir(folder)):
                if not entry.lower().endswith(".director.json"):
                    continue
                full = os.path.join(folder, entry)
                if os.path.isfile(full) and chapter_number(full, -1) == int(chapter):
                    return full
        return None

    def chapter_dir(self, chapter: int) -> str:
        path = os.path.join(self.work_dir, f"ch{chapter:04d}")
        for sub in ("images", "motion", "audio", "render"):
            os.makedirs(os.path.join(path, sub), exist_ok=True)
        return path

    def chapter_state_path(self, chapter: int) -> str:
        return os.path.join(self.chapter_dir(chapter), "state.json")

    def load_chapter_state(self, chapter: int) -> Dict[str, Any]:
        return read_json(self.chapter_state_path(chapter), {}) or {}

    def save_chapter_state(self, chapter: int, state: Dict[str, Any]) -> None:
        write_json(self.chapter_state_path(chapter), state)

    def chapter_video_path(self, chapter: int) -> str:
        return os.path.join(self.output_dir, "chapters", f"Chuong_{chapter:04d}.mp4")

    def chapter_pilot_video_path(self, chapter: int) -> str:
        return os.path.join(self.output_dir, "chapters", f"Chuong_{chapter:04d}_pilot.mp4")

    # ------------------------------------------------------------ .done
    def done_marker(self, chapter: int) -> str:
        return os.path.join(self.work_dir, f"ch{chapter:04d}", ".done")

    def is_done(self, chapter: int) -> bool:
        return os.path.exists(self.done_marker(chapter))

    def mark_done(self, chapter: int, info: Dict[str, Any]) -> int:
        """Chương đã lên Drive: ghi .done rồi xóa file nặng (ảnh, clip, audio, video chương).

        Giữ lại scenes.json/state.json/prompts.json (vài KB) để tra cứu. Trả về số byte đã giải phóng.
        """
        import shutil
        import time

        folder = os.path.join(self.work_dir, f"ch{chapter:04d}")
        freed = 0
        targets = [os.path.join(folder, sub) for sub in ("images", "motion", "audio", "render")]
        targets.append(self.chapter_video_path(chapter))
        for target in targets:
            if os.path.isdir(target):
                for root, _, files in os.walk(target):
                    freed += sum(os.path.getsize(os.path.join(root, f)) for f in files if os.path.exists(os.path.join(root, f)))
                shutil.rmtree(target, ignore_errors=True)
            elif os.path.isfile(target):
                freed += os.path.getsize(target)
                os.remove(target)
        os.makedirs(folder, exist_ok=True)
        write_json(self.done_marker(chapter), {**info, "done_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        return freed

    # ------------------------------------------------------ persistent state
    def state_rclone_filters(self) -> List[str]:
        """Quy tắc lọc rclone cho trạng thái bền vững của dự án."""
        return state_rclone_filters()

    def persistent_state_paths(self) -> List[str]:
        """Đường dẫn tương đối (`/`) các file trạng thái bền vững hiện có trong dự án."""
        return list_persistent_state_paths(self.root)

    def persistent_state_files(self) -> List[str]:
        """Đường dẫn tuyệt đối các file trạng thái bền vững hiện có trong dự án."""
        return [os.path.join(self.root, rel) for rel in self.persistent_state_paths()]

    def persistent_state_size_bytes(self) -> int:
        """Tổng dung lượng (byte) của các file trạng thái bền vững."""
        total = 0
        for path in self.persistent_state_files():
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
        return total
