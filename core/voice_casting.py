"""Phân giọng VieNeu-TTS cho narrator và nhân vật theo Story Bible.

Quy tắc:
  - Narrator luôn là preset "Ngọc Huyền".
  - Chế độ "single": toàn bộ chương (dẫn truyện + thoại) do narrator đọc.
  - Chế độ "per_character": khóa một preset từ danh sách giọng THẬT cho mỗi nhân vật
    quan trọng (role "main" / "support") theo (gender, age_group, role), lưu qua
    registry.set_voice(char_id, voice_id). Không bao giờ bịa tên giọng.
  - Nhân vật phụ (role "minor") hoặc không rõ danh tính dùng giọng narrator.
  - "Ngọc Huyền" KHÔNG BAO GIỜ được cấp cho nhân vật.
"""
import hashlib
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from core.utils import log

NARRATOR_VOICE = "Ngọc Huyền"
VALID_MODES = ("single", "per_character")
IMPORTANT_ROLES = ("main", "support")

# Siêu dữ liệu tham khảo cho các preset có sẵn của VieNeu-TTS v3 Turbo.
# CHỈ dùng để chấm điểm ưu tiên cho những giọng ĐÃ CÓ THẬT trong danh sách preset mà worker trả về;
# tuyệt đối KHÔNG dùng để thêm hoặc bịa tên giọng ngoài danh sách thật.
_KNOWN_PRESET_HINTS: Dict[str, Dict[str, str]] = {
    # Female - North
    "ngọc huyền": {"gender": "female", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "trúc ly": {"gender": "female", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "ngọc linh": {"gender": "female", "region": "north", "age": "young", "style": "storytelling", "tier": "1"},
    "đoan trang": {"gender": "female", "region": "north", "age": "adult", "style": "natural", "tier": "1"},
    "quỳnh anh": {"gender": "female", "region": "north", "age": "elder", "style": "audiobook", "tier": "1"},
    "mai anh": {"gender": "female", "region": "north", "age": "adult", "style": "news", "tier": "1"},
    # Female - Central / South
    "ngọc trân": {"gender": "female", "region": "central", "age": "young", "style": "natural", "tier": "2"},
    "thùy dung": {"gender": "female", "region": "south", "age": "adult", "style": "news", "tier": "2"},
    "kim thanh": {"gender": "female", "region": "south", "age": "adult", "style": "storytelling", "tier": "2"},
    "mỹ duyên": {"gender": "female", "region": "south", "age": "young", "style": "storytelling", "tier": "2"},
    "thục đoan": {"gender": "female", "region": "south", "age": "elder", "style": "natural", "tier": "2"},
    # Male - North
    "anh khôi": {"gender": "male", "region": "north", "age": "young", "style": "storytelling", "tier": "1"},
    "hải đăng": {"gender": "male", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "minh quân": {"gender": "male", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "minh quân pro": {"gender": "male", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "phạm tuyên": {"gender": "male", "region": "north", "age": "adult", "style": "natural", "tier": "1"},
    "mạnh dũng": {"gender": "male", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "xuân vĩnh": {"gender": "male", "region": "north", "age": "young", "style": "natural", "tier": "1"},
    "quốc tuấn": {"gender": "male", "region": "north", "age": "adult", "style": "natural", "tier": "1"},
    "thanh bình": {"gender": "male", "region": "north", "age": "adult", "style": "storytelling", "tier": "1"},
    "minh đức": {"gender": "male", "region": "north", "age": "adult", "style": "news", "tier": "1"},
    "thiện minh": {"gender": "male", "region": "north", "age": "elder", "style": "curated", "tier": "1"},
    "thiền tâm đức": {"gender": "male", "region": "north", "age": "elder", "style": "curated", "tier": "1"},
    # Male - Central / South
    "quang sơn": {"gender": "male", "region": "central", "age": "adult", "style": "natural", "tier": "2"},
    "thái sơn": {"gender": "male", "region": "south", "age": "adult", "style": "storytelling", "tier": "2"},
    "đức trí": {"gender": "male", "region": "south", "age": "elder", "style": "audiobook", "tier": "2"},
    "minh triết": {"gender": "male", "region": "south", "age": "adult", "style": "news", "tier": "2"},
    "adam": {"gender": "male", "region": "south", "age": "young", "style": "natural", "tier": "3"},
    "adam bựa": {"gender": "male", "region": "south", "age": "young", "style": "natural", "tier": "3"},
}

# Thứ tự ưu tiên theo (gender, age_bucket) dùng để chọn giọng khớp độ tuổi và sắc thái tiên hiệp.
_PREFERRED_ORDER: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("male", "child"): ("anh khôi", "hải đăng", "minh quân", "minh quân pro", "xuân vĩnh", "phạm tuyên"),
    ("male", "teen"): ("anh khôi", "hải đăng", "minh quân", "minh quân pro", "mạnh dũng", "xuân vĩnh", "phạm tuyên"),
    ("male", "young"): ("anh khôi", "hải đăng", "minh quân", "minh quân pro", "phạm tuyên", "mạnh dũng", "xuân vĩnh", "quốc tuấn"),
    ("male", "adult"): ("hải đăng", "phạm tuyên", "thanh bình", "minh đức", "mạnh dũng", "quốc tuấn", "quang sơn", "thái sơn", "minh triết"),
    ("male", "elder"): ("thiền tâm đức", "thiện minh", "thanh bình", "đức trí", "minh đức", "quang sơn", "thái sơn", "minh triết"),
    ("male", "unknown"): ("anh khôi", "hải đăng", "phạm tuyên", "thanh bình", "minh đức", "mạnh dũng", "quốc tuấn"),
    ("female", "child"): ("mỹ duyên", "trúc ly", "ngọc linh", "ngọc trân", "đoan trang"),
    ("female", "teen"): ("trúc ly", "mỹ duyên", "ngọc linh", "ngọc trân", "đoan trang"),
    ("female", "young"): ("trúc ly", "ngọc linh", "đoan trang", "ngọc trân", "mỹ duyên", "mai anh"),
    ("female", "adult"): ("đoan trang", "quỳnh anh", "mai anh", "ngọc linh", "thùy dung", "kim thanh", "thục đoan"),
    ("female", "elder"): ("quỳnh anh", "thục đoan", "đoan trang", "thùy dung", "kim thanh", "mai anh"),
    ("female", "unknown"): ("trúc ly", "ngọc linh", "đoan trang", "quỳnh anh", "mai anh", "ngọc trân"),
}


def _norm(value: str) -> str:
    return unicodedata.normalize("NFC", str(value or "")).strip().casefold()


def is_narrator_voice(voice_id: Optional[str]) -> bool:
    return _norm(voice_id or "") == _norm(NARRATOR_VOICE)


@dataclass(frozen=True)
class VoicePreset:
    id: str
    label: str
    gender: str = "unknown"   # "male" | "female" | "unknown"
    region: str = "unknown"   # "north" | "central" | "south" | "unknown"
    age: str = "unknown"      # "young" | "adult" | "elder" | "unknown"
    style: str = ""
    index: int = 0


def _infer_gender_from_text(text: str) -> str:
    low = _norm(text)
    if any(tok in low for tok in ("female", "nữ", "woman", "girl")):
        return "female"
    if any(tok in low for tok in ("male", "nam ", "(nam", "nam,", "man", "boy")):
        # Tránh nhầm "miền Nam" / "Việt Nam" thành giới tính nam
        cleaned = low.replace("miền nam", "").replace("việt nam", "").replace("nam bộ", "")
        if any(tok in cleaned for tok in ("male", "nam", "man", "boy")):
            return "male"
    return "unknown"


def _infer_region_from_text(text: str) -> str:
    low = _norm(text)
    if any(tok in low for tok in ("north", "miền bắc", "bắc")):
        return "north"
    if any(tok in low for tok in ("central", "miền trung", "trung")):
        return "central"
    if any(tok in low for tok in ("south", "miền nam", "nam bộ")):
        return "south"
    return "unknown"


def parse_voice_presets(raw_voices: Sequence[Any]) -> List[VoicePreset]:
    """Chuẩn hóa danh sách preset thật từ TTSEngine.list_voices() (dict, tuple hoặc str)."""
    presets: List[VoicePreset] = []
    seen = set()
    for idx, item in enumerate(raw_voices or []):
        if isinstance(item, VoicePreset):
            vid, label = item.id, item.label
            gender, region, age, style = item.gender, item.region, item.age, item.style
        elif isinstance(item, dict):
            vid = str(item.get("id") or item.get("name") or "").strip()
            label = str(item.get("label") or item.get("description") or vid).strip()
            gender = str(item.get("gender") or "").strip().lower()
            region = str(item.get("region") or item.get("accent") or "").strip().lower()
            age = str(item.get("age") or item.get("age_group") or "").strip().lower()
            style = str(item.get("style") or "").strip().lower()
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            label, vid = str(item[0]).strip(), str(item[1]).strip()
            gender = region = age = style = ""
        else:
            vid = label = str(item or "").strip()
            gender = region = age = style = ""

        key = _norm(vid)
        if not key or key in seen:
            continue
        seen.add(key)

        hint = _KNOWN_PRESET_HINTS.get(key, {})
        if gender not in ("male", "female"):
            gender = hint.get("gender") or _infer_gender_from_text(label)
        if region not in ("north", "central", "south"):
            region = hint.get("region") or _infer_region_from_text(label)
        if age not in ("child", "teen", "young", "adult", "elder"):
            age = hint.get("age") or "unknown"
        if not style:
            style = hint.get("style") or ""

        presets.append(VoicePreset(id=vid, label=label, gender=gender, region=region, age=age, style=style, index=idx))
    return presets


# ------------------------------------------------------------ tương thích ngược CharacterRegistry
def _registry_get_voice(registry: Any, char_id: str) -> Optional[str]:
    if hasattr(registry, "get_voice"):
        val = registry.get_voice(char_id)
        if isinstance(val, dict):
            val = val.get("preset") or val.get("voice")
        return str(val).strip() if val else None
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict) and char_id in chars:
        val = chars[char_id].get("voice")
        if isinstance(val, dict):
            val = val.get("preset") or val.get("voice")
        return str(val).strip() if val else None
    return None


def _registry_set_voice(registry: Any, char_id: str, voice_id: str) -> None:
    if hasattr(registry, "set_voice"):
        registry.set_voice(char_id, voice_id)
        return
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict) and char_id in chars:
        chars[char_id]["voice"] = voice_id


def _registry_get_gender(registry: Any, char_id: str) -> str:
    if hasattr(registry, "get_gender"):
        g = str(registry.get_gender(char_id) or "unknown").strip().lower()
        if g in ("male", "female"):
            return g
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict) and char_id in chars:
        g = str(chars[char_id].get("gioi_tinh") or "unknown").strip().lower()
        if g in ("male", "female"):
            return g
    return "unknown"


def _registry_get_age_group(registry: Any, char_id: str) -> str:
    valid = ("child", "teen", "young", "adult", "elder", "unknown")
    if hasattr(registry, "get_age_group"):
        age = str(registry.get_age_group(char_id) or "unknown").strip().lower()
        if age in valid:
            return age
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict) and char_id in chars:
        data = chars[char_id]
        raw = f"{data.get('tuoi_en', '')} {data.get('ngoai_hinh_en', '')} {data.get('ten_chuan', '')}".lower()
        if any(k in raw for k in ("elder", "old ", "ancient", "70s", "60s", "lão", "ông lão", "bà lão", "sư tổ", "trưởng lão")):
            return "elder"
        if any(k in raw for k in ("child", "kid", "little boy", "little girl", "nhỏ tuổi", "thiếu nhi")):
            return "child"
        if any(k in raw for k in ("teen", "14", "15", "16", "17", "thiếu niên", "thiếu nữ")):
            return "teen"
        if any(k in raw for k in ("young", "20s", "youth", "thanh niên", "công tử", "tiên tử")):
            return "young"
        if any(k in raw for k in ("middle", "30s", "40s", "50s", "mature", "adult", "trung niên")):
            return "adult"
    return "unknown"


def _registry_get_role(registry: Any, char_id: str) -> str:
    if hasattr(registry, "get_role"):
        role = str(registry.get_role(char_id) or "minor").strip().lower()
        if role in ("main", "support", "minor"):
            return role
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict) and char_id in chars:
        raw = str(chars[char_id].get("vai_tro") or "").strip().casefold()
        if any(k in raw for k in ("main", "chính", "protagonist", "lead")):
            return "main"
        if any(k in raw for k in ("support", "supporting", "phụ quan trọng", "quan trọng")):
            return "support"
    return "minor"


def _registry_has_character(registry: Any, char_id: str) -> bool:
    chars = getattr(registry, "characters", None)
    if isinstance(chars, dict):
        return char_id in chars
    if hasattr(registry, "resolve_character"):
        return registry.resolve_character(char_id) is not None
    # Mock tối giản chỉ cài các hàm Contract: coi là tồn tại nếu get_role không báo minor hoặc get_voice có giá trị
    return True


class VoiceCaster:
    """Bộ phân giọng cố định qua nhiều chương dựa trên danh sách preset thật của VieNeu."""

    def __init__(
        self,
        available_voices: Sequence[Any],
        mode: str = "single",
        overrides: Optional[Dict[str, str]] = None,
        accent_pool: str = "north_first",
        narrator_voice: Optional[str] = None,
        existing_only: bool = False,
    ):
        norm_mode = str(mode or "single").strip().lower()
        if norm_mode not in VALID_MODES:
            raise ValueError(f"voice mode không hợp lệ: {mode!r} (chỉ hỗ trợ {VALID_MODES}).")
        self.mode = norm_mode
        self.existing_only = existing_only
        self.accent_pool = str(accent_pool or "north_first").strip().lower()
        self.overrides: Dict[str, str] = {} if norm_mode == "single" else {str(k): str(v) for k, v in (overrides or {}).items() if v}

        self.all_presets: List[VoicePreset] = parse_voice_presets(available_voices)
        self._by_norm_id: Dict[str, VoicePreset] = {_norm(p.id): p for p in self.all_presets}

        # Narrator luôn là Ngọc Huyền (khớp đúng chuỗi id từ danh sách preset nếu có).
        target_narrator = str(narrator_voice or NARRATOR_VOICE).strip() or NARRATOR_VOICE
        narrator_match = self._by_norm_id.get(_norm(target_narrator))
        self.narrator_voice: str = narrator_match.id if narrator_match is not None else target_narrator

        # Pool dành riêng cho nhân vật: TUYỆT ĐỐI loại trừ Ngọc Huyền.
        self.character_presets: List[VoicePreset] = [
            p for p in self.all_presets if not is_narrator_voice(p.id)
        ]
        self._assigned: Dict[str, str] = {}

    def _valid_character_voice(self, voice_id: Optional[str]) -> Optional[str]:
        """Kiểm tra voice_id có nằm trong danh sách preset thật và KHÔNG phải Ngọc Huyền."""
        if not voice_id or is_narrator_voice(voice_id):
            return None
        preset = self._by_norm_id.get(_norm(voice_id))
        return preset.id if preset is not None else None

    def _used_voice_counts(self, registry: Any, exclude_char: Optional[str] = None) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        seen_chars = set()
        chars = getattr(registry, "characters", None)
        if isinstance(chars, dict):
            for cid in chars:
                if cid == exclude_char:
                    continue
                seen_chars.add(cid)
                v = self._valid_character_voice(_registry_get_voice(registry, cid))
                if v:
                    counts[v] = counts.get(v, 0) + 1
        for cid, v in self._assigned.items():
            if cid == exclude_char or cid in seen_chars:
                continue
            valid_v = self._valid_character_voice(v)
            if valid_v:
                counts[valid_v] = counts.get(valid_v, 0) + 1
        return counts

    def _pick_preset(
        self,
        char_id: str,
        gender: str,
        age_group: str,
        role: str,
        used_counts: Dict[str, int],
    ) -> Optional[str]:
        if not self.character_presets:
            return None

        pref_list = _PREFERRED_ORDER.get((gender, age_group)) or _PREFERRED_ORDER.get((gender, "unknown")) or ()
        pref_rank = {name: idx for idx, name in enumerate(pref_list)}
        age_compat = {
            "child": {"child", "teen", "young"},
            "teen": {"teen", "young", "child"},
            "young": {"young", "teen", "adult"},
            "adult": {"adult", "young", "elder"},
            "elder": {"elder", "adult"},
            "unknown": {"young", "adult", "elder", "unknown"},
        }.get(age_group, {"unknown"})

        tie_salt = int(hashlib.sha256(char_id.encode("utf-8")).hexdigest()[:8], 16)

        def score(preset: VoicePreset) -> Tuple[int, int, int, int, int, int, int]:
            key = _norm(preset.id)
            # 1. Khớp giới tính là quan trọng nhất
            if gender in ("male", "female"):
                if preset.gender == gender:
                    gender_pen = 0
                elif preset.gender == "unknown":
                    gender_pen = 1
                else:
                    gender_pen = 2
            else:
                gender_pen = 0

            # 2. Ưu tiên giọng chưa có nhân vật nào dùng (hoặc dùng ít nhất)
            usage = used_counts.get(preset.id, 0)

            # 3. Ưu tiên danh sách chuẩn theo (gender, age_group)
            in_pref = 0 if key in pref_rank else 1
            pref_pos = pref_rank.get(key, 999)

            # 4. Khớp nhóm tuổi
            if preset.age == age_group:
                age_pen = 0
            elif preset.age in age_compat:
                age_pen = 1
            else:
                age_pen = 2

            # 5. Vùng miền: north_first ưu tiên miền Bắc (nhất là vai chính)
            if self.accent_pool == "north_first":
                region_pen = 0 if preset.region == "north" else (1 if preset.region == "unknown" else 2)
                if role == "main" and preset.region == "north":
                    region_pen = -1
            else:
                region_pen = 0

            # 6. Tie-breaker xác định
            tie = preset.index if usage == 0 else (preset.index + tie_salt) % max(1, len(self.character_presets))
            return (gender_pen, usage, in_pref, age_pen, region_pen, pref_pos, tie)

        chosen = min(self.character_presets, key=score)
        return chosen.id

    def cast_character(self, char_id: str, registry: Any) -> str:
        """Trả về giọng cho char_id và khóa trong registry nếu mode='per_character' + nhân vật quan trọng."""
        if self.mode == "single" or not char_id or char_id in ("narrator", "__narrator__"):
            return self.narrator_voice
        if not _registry_has_character(registry, char_id):
            return self.narrator_voice
        if self.existing_only:
            return (
                self._valid_character_voice(self.overrides.get(char_id))
                or self._valid_character_voice(_registry_get_voice(registry, char_id))
                or self.narrator_voice
            )

        role = _registry_get_role(registry, char_id)
        if role not in IMPORTANT_ROLES:
            return self.narrator_voice

        # 1. Ưu tiên override thủ công (nếu hợp lệ và không phải Ngọc Huyền)
        if char_id in self.overrides:
            override_raw = self.overrides[char_id]
            override_valid = self._valid_character_voice(override_raw)
            if override_valid:
                _registry_set_voice(registry, char_id, override_valid)
                self._assigned[char_id] = override_valid
                return override_valid
            log(
                f"Bỏ qua override giọng '{override_raw}' cho '{char_id}' "
                "(không có trong danh sách preset thật hoặc trùng giọng narrator Ngọc Huyền).",
                "Cảnh báo",
            )

        # 2. Giữ nguyên giọng đã khóa trước đó nếu vẫn hợp lệ và không phải Ngọc Huyền
        existing = self._valid_character_voice(_registry_get_voice(registry, char_id))
        if existing:
            self._assigned[char_id] = existing
            return existing

        # 3. Chọn preset từ danh sách thật theo gender / age_group / role
        gender = _registry_get_gender(registry, char_id)
        age_group = _registry_get_age_group(registry, char_id)
        used_counts = self._used_voice_counts(registry, exclude_char=char_id)
        chosen = self._pick_preset(char_id, gender, age_group, role, used_counts)
        if not chosen:
            log(
                f"Không còn preset nhân vật nào ngoài '{self.narrator_voice}'; "
                f"'{char_id}' tạm dùng narrator.",
                "Cảnh báo",
            )
            return self.narrator_voice

        _registry_set_voice(registry, char_id, chosen)
        self._assigned[char_id] = chosen
        log(f"Khóa giọng '{chosen}' cho '{char_id}' (role={role}, gender={gender}, age={age_group}).", "Giọng")
        return chosen

    def cast_characters(
        self,
        char_ids: Iterable[str],
        registry: Any,
    ) -> Dict[str, str]:
        """Phân giọng hàng loạt, ưu tiên vai 'main' trước 'support' để nhân vật chính nhận giọng tốt nhất."""
        unique_ids: List[str] = []
        seen = set()
        for cid in char_ids:
            if cid and cid not in seen:
                seen.add(cid)
                unique_ids.append(cid)

        if self.mode == "single":
            return {cid: self.narrator_voice for cid in unique_ids}

        chars_dict = getattr(registry, "characters", None)

        def priority(cid: str) -> Tuple[int, int, int, str]:
            role = _registry_get_role(registry, cid)
            role_rank = 0 if role == "main" else (1 if role == "support" else 2)
            first_seen = 999_999
            mentions = 0
            if isinstance(chars_dict, dict) and cid in chars_dict:
                fs = chars_dict[cid].get("first_seen_chapter")
                first_seen = int(fs) if fs is not None else 999_999
                mentions = int(chars_dict[cid].get("mentions") or 0)
            return (role_rank, first_seen, -mentions, cid)

        result: Dict[str, str] = {}
        for cid in sorted(unique_ids, key=priority):
            result[cid] = self.cast_character(cid, registry)
        return result

    def cast_for_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        registry: Any,
    ) -> Dict[str, str]:
        """Thu thập mọi speaker_id xuất hiện trong danh sách chunk và phân giọng cố định."""
        speaker_ids = [
            str(c["speaker_id"])
            for c in chunks
            if c.get("speaker_id") and c.get("kind") != "narration"
        ]
        return self.cast_characters(speaker_ids, registry)

    def voice_for_chunk(self, chunk: Dict[str, Any], registry: Optional[Any] = None) -> str:
        """Quyết định tên preset giọng đọc cho một chunk."""
        if self.mode == "single":
            return self.narrator_voice
        kind = str(chunk.get("kind") or "").strip().lower()
        speaker_id = chunk.get("speaker_id")
        if kind == "narration" or not speaker_id or speaker_id in ("narrator", "__narrator__"):
            return self.narrator_voice
        if registry is not None:
            return self.cast_character(str(speaker_id), registry)
        assigned = self._valid_character_voice(self._assigned.get(str(speaker_id)))
        return assigned or self.narrator_voice
