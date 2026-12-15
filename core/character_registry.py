import hashlib
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

from core.utils import log


class CharacterRegistry:
    """Persistent character bible populated from the story, not from Python rules."""

    def __init__(self, filepath: str = "data/characters.json"):
        self.filepath = filepath
        self.characters: Dict[str, Dict[str, Any]] = {}
        self.alias_map: Dict[str, str] = {}
        self.load()

    @staticmethod
    def _normalise(value: str) -> str:
        value = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
        return re.sub(r"\s+", " ", value)

    @classmethod
    def make_character_id(cls, name: str) -> str:
        ascii_name = unicodedata.normalize("NFKD", str(name or ""))
        ascii_name = "".join(c for c in ascii_name if not unicodedata.combining(c))
        slug = re.sub(r"[^a-z0-9]+", "", ascii_name.casefold())
        if not slug:
            slug = "character"
        return slug[:48]

    MALE_POSITIVE_CUES = (
        "masculine handsome young man, strong defined jawline, thicker straight eyebrows, "
        "broader shoulders, flat chest, Adam's apple, no makeup, no lipstick, "
        "male hairstyle with topknot/guan"
    )
    MALE_NEGATIVE_CUES = (
        "feminine face, woman, girl, makeup, lipstick, earrings dangling, breasts"
    )
    MIXED_MALE_NEGATIVE_CUES = (
        "feminine man, androgynous man, male makeup, male lipstick, male wearing dangling earrings"
    )

    POPULATION_TOKENS = {
        "solo", "1man", "1woman", "1girl", "1boy", "2men", "2women",
        "single male focus", "single female focus", "single person",
    }
    GENERIC_ALIASES = {
        "trưởng lão", "đệ tử", "lão giả", "hộ vệ", "nam tử", "nữ tử", "cô gái",
        "thanh niên", "người đàn ông", "người phụ nữ", "sư tôn", "sư phụ", "đồ nhi",
        "thiếu chủ", "chưởng môn", "tông chủ", "ký chủ",
    }

    @classmethod
    def clean_visual(cls, text: str) -> str:
        """Bỏ tag số người (solo, 1man...) khỏi mô tả để prompt ghép không mâu thuẫn."""
        parts = [p.strip() for p in str(text or "").split(",")]
        return ", ".join(p for p in parts if p and p.casefold() not in cls.POPULATION_TOKENS)

    @staticmethod
    def _stable_seed(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return int(digest[:12], 16) % 999_999_937 + 1

    def load(self) -> None:
        if not os.path.exists(self.filepath):
            self.characters = {}
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.characters = loaded if isinstance(loaded, dict) else {}
            self._migrate_records()
            self._rebuild_alias_map()
        except Exception as exc:
            print(f"[Cảnh báo] Không thể tải {self.filepath}: {exc}")
            self.characters = {}

    def _migrate_records(self) -> None:
        for char_id, data in self.characters.items():
            if not isinstance(data, dict):
                self.characters[char_id] = data = {}
            data.setdefault("ten_chuan", char_id)
            data.setdefault("vai_tro", "phụ")
            data.setdefault("gioi_tinh", "unknown")
            data.setdefault("age_group", self._normalise_age(data.get("age_group") or data.get("tuoi_en")))
            data.setdefault("role", self._normalise_role(data.get("role") or data.get("vai_tro")))
            data.setdefault("voice_id", data.get("voice"))
            data.setdefault("ten_goi_khac", [])
            data.setdefault("ngoai_hinh_en", "")
            data.setdefault("trang_phuc_theo_giai_doan", {})
            data.setdefault("outfit_states", [])
            data.setdefault("anh_tham_chieu", "")
            data.setdefault("seed", self._stable_seed(char_id))
            data.setdefault("first_seen_chapter", None)
            data.setdefault("last_seen_chapter", None)
            data.setdefault("mentions", 0)
            data["ngoai_hinh_en"] = self.clean_visual(data.get("ngoai_hinh_en", ""))
            data["trang_phuc_theo_giai_doan"] = {
                k: self.clean_visual(v) for k, v in (data.get("trang_phuc_theo_giai_doan") or {}).items()
            }
            if not data["outfit_states"]:
                for key, value in data["trang_phuc_theo_giai_doan"].items():
                    match = re.search(r"(\d+)\s*-\s*(\d+)", key)
                    if match:
                        data["outfit_states"].append({"description_en": value, "valid_from_ch": int(match.group(1)),
                            "valid_to_ch": int(match.group(2)), "ref_image_path": ""})
            data["outfit_states"] = [s for s in data.get("outfit_states", []) if isinstance(s, dict)]

    @staticmethod
    def _normalise_age(value: Any) -> str:
        text = str(value or "").casefold()
        if any(x in text for x in ("child", "trẻ", "nhi đồng")): return "child"
        if any(x in text for x in ("teen", "thiếu niên")): return "teen"
        if any(x in text for x in ("young", "thanh niên", "early 20")): return "young"
        if any(x in text for x in ("elder", "old", "già", "lão")): return "elder"
        if any(x in text for x in ("adult", "middle-aged", "trung niên")): return "adult"
        return "unknown"

    @staticmethod
    def _normalise_role(value: Any) -> str:
        text = str(value or "").casefold()
        if text in {"main", "chính", "chủ", "protagonist"} or "main" in text: return "main"
        if text in {"support", "supporting", "phụ", "hỗ trợ"} or "support" in text: return "support"
        return "minor"

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.filepath) or ".", exist_ok=True)
        tmp_path = f"{self.filepath}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.characters, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.filepath)

    def _rebuild_alias_map(self) -> None:
        self.alias_map = {}
        # Canonical names win over aliases when bad source data contains collisions.
        for char_id, data in self.characters.items():
            name = self._normalise(data.get("ten_chuan", ""))
            if name:
                self.alias_map[name] = char_id
        for char_id, data in self.characters.items():
            for alias in data.get("ten_goi_khac", []):
                normalised = self._normalise(alias)
                # Lower-case descriptive phrases (for example a generic old man,
                # disciple or guard) are context labels, not globally unique names.
                # Keeping them in the bible helps the LLM, but deterministic fallback
                # must not bind every future person with that description to one ID.
                looks_unique = any(c.isupper() or c.isdigit() for c in str(alias))
                generic = normalised in self.GENERIC_ALIASES
                if normalised and looks_unique and not generic and normalised not in self.alias_map:
                    self.alias_map[normalised] = char_id

    def resolve_character(self, value: Any) -> Optional[str]:
        if not value:
            return None
        raw = str(value).strip()
        if raw in self.characters:
            return raw
        return self.alias_map.get(self._normalise(raw))

    def upsert_from_analysis(
        self, profile: Dict[str, Any], chapter_num: int
    ) -> Optional[str]:
        """Merge an AI-discovered identity while preserving established visual traits."""
        name = str(
            profile.get("canonical_name")
            or profile.get("ten_chuan")
            or profile.get("name")
            or ""
        ).strip()
        if not name:
            return None

        aliases = [
            str(a).strip()
            for a in profile.get("aliases", profile.get("ten_goi_khac", []))
            if str(a).strip()
        ]
        char_id = self.resolve_character(profile.get("id")) or self.resolve_character(name)
        if not char_id:
            for alias in aliases:
                char_id = self.resolve_character(alias)
                if char_id:
                    break

        if not char_id:
            base_id = self.make_character_id(name)
            char_id = base_id
            suffix = 2
            while char_id in self.characters:
                char_id = f"{base_id}{suffix}"
                suffix += 1
            self.characters[char_id] = {
                "ten_chuan": name,
                "vai_tro": str(profile.get("role") or "phụ"),
                "role": self._normalise_role(profile.get("role")),
                "gioi_tinh": str(profile.get("gender") or "unknown").lower(),
                "age_group": self._normalise_age(profile.get("age_group") or profile.get("age_en")),
                "voice_id": profile.get("voice_id") or profile.get("voice"),
                "ten_goi_khac": [],
                "ngoai_hinh_en": "",
                "trang_phuc_theo_giai_doan": {},
                "outfit_states": [],
                "anh_tham_chieu": "",
                "seed": self._stable_seed(char_id),
                "first_seen_chapter": chapter_num,
                "last_seen_chapter": chapter_num,
                "mentions": 0,
            }
        elif self._normalise(name) != self._normalise(self.characters[char_id].get("ten_chuan", "")):
            self.characters[char_id].setdefault("alias_merge_log", []).append(
                {"chapter": chapter_num, "alias": name, "canonical_id": char_id}
            )
            log(f"Merged alias '{name}' into {char_id} in chapter {chapter_num}.", "Bible")

        record = self.characters[char_id]
        record["mentions"] = int(record.get("mentions", 0)) + 1
        known_names = {
            self._normalise(record.get("ten_chuan", "")),
            *(self._normalise(a) for a in record.get("ten_goi_khac", [])),
        }
        for alias in [name, *aliases]:
            norm = self._normalise(alias)
            if norm and norm not in known_names and alias != record.get("ten_chuan"):
                record.setdefault("ten_goi_khac", []).append(alias)
                known_names.add(norm)

        appearance = self.clean_visual(
            profile.get("appearance_en") or profile.get("ngoai_hinh_en") or ""
        )
        # Identity is immutable once useful traits exist; this prevents chapter drift.
        if appearance and len(str(record.get("ngoai_hinh_en", ""))) < 20:
            record["ngoai_hinh_en"] = appearance

        gender = str(profile.get("gender") or "").strip().lower()
        if gender in {"male", "female", "nonbinary", "unknown"} and record.get(
            "gioi_tinh", "unknown"
        ) == "unknown":
            record["gioi_tinh"] = gender

        role = str(profile.get("role") or "").strip()
        if role:
            normalized_role = self._normalise_role(role)
            if record.get("role", "minor") == "minor" or normalized_role == "main":
                record["vai_tro"] = role
                record["role"] = normalized_role

        age = str(profile.get("age_en") or "").strip()
        if age and not record.get("tuoi_en"):
            record["tuoi_en"] = age
        age_group = self._normalise_age(profile.get("age_group") or age)
        if age_group != "unknown" and record.get("age_group", "unknown") == "unknown":
            record["age_group"] = age_group
        voice = profile.get("voice_id") or profile.get("voice")
        if voice and not record.get("voice_id"):
            record["voice_id"] = str(voice)

        outfit = self.clean_visual(profile.get("outfit_en") or "")
        if outfit:
            self._upsert_outfit(record, outfit, chapter_num, profile)

        source_description = str(profile.get("description_source") or "").strip()
        if source_description:
            record["mo_ta_nguon"] = source_description

        first_seen = record.get("first_seen_chapter")
        if first_seen is None or chapter_num < first_seen:
            record["first_seen_chapter"] = chapter_num
        record["last_seen_chapter"] = chapter_num
        self._rebuild_alias_map()
        return char_id

    def identify_characters_in_text(self, text: str) -> List[str]:
        """Return IDs in mention order; deterministic ordering avoids random focus drift."""
        normalised_text = self._normalise(text)
        hits: List[tuple] = []
        for alias, char_id in self.alias_map.items():
            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
            match = re.search(pattern, normalised_text)
            if match:
                hits.append((match.start(), -len(alias), char_id))
        result: List[str] = []
        for _, _, char_id in sorted(hits):
            if char_id not in result:
                result.append(char_id)
        return result

    @staticmethod
    def _upsert_outfit(record: Dict[str, Any], description: str, chapter: int, profile: Dict[str, Any]) -> None:
        states = record.setdefault("outfit_states", [])
        active = [s for s in states if int(s.get("valid_from_ch", 1)) <= chapter
                  and (s.get("valid_to_ch") is None or int(s["valid_to_ch"]) >= chapter)]
        if active and active[-1].get("description_en") == description:
            return
        if active and profile.get("outfit_changed") is False:
            return
        for state in active:
            if int(state.get("valid_from_ch", 1)) < chapter:
                state["valid_to_ch"] = chapter - 1
        states.append({
            "outfit_id": str(profile.get("outfit_id") or f"{chapter}-{len(states) + 1}"),
            "description_en": description, "valid_from_ch": chapter,
            "valid_to_ch": profile.get("valid_to_ch"),
            "reason_vi": str(profile.get("outfit_reason_vi") or ""),
            "ref_image_path": str(profile.get("outfit_reference") or profile.get("ref_image_path") or ""),
        })
        record.setdefault("trang_phuc_theo_giai_doan", {})[f"ch{chapter}-{chapter}"] = description

    def get_outfit(self, char_id: str, chapter_num: int) -> str:
        """Trang phục của chương này; nếu chưa có thì lấy chương gần nhất trước đó."""
        states = self.characters.get(char_id, {}).get("outfit_states", [])
        valid = [s for s in states if int(s.get("valid_from_ch", 1)) <= chapter_num
                 and (s.get("valid_to_ch") is None or int(s["valid_to_ch"]) >= chapter_num)]
        if valid:
            return str(valid[-1].get("description_en", ""))
        best_outfit, best_start, default_outfit = "", -1, ""
        for range_str, value in self.characters.get(char_id, {}).get("trang_phuc_theo_giai_doan", {}).items():
            match = re.search(r"(\d+)\s*-\s*(\d+)", range_str)
            if match:
                start, end = int(match.group(1)), int(match.group(2))
                if start <= chapter_num <= end:
                    return value
                if end < chapter_num and start > best_start:
                    best_outfit, best_start = value, start
            elif "default" in range_str.lower():
                default_outfit = value
        return best_outfit or default_outfit

    def get_character_prompt(self, char_id: str, chapter_num: int = 1, include_outfit: bool = True) -> str:
        if char_id not in self.characters:
            return ""
        char = self.characters[char_id]
        appearance = str(char.get("ngoai_hinh_en", "")).strip()
        age = str(char.get("tuoi_en", "")).strip()
        if age and age.casefold() in appearance.casefold():
            age = ""
        gender_cues = self.MALE_POSITIVE_CUES if self.get_gender(char_id) == "male" else ""
        outfit = self.get_outfit(char_id, chapter_num) if include_outfit else ""
        parts = []
        if gender_cues:
            parts.append(gender_cues)
        if age:
            parts.append(age)
        if appearance:
            parts.append(appearance)
        if outfit:
            parts.append(outfit if outfit.casefold().startswith("wearing ") else f"wearing {outfit}")
        return ", ".join(p for p in parts if p)

    def get_gender_negative(self, char_ids: List[str]) -> str:
        """Trả về negative chống nữ tính hóa cho nhân vật nam (không chặn nữ khi cảnh có cả nam và nữ)."""
        genders = [self.get_gender(cid) for cid in char_ids if cid]
        if not genders:
            return ""
        if all(g == "male" for g in genders):
            return self.MALE_NEGATIVE_CUES
        if any(g == "male" for g in genders):
            return self.MIXED_MALE_NEGATIVE_CUES
        return ""

    def set_reference_image(self, char_id: str, path: str) -> None:
        if char_id in self.characters:
            self.characters[char_id]["anh_tham_chieu"] = path

    def casting_candidates(self, ids: List[str], min_mentions: int = 2) -> List[str]:
        """Nhân vật cần ảnh mẫu: vai chính/phụ quan trọng, chưa có ảnh tham chiếu."""
        result = []
        for char_id in ids:
            data = self.characters.get(char_id, {})
            if self.get_reference_image(char_id):
                continue
            role_norm = self.get_role(char_id)
            role_raw = str(data.get("vai_tro", "")).casefold()
            important = role_norm in ("main", "support") or any(k in role_raw for k in ("main", "chính", "support"))
            if important or int(data.get("mentions", 0)) >= min_mentions:
                result.append(char_id)
        return result

    def get_gender(self, char_id: str) -> str:
        data = self.characters.get(char_id, {})
        gender = str(data.get("gioi_tinh", "unknown")).lower()
        if gender in {"male", "female"}:
            return gender
        appearance = str(data.get("ngoai_hinh_en", "")).lower()
        if any(token in appearance for token in ("woman", "female", "girl")):
            return "female"
        if any(token in appearance for token in ("man", "male", "boy")):
            return "male"
        return "unknown"

    def get_voice(self, char_id: str) -> Optional[str]:
        value = self.characters.get(char_id, {}).get("voice_id") or self.characters.get(char_id, {}).get("voice")
        return str(value) if value else None

    def set_voice(self, char_id: str, voice_id: str) -> None:
        if char_id in self.characters:
            self.characters[char_id]["voice_id"] = voice_id

    def get_age_group(self, char_id: str) -> str:
        value = self.characters.get(char_id, {}).get("age_group", "unknown")
        return value if value in {"child", "teen", "young", "adult", "elder"} else "unknown"

    def get_role(self, char_id: str) -> str:
        value = self.characters.get(char_id, {}).get("role")
        return value if value in {"main", "support", "minor"} else self._normalise_role(self.characters.get(char_id, {}).get("vai_tro"))

    def get_outfit_reference(self, char_id: str, chapter: int) -> Optional[str]:
        states = self.characters.get(char_id, {}).get("outfit_states", [])
        valid = [s for s in states if int(s.get("valid_from_ch", 1)) <= chapter
                 and (s.get("valid_to_ch") is None or int(s["valid_to_ch"]) >= chapter)]
        path = str(valid[-1].get("ref_image_path", "")) if valid else ""
        if not path:
            return None
        if not os.path.isabs(path):
            root = os.path.dirname(os.path.dirname(os.path.abspath(self.filepath)))
            candidate = os.path.normpath(os.path.join(root, path))
            if os.path.exists(candidate):
                return candidate
        return os.path.normpath(path) if os.path.exists(path) else None

    def set_outfit_reference(self, char_id: str, chapter: int, path: str) -> None:
        if char_id not in self.characters:
            return
        states = self.characters[char_id].setdefault("outfit_states", [])
        valid = [s for s in states if int(s.get("valid_from_ch", 1)) <= chapter
                 and (s.get("valid_to_ch") is None or int(s["valid_to_ch"]) >= chapter)]
        if valid:
            valid[-1]["ref_image_path"] = path
        else:
            states.append({"outfit_id": f"{chapter}-reference", "description_en": self.get_outfit(char_id, chapter),
                           "valid_from_ch": chapter, "valid_to_ch": None, "ref_image_path": path})

    def get_seed(self, char_id: str) -> int:
        data = self.characters.get(char_id, {})
        try:
            seed = int(data.get("seed", -1))
        except (TypeError, ValueError):
            seed = -1
        return seed if seed > 0 else self._stable_seed(char_id)

    def get_reference_image(self, char_id: str) -> Optional[str]:
        """Đường dẫn ảnh mẫu (lưu tương đối theo thư mục dự án để chạy được ở mọi máy)."""
        ref = str(self.characters.get(char_id, {}).get("anh_tham_chieu", ""))
        if not ref:
            return None
        if not os.path.isabs(ref):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(self.filepath)))
            candidate = os.path.normpath(os.path.join(project_root, ref))
            if os.path.exists(candidate):
                return candidate
        return os.path.normpath(ref) if os.path.exists(ref) else None

    def build_llm_context(
        self,
        max_characters: Optional[int] = None,
        only_ids: Optional[List[str]] = None,
        chapter: Optional[int] = None,
    ) -> str:
        items = self.characters.items()
        if only_ids is not None:
            wanted = set(only_ids)
            items = [(k, v) for k, v in items if k in wanted]
        ordered = sorted(
            items,
            key=lambda item: (
                item[1].get("last_seen_chapter") is None,
                -(item[1].get("last_seen_chapter") or 0),
                item[1].get("ten_chuan", ""),
            ),
        )
        if max_characters is not None:
            ordered = ordered[:max_characters]
        lines = []
        for char_id, data in ordered:
            aliases = ", ".join(data.get("ten_goi_khac", [])) or "none"
            appearance = data.get("ngoai_hinh_en", "") or "not established yet"
            ch = chapter if chapter is not None else int(data.get("last_seen_chapter") or 1)
            outfit = self.get_outfit(char_id, ch) or "not established yet"
            lines.append(
                f"- id={char_id}; name={data.get('ten_chuan')}; aliases={aliases}; "
                f"gender={data.get('gioi_tinh', 'unknown')}; identity={appearance}; outfit={outfit}"
            )
        return "\n".join(lines)
