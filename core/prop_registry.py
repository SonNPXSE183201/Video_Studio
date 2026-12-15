"""Persistent bible for story-critical props and time-bounded ownership."""
import os
from typing import Any, Dict, List, Optional

from core.character_registry import CharacterRegistry
from core.utils import read_json, write_json


class PropRegistry:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.props: Dict[str, Dict[str, Any]] = read_json(filepath, {}) or {}
        self.alias_map: Dict[str, str] = {}
        self._rebuild()

    _norm = staticmethod(CharacterRegistry._normalise)

    def _rebuild(self) -> None:
        self.alias_map = {}
        for prop_id, data in self.props.items():
            for name in [data.get("name", ""), *data.get("aliases", [])]:
                key = self._norm(name)
                if key and key not in self.alias_map:
                    self.alias_map[key] = prop_id

    def save(self) -> None:
        write_json(self.filepath, self.props)

    def resolve(self, value: Any) -> Optional[str]:
        if not value:
            return None
        raw = str(value).strip()
        return raw if raw in self.props else self.alias_map.get(self._norm(raw))

    def upsert(self, profile: Dict[str, Any], chapter: int) -> Optional[str]:
        name = str(profile.get("name") or profile.get("canonical_name") or "").strip()
        if not name:
            return None
        prop_id = self.resolve(profile.get("id")) or self.resolve(name)
        if not prop_id:
            base = CharacterRegistry.make_character_id(name) or "prop"
            prop_id, suffix = base, 2
            while prop_id in self.props:
                prop_id, suffix = f"{base}{suffix}", suffix + 1
            self.props[prop_id] = {
                "name": name, "aliases": [], "category": str(profile.get("category") or "artifact"),
                "visual_en": "", "ref_image_path": "", "ownership": [],
                "first_seen_chapter": chapter,
            }
        record = self.props[prop_id]
        for alias in profile.get("aliases", []) or []:
            alias = str(alias).strip()
            # Ambiguous aliases are retained in source profile only when a unique
            # existing match is absent; never hijack another prop's alias.
            owner = self.alias_map.get(self._norm(alias))
            if alias and owner in (None, prop_id) and alias != record["name"] and alias not in record["aliases"]:
                record["aliases"].append(alias)
        visual = str(profile.get("visual_en") or profile.get("description_en") or "").strip()
        if visual and len(record.get("visual_en", "")) < 20:
            record["visual_en"] = visual
        if profile.get("category"):
            record["category"] = str(profile["category"])
        if profile.get("reference_image") or profile.get("ref_image_path"):
            record["ref_image_path"] = str(profile.get("reference_image") or profile.get("ref_image_path"))
        owner = profile.get("owner_char_id") or profile.get("owner")
        if owner is not None:
            self._set_owner(record, str(owner) or None, chapter, profile.get("owner_valid_to_ch"))
        record["last_seen_chapter"] = chapter
        self._rebuild()
        return prop_id

    @staticmethod
    def _set_owner(record: Dict[str, Any], owner: Optional[str], chapter: int, valid_to: Optional[int] = None) -> None:
        history = record.setdefault("ownership", [])
        active = [x for x in history if int(x.get("valid_from_ch", 1)) <= chapter
                  and (x.get("valid_to_ch") is None or int(x["valid_to_ch"]) >= chapter)]
        if active and active[-1].get("owner_char_id") == owner:
            if valid_to is not None:
                active[-1]["valid_to_ch"] = valid_to
            return
        for state in active:
            if int(state.get("valid_from_ch", 1)) < chapter:
                state["valid_to_ch"] = chapter - 1
        history.append({"owner_char_id": owner, "valid_from_ch": chapter, "valid_to_ch": valid_to})

    def description(self, prop_id: str) -> str:
        return str(self.props.get(prop_id, {}).get("visual_en", "")).strip()

    def get_reference_image(self, prop_id: str) -> Optional[str]:
        path = str(self.props.get(prop_id, {}).get("ref_image_path", ""))
        if not path:
            return None
        if not os.path.isabs(path):
            root = os.path.dirname(os.path.dirname(os.path.abspath(self.filepath)))
            candidate = os.path.join(root, path)
            if os.path.exists(candidate):
                return candidate
        return path if os.path.exists(path) else None

    def set_reference_image(self, prop_id: str, path: str) -> None:
        if prop_id in self.props:
            self.props[prop_id]["ref_image_path"] = path

    def owner_at(self, prop_id: str, chapter: int) -> Optional[str]:
        history = self.props.get(prop_id, {}).get("ownership", [])
        valid = [x for x in history if int(x.get("valid_from_ch", 1)) <= chapter
                 and (x.get("valid_to_ch") is None or int(x["valid_to_ch"]) >= chapter)]
        return valid[-1].get("owner_char_id") if valid else None

    def build_llm_context(self, max_items: Optional[int] = None, only_ids: Optional[List[str]] = None) -> str:
        items = self.props.items()
        if only_ids is not None:
            ids = set(only_ids)
            items = [(key, value) for key, value in items if key in ids]
        if max_items is not None:
            items = sorted(items, key=lambda item: -(item[1].get("last_seen_chapter") or 0))[:max_items]
        return "\n".join(
            f"- id={key}; name={data.get('name')}; aliases={', '.join(data.get('aliases', [])) or 'none'}; "
            f"category={data.get('category')}; look={data.get('visual_en') or 'not established'}"
            for key, data in items
        )
