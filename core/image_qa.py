"""Kiểm tra ảnh tự động bằng model thị giác (Ollama): đúng số người, đúng thời đại, khớp cảnh."""
from typing import Any, Dict

from core.ollama_client import OllamaClient

EXPECTED_PEOPLE = {"none": (0, 0), "single": (1, 1), "pair": (2, 2), "group": (3, 12), "crowd": (3, 99)}
QA_SCHEMA = {
    "type": "object",
    "properties": {
        "people_count": {"type": "integer"}, "matches_scene": {"type": "number"},
        "identity_match_0_10": {"type": "number"}, "outfit_accessory_match_0_10": {"type": "number"},
        "props_action_match_0_10": {"type": "number"}, "donghua_3d_style_0_10": {"type": "number"},
        "anachronism": {"type": "boolean"}, "anachronism_items": {"type": "array", "items": {"type": "string"}},
        "deformed": {"type": "boolean"}, "anatomy_ok": {"type": "boolean"}, "has_text": {"type": "boolean"},
        "failure_tags": {"type": "array", "items": {"type": "string"}}, "issue_vi": {"type": "string"},
        "repair_add_positive_en": {"type": "string"}, "repair_add_negative_en": {"type": "string"},
        "recommended_action": {"type": "string", "enum": ["pass", "retry_prompt_patch", "retry_higher_ref_weight", "retry_new_seed"]},
    },
    "required": ["people_count", "matches_scene", "anachronism", "deformed", "has_text", "issue_vi",
                 "identity_match_0_10", "outfit_accessory_match_0_10", "props_action_match_0_10",
                 "donghua_3d_style_0_10", "anatomy_ok", "failure_tags", "repair_add_positive_en",
                 "repair_add_negative_en", "recommended_action"],
}


class ImageQA:
    def __init__(self, ollama: OllamaClient, cfg: Dict[str, Any], style: Dict[str, Any], series: Dict[str, Any]):
        self.ollama = ollama
        self.cfg = cfg
        self.style = style
        self.series = series
        self.enabled = bool(cfg.get("enabled", True))
        self.min_score = int(cfg.get("min_score", 6))

    def available(self) -> bool:
        return self.enabled and self.ollama.has_model(self.ollama.vision_model)

    def review(self, image_path: str, scene: Dict[str, Any]) -> Dict[str, Any]:
        meta = scene["meta"]
        world = self.series.get("setting_en") or self.style.get("world_en", "")
        era = self.series.get("era_en") or ""
        system = (
            "You are a strict film continuity supervisor checking AI-generated stills. "
            "Compare the final image against the reference images in order and the bible details. "
            "The generated scene is the last image. Return strict JSON only."
        )
        prompt = (
            f"Intended world: {world}. Era: {era}.\n"
            f"Must avoid: {self.style.get('negative', '')}\n"
            f"Intended shot: {meta.get('subject_en', '')}. {meta.get('action_en', '')}\n"
            f"Intended number of people: {meta.get('population_mode')}\n\n"
            f"Bible reference images supplied: {len(scene.get('reference_images') or [])}.\n"
            f"Character bible: {scene.get('character_bible', '')}\nOutfit bible: {scene.get('outfit_bible', '')}\n"
            f"Location bible: {scene.get('location_bible', '')}\nProp bible: {scene.get('prop_bible', '')}\n\n"
            "Compare identity, clothing/accessories, location, props/actions, 3D donghua style and anatomy. "
            "Give actionable English repair additions and set recommended_action to pass, retry_prompt_patch, "
            "retry_higher_ref_weight, or retry_new_seed.\nAnswer:\n"
            '{"people_count":0,"matches_scene":0,"anachronism":false,"anachronism_items":[],'
            '"deformed":false,"has_text":false,"issue_vi":"mô tả ngắn lỗi nếu có",'
            '"identity_match_0_10":10,"outfit_accessory_match_0_10":10,"props_action_match_0_10":10,'
            '"donghua_3d_style_0_10":10,"anatomy_ok":true,"failure_tags":[],"repair_add_positive_en":"",'
            '"repair_add_negative_en":"","recommended_action":"pass"}\n'
            "matches_scene is 0-10. anachronism = objects/clothing/buildings that do not belong "
            "to the intended world and era. deformed = broken anatomy, extra limbs, melted faces. "
            "has_text = visible letters, captions or watermark."
        )
        refs = [str(p) for p in (scene.get("qa_reference_images") or scene.get("reference_images") or []) if p]
        images = list(dict.fromkeys(refs + [image_path]))
        result = self.ollama.generate_json(
            prompt, system_prompt=system, images=images, model=self.ollama.vision_model, temperature=0.1,
            json_schema=QA_SCHEMA,
        )
        if not isinstance(result, dict):
            return {"ok": True, "skipped": True, "reason": "VLM không trả lời"}
        reasons = []
        errors = []
        try:
            people = int(result.get("people_count", -1))
        except (TypeError, ValueError):
            people = -1
        low, high = EXPECTED_PEOPLE.get(meta.get("population_mode", "single"), (0, 99))
        if people >= 0 and not (low <= people <= high):
            message = f"số người {people} (cần {low}-{high})"
            reasons.append(message)
            errors.append({"code": "people_count", "severity": "error", "message": message})
        try:
            score = float(result.get("matches_scene", 10))
        except (TypeError, ValueError):
            score = 10.0
        if score < self.min_score:
            message = f"không khớp cảnh ({score:.0f}/10)"
            reasons.append(message)
            errors.append({"code": "scene_mismatch", "severity": "error", "message": message})
        for field, label, code in (
            ("identity_match_0_10", "identity mismatch", "identity_match"),
            ("outfit_accessory_match_0_10", "outfit/accessory mismatch", "outfit_match"),
            ("props_action_match_0_10", "prop/action mismatch", "prop_action_match"),
            ("donghua_3d_style_0_10", "3D donghua style mismatch", "style_match"),
        ):
            try:
                component = float(result.get(field, 10))
            except (TypeError, ValueError):
                component = 10.0
            threshold = float(self.cfg.get("min_component_score", self.min_score))
            if component < threshold:
                message = f"{label} ({component:.0f}/10)"
                reasons.append(message)
                errors.append({"code": code, "severity": "error", "message": message})
        if result.get("anachronism"):
            message = "sai thời đại: " + ", ".join(map(str, result.get("anachronism_items", [])))[:120]
            reasons.append(message)
            errors.append({"code": "anachronism", "severity": "error", "message": message})
        if result.get("deformed"):
            reasons.append("dị dạng")
            errors.append({"code": "anatomy", "severity": "error", "message": "dị dạng"})
        if result.get("anatomy_ok") is False and not result.get("deformed"):
            reasons.append("anatomy failed")
            errors.append({"code": "anatomy", "severity": "error", "message": "Anatomy did not pass"})
        if result.get("has_text") and self.cfg.get("reject_text", True):
            reasons.append("có chữ trong ảnh")
            errors.append({"code": "visible_text", "severity": "error", "message": "có chữ trong ảnh"})
        for tag in result.get("failure_tags", []) or []:
            errors.append({"code": str(tag), "severity": "warning", "message": str(tag)})
        repair = {
            "add_positive_en": str(result.get("repair_add_positive_en") or ""),
            "add_negative_en": str(result.get("repair_add_negative_en") or ""),
            "recommended_action": str(result.get("recommended_action") or ("pass" if not reasons else "retry_prompt_patch")),
        }
        return {
            "ok": not reasons,
            "score": score,
            "people": people,
            "reasons": reasons,
            "note": str(result.get("issue_vi", ""))[:200],
            "errors": errors,
            "repair_directives": repair,
            "reference_count": len(refs),
        }
