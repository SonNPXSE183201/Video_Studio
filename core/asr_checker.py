"""Nghe lại audio TTS bằng ASR (PhoWhisper) để phát hiện vấp, nuốt chữ, đọc sượt."""
import os
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from core.audio_utils import resample
from core.utils import log


def normalize_compare(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", "", text)


def _strip_accents(text: str) -> str:
    """Bỏ dấu thanh/mũ tiếng Việt để nhận diện tên riêng Hán-Việt bị ASR đổi dấu."""
    text = unicodedata.normalize("NFKD", text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _drop_terms(text: str, terms: Iterable[str]) -> str:
    """Bỏ tên riêng / thuật ngữ glossary khỏi chuỗi so sánh."""
    text = unicodedata.normalize("NFC", text or "").lower()
    for term in sorted({unicodedata.normalize("NFC", str(t)).strip().lower() for t in terms if t and str(t).strip()}, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", " ", text)
    return text


def _drop_folded_terms(text: str, terms: Iterable[str]) -> str:
    """Bỏ các tên riêng (đã xuất hiện ở reference) khỏi hypothesis kể cả khi ASR nghe sai dấu thanh."""
    if not text or not terms:
        return text
    # Tách thành token chữ và khoảng trắng/dấu câu để giữ cấu trúc nguyên vẹn khi xóa cụm từ khớp bỏ dấu.
    tokens = re.findall(r"\w+|\W+", unicodedata.normalize("NFC", text).lower())
    word_positions = [i for i, tok in enumerate(tokens) if re.match(r"^\w+$", tok)]
    folded_words = [_strip_accents(tokens[i]) for i in word_positions]
    removed = [False] * len(word_positions)

    term_seqs: List[List[str]] = []
    for raw in terms:
        words = re.findall(r"\w+", _strip_accents(unicodedata.normalize("NFC", str(raw)).lower()))
        if not words:
            continue
        # Chỉ bỏ dấu cho cụm >= 2 từ hoặc từ >= 4 ký tự để không xóa nhầm từ phổ thông ngắn.
        if len(words) >= 2 or len(words[0]) >= 4:
            term_seqs.append(words)
    term_seqs.sort(key=lambda seq: (len(seq), sum(len(w) for w in seq)), reverse=True)

    for seq in term_seqs:
        k = len(seq)
        if k > len(folded_words):
            continue
        for start in range(len(folded_words) - k + 1):
            if any(removed[start : start + k]):
                continue
            if folded_words[start : start + k] == seq:
                for pos in range(start, start + k):
                    removed[pos] = True

    for idx, is_removed in enumerate(removed):
        if is_removed:
            tokens[word_positions[idx]] = " "
    return "".join(tokens)


def repeated_words(hypothesis: str, reference: str, n: int = 3) -> bool:
    """ASR nghe ra cụm n từ lặp liền nhau mà văn bản gốc không có -> giọng bị vấp/lặp."""
    def grams(text: str) -> List[str]:
        return re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text or "").lower()).split()

    hyp = grams(hypothesis)
    ref = " ".join(grams(reference))
    for size in range(1, n + 1):
        for i in range(len(hyp) - 2 * size + 1):
            a, b = hyp[i : i + size], hyp[i + size : i + 2 * size]
            if a == b and len("".join(a)) >= 2 and " ".join(a + b) not in ref:
                return True
    return False


def char_error_rate(reference: str, hypothesis: str, ignore: Iterable[str] = ()) -> float:
    """Tính tỷ lệ sai ký tự (CER); bỏ qua glossary / tên riêng trong `ignore`."""
    orig_ref = normalize_compare(reference)
    orig_hyp = normalize_compare(hypothesis)

    clean_terms = sorted(
        {unicodedata.normalize("NFC", str(t)).strip().lower() for t in (ignore or ()) if t and str(t).strip()},
        key=len,
        reverse=True,
    )
    if clean_terms:
        ref_nfc = unicodedata.normalize("NFC", reference or "").lower()
        present_terms = [
            term for term in clean_terms
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", ref_nfc)
        ]
        reference = _drop_terms(reference, clean_terms)
        hypothesis = _drop_terms(hypothesis, clean_terms)
        if present_terms:
            hypothesis = _drop_folded_terms(hypothesis, present_terms)

    ref = normalize_compare(reference)
    hyp = normalize_compare(hypothesis)
    if not ref:
        # Toàn bộ câu gốc chỉ gồm tên riêng/glossary bị bỏ qua: đạt nếu ASR có nghe thấy tiếng.
        if orig_ref and clean_terms:
            return 0.0 if orig_hyp else 1.0
        return 0.0 if not hyp else 1.0

    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (rc != hc),
            )
        previous = current
    return previous[-1] / float(len(ref))


def collect_ignore_terms(
    glossary: Optional[Dict[str, str]] = None,
    characters: Optional[Any] = None,
    locations: Optional[Any] = None,
    props: Optional[Any] = None,
    extra: Optional[Iterable[str]] = None,
    names_file: Optional[str] = None,
) -> List[str]:
    """Gom toàn bộ thuật ngữ glossary và tên riêng từ Story Bible để bỏ qua khi chấm CER."""
    terms: List[str] = []
    seen = set()

    def add(value: Any) -> None:
        text = unicodedata.normalize("NFC", str(value or "")).strip()
        if not text:
            return
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(text)

    if isinstance(glossary, dict):
        for k, v in glossary.items():
            if str(k).startswith("_"):
                continue
            add(k)
            add(v)

    def add_registry(obj: Any, name_keys: Tuple[str, ...], alias_keys: Tuple[str, ...]) -> None:
        if obj is None:
            return
        records = None
        for attr in ("characters", "locations", "props", "items"):
            val = getattr(obj, attr, None)
            if isinstance(val, dict):
                records = val
                break
        if records is None and isinstance(obj, dict):
            records = obj
        if not isinstance(records, dict):
            return
        for rec in records.values():
            if not isinstance(rec, dict):
                continue
            for nk in name_keys:
                add(rec.get(nk))
            for ak in alias_keys:
                aliases = rec.get(ak)
                if isinstance(aliases, (list, tuple, set)):
                    for alias in aliases:
                        alias_str = str(alias or "").strip()
                        # Chỉ giữ alias có viết hoa hoặc chữ số (tránh danh từ chung như "đệ tử")
                        if alias_str and any(c.isupper() or c.isdigit() for c in alias_str):
                            add(alias_str)

    add_registry(characters, ("ten_chuan", "canonical_name", "name"), ("ten_goi_khac", "aliases"))
    add_registry(locations, ("ten_chuan", "name", "canonical_name"), ("ten_goi_khac", "aliases"))
    add_registry(props, ("ten_chuan", "name_vi", "name", "canonical_name"), ("ten_goi_khac", "aliases", "aliases_vi"))

    if names_file and os.path.isfile(names_file):
        try:
            with open(names_file, "r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        add(stripped)
        except Exception:
            pass

    for item in extra or ():
        add(item)

    return terms


class ASRChecker:
    def __init__(self, cfg: Dict[str, Any], ignore_terms: Optional[Iterable[str]] = None):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", True))
        self.model_id = self.cfg.get("model_id", "vinai/PhoWhisper-large")
        self.pipe = None
        self._failed = False
        self.ignore_terms: List[str] = list(ignore_terms or self.cfg.get("ignore_terms") or [])

    def set_ignore_terms(self, terms: Iterable[str]) -> None:
        self.ignore_terms = list(terms or ())

    def error_rate(self, reference: str, hypothesis: str, ignore: Optional[Iterable[str]] = None) -> float:
        merged = list(self.ignore_terms)
        if ignore:
            merged.extend(ignore)
        return char_error_rate(reference, hypothesis, ignore=merged)

    def load(self) -> bool:
        if not self.enabled or self._failed:
            return False
        if self.pipe is not None:
            return True
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            fp16 = device == 0 and "GTX 16" not in torch.cuda.get_device_name(0)
            dtype = torch.float16 if fp16 else torch.float32
        except Exception as exc:
            self._failed = True
            log(f"Không nạp được ASR ({exc}). Bỏ qua bước kiểm tra giọng.", "Cảnh báo")
            return False
        # PhoWhisper có thể bị khóa (gated) trên HuggingFace -> thử lần lượt các model dự phòng.
        candidates = [self.model_id] + [m for m in (self.cfg.get("fallback_model_ids") or ["openai/whisper-large-v3-turbo"]) if m != self.model_id]
        last_exc: Optional[Exception] = None
        for model_id in candidates:
            log(f"Nạp ASR '{model_id}' để kiểm tra giọng đọc...", "ASR")
            try:
                try:
                    self.pipe = pipeline("automatic-speech-recognition", model=model_id, device=device, dtype=dtype)
                except TypeError:
                    self.pipe = pipeline("automatic-speech-recognition", model=model_id, device=device, torch_dtype=dtype)
                self.model_id = model_id
                return True
            except Exception as exc:  # noqa: BLE001 - thử model kế tiếp
                last_exc = exc
                log(f"ASR '{model_id}' không dùng được: {str(exc).splitlines()[0][:160]}", "Cảnh báo")
        self._failed = True
        log(f"Không nạp được ASR nào ({last_exc}). Bỏ qua bước kiểm tra giọng.", "Cảnh báo")
        return False

    @staticmethod
    def _free_vram() -> None:
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def transcribe(self, samples: np.ndarray, sr: int) -> Optional[str]:
        if not self.load():
            return None
        audio = resample(samples, sr, 16000)
        for attempt in range(4):
            try:
                result = self.pipe({"raw": audio, "sampling_rate": 16000})
                return str(result.get("text", "")).strip()
            except Exception as exc:
                if "out of memory" not in str(exc).lower() or attempt == 3:
                    log(f"ASR lỗi: {str(exc)[:200]}", "Cảnh báo")
                    return None
                self._free_vram()
                time.sleep(5 * (attempt + 1))
        return None

    def transcribe_batch(
        self,
        items: Sequence[Tuple[np.ndarray, int]],
        batch_size: int = 8,
    ) -> List[Optional[str]]:
        """Nghe lại nhiều đoạn một lượt; hết VRAM thì chia nhỏ lô thay vì bỏ qua kiểm tra."""
        if not items or not self.load():
            return [None] * len(items)
        self._free_vram()
        audios = [resample(s, sr, 16000) for s, sr in items]
        size = max(1, int(self.cfg.get("batch_size", batch_size)))
        while size > 1:
            try:
                inputs = [{"raw": a, "sampling_rate": 16000} for a in audios]
                results = self.pipe(inputs, batch_size=size)
                return [str(r.get("text", "")).strip() for r in results]
            except Exception as exc:
                if "out of memory" not in str(exc).lower():
                    log(f"ASR batch lỗi ({str(exc)[:200]}); nghe từng đoạn.", "Cảnh báo")
                    break
                self._free_vram()
                size //= 2
                log(f"ASR hết VRAM, giảm lô còn {max(size, 1)} đoạn.", "ASR")
        return [self.transcribe(s, sr) for s, sr in items]

    def unload(self) -> None:
        if self.pipe is None:
            return
        import torch

        del self.pipe
        self.pipe = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
