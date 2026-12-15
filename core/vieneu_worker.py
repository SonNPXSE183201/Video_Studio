"""Tiến trình worker cô lập chạy VieNeu-TTS v3 Turbo trong venv riêng (/opt/vieneu-venv).

Giao tiếp qua JSON từng dòng trên stdin/stdout để tách hoàn toàn torch/transformers
của VieNeu (torch 2.8 + transformers 4.57.6) khỏi ComfyUI / main venv.

Mọi log/print từ thư viện bên ngoài được chuyển sang stderr để stdout luôn là JSON thuần.

Các lệnh hỗ trợ (stdin JSON -> stdout JSON):
  - {"cmd": "ping"}
  - {"cmd": "load", "mode": "v3turbo", "backend": "auto", "batch_size": 32, ...}
  - {"cmd": "list_voices", "backbone_repo": null}
  - {"cmd": "synthesize_batch", "voice": "Ngọc Huyền", "texts": [...], "out_paths": [...], "sampling": {...}, "seed": 1234}
    hoặc {"cmd": "synthesize_batch", "items": [{"text": ..., "voice": ..., "out_path": ...}], ...}
  - {"cmd": "unload"}
  - {"cmd": "quit"}
"""
import gc
import json
import os
import sys
import time
import unicodedata
import wave
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 48_000
DEFAULT_NARRATOR = "Ngọc Huyền"


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", str(value or "")).strip()


def _write_wav_file(path: str, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.999:
        data = data * (0.999 / peak)
    pcm = np.round(np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    tmp = f"{path}.tmp.wav"
    with wave.open(tmp, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sr))
        handle.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def _load_manifest_metadata(backbone_repo: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Đọc metadata giọng từ voices_v3_turbo.json trong gói vieneu (và backbone_repo nếu có)."""
    paths: List[str] = []
    try:
        import vieneu  # type: ignore

        pkg_dir = os.path.dirname(os.path.abspath(vieneu.__file__))
        paths.append(os.path.join(pkg_dir, "assets", "voices_v3_turbo.json"))
    except Exception:
        pass
    if backbone_repo and os.path.isdir(backbone_repo):
        paths.append(os.path.join(backbone_repo, "voices_v3_turbo.json"))

    meta: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                raw = json.load(handle) or {}
        except Exception:
            continue
        presets = raw.get("presets") if isinstance(raw, dict) else None
        if isinstance(presets, dict):
            for vid, info in presets.items():
                entry = dict(info) if isinstance(info, dict) else {}
                entry.setdefault("id", vid)
                meta[_nfc(vid)] = entry
    return meta


def _normalize_voice_entry(
    vid: str,
    label: str,
    manifest: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    info = manifest.get(_nfc(vid)) or {}
    entry: Dict[str, Any] = {
        "id": str(vid),
        "label": str(label or info.get("label") or info.get("description") or vid),
    }
    for key in ("gender", "region", "accent", "style", "description"):
        if info.get(key):
            entry[key] = str(info[key])
    return entry


class VieNeuWorker:
    """Quản lý vòng đời VieNeu trong worker process: nạp một lần, giải phóng theo yêu cầu."""

    def __init__(self, factory: Optional[Callable[..., Any]] = None):
        self._factory = factory
        self.tts: Any = None
        self._load_cfg: Optional[Dict[str, Any]] = None
        self._ref_cache: Dict[str, Tuple[Any, Any]] = {}

    def _create_tts(self, kwargs: Dict[str, Any]) -> Any:
        if self._factory is not None:
            return self._factory(**kwargs)
        from vieneu import Vieneu  # type: ignore

        return Vieneu(**kwargs)

    def _build_load_kwargs(self, req: Dict[str, Any]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "mode": str(req.get("mode") or "v3turbo"),
            "backend": str(req.get("backend") or "auto"),
            "max_batch_size": int(req.get("batch_size") or 32),
        }
        if req.get("precision"):
            kwargs["precision"] = str(req["precision"])
        if req.get("backbone_repo"):
            kwargs["backbone_repo"] = str(req["backbone_repo"])
            if kwargs["backend"] == "auto":
                kwargs["backend"] = "pytorch"
        return kwargs

    def load(self, req: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        kwargs = self._build_load_kwargs(req or {})
        if self.tts is not None and self._load_cfg == kwargs:
            return {
                "ok": True,
                "already_loaded": True,
                "backend": str(getattr(self.tts, "backend", kwargs["backend"])),
                "sample_rate": int(getattr(self.tts, "sample_rate", SAMPLE_RATE)),
            }
        if self.tts is not None:
            self.unload()
        started = time.time()
        self.tts = self._create_tts(kwargs)
        self._load_cfg = kwargs
        self._ref_cache.clear()
        return {
            "ok": True,
            "already_loaded": False,
            "backend": str(getattr(self.tts, "backend", kwargs["backend"])),
            "sample_rate": int(getattr(self.tts, "sample_rate", SAMPLE_RATE)),
            "elapsed_sec": round(time.time() - started, 3),
        }

    def unload(self) -> Dict[str, Any]:
        if self.tts is not None:
            try:
                if hasattr(self.tts, "close"):
                    self.tts.close()
            except Exception:
                pass
            self.tts = None
        self._load_cfg = None
        self._ref_cache.clear()
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass
        return {"ok": True, "unloaded": True}

    def list_voices(self, req: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = req or {}
        backbone_repo = req.get("backbone_repo") or (self._load_cfg or {}).get("backbone_repo")
        manifest = _load_manifest_metadata(backbone_repo)

        # Nếu model chưa nạp mà đọc được manifest trong gói vieneu (và không bị ép nạp), trả luôn không tốn VRAM.
        if self.tts is None and not req.get("force_load") and manifest:
            voices = [_normalize_voice_entry(info.get("id", k), info.get("description", ""), manifest)
                      for k, info in manifest.items()]
            return {"ok": True, "voices": voices, "source": "manifest"}

        if self.tts is None:
            self.load(req)

        raw_voices = self.tts.list_preset_voices() if hasattr(self.tts, "list_preset_voices") else []
        voices: List[Dict[str, Any]] = []
        seen = set()
        for item in raw_voices:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                label, vid = str(item[0]), str(item[1])
            elif isinstance(item, dict):
                vid = str(item.get("id") or item.get("name") or "")
                label = str(item.get("label") or vid)
            else:
                vid = label = str(item)
            key = _nfc(vid)
            if not key or key in seen:
                continue
            seen.add(key)
            voices.append(_normalize_voice_entry(vid, label, manifest))
        return {"ok": True, "voices": voices, "source": "sdk"}

    def _resolve_voice(self, voice_name: str) -> str:
        wanted = str(voice_name or DEFAULT_NARRATOR).strip() or DEFAULT_NARRATOR
        if hasattr(self.tts, "resolve_voice_name"):
            resolved = self.tts.resolve_voice_name(wanted)
            if resolved:
                return str(resolved)
        # Fallback: so khớp chuẩn NFC trong list_preset_voices
        if hasattr(self.tts, "list_preset_voices"):
            wanted_norm = _nfc(wanted).casefold()
            for item in self.tts.list_preset_voices():
                vid = str(item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else item)
                if _nfc(vid).casefold() == wanted_norm:
                    return vid
        raise ValueError(f"VieNeu không có preset giọng '{wanted}'.")

    def _get_ref(self, resolved_voice: str) -> Tuple[Any, Any]:
        if resolved_voice not in self._ref_cache:
            self._ref_cache[resolved_voice] = self.tts._resolve_ref(resolved_voice, None, True, True)
        return self._ref_cache[resolved_voice]

    @staticmethod
    def _set_seed(seed: Optional[int]) -> None:
        if seed is None:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        try:
            torch_mod.manual_seed(int(seed))
            if torch_mod.cuda.is_available():
                torch_mod.cuda.manual_seed_all(int(seed))
        except Exception:
            pass

    @staticmethod
    def _sampling(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        c = cfg or {}
        return {
            "temperature": float(c.get("temperature", 0.8)),
            "top_k": int(c.get("top_k", 25)),
            "top_p": float(c.get("top_p", 0.95)),
            "max_new_frames": int(c.get("max_new_frames", 300)),
            "repetition_penalty": float(c.get("repetition_penalty", 1.2)),
        }

    def _infer_group(self, texts: List[str], voice: str, sampling: Dict[str, Any], seed: Optional[int]) -> List[np.ndarray]:
        resolved = self._resolve_voice(voice)
        self._set_seed(seed)
        if hasattr(self.tts, "_resolve_ref") and hasattr(self.tts, "_infer_chunks"):
            speaker_emb, ref_codes = self._get_ref(resolved)
            max_batch = int(getattr(self.tts, "max_batch_size", 32) or 32)
            wavs = self.tts._infer_chunks(
                list(texts),
                speaker_emb,
                ref_codes,
                ref_codes is not None,
                max_batch,
                sampling,
            )
            return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
        # Dự phòng nếu bản vieneu tương lai đổi hàm nội bộ
        out: List[np.ndarray] = []
        for text in texts:
            wav = self.tts.infer(text, voice=resolved)
            out.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        return out

    def synthesize_batch(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if self.tts is None:
            self.load(req.get("load_cfg") or req)

        sampling = self._sampling(req.get("sampling"))
        seed = req.get("seed")
        sr = int(getattr(self.tts, "sample_rate", SAMPLE_RATE))

        # Hỗ trợ hai dạng request: items=[{text, voice, out_path}] hoặc voice+texts+out_paths
        items = req.get("items")
        if items is None:
            default_voice = str(req.get("voice") or DEFAULT_NARRATOR)
            texts = list(req.get("texts") or [])
            out_paths = list(req.get("out_paths") or [])
            if len(texts) != len(out_paths):
                raise ValueError("texts và out_paths phải cùng độ dài.")
            items = [{"text": t, "voice": default_voice, "out_path": p} for t, p in zip(texts, out_paths)]

        if not items:
            return {"ok": True, "sample_rate": sr, "count": 0, "elapsed_sec": 0.0}

        started = time.time()
        # Gom theo (voice, seed) để chạy batch GPU hiệu quả trên mỗi giọng
        groups: Dict[Tuple[str, Any], List[Tuple[int, Dict[str, Any]]]] = {}
        for idx, item in enumerate(items):
            voice = str(item.get("voice") or req.get("voice") or DEFAULT_NARRATOR)
            item_seed = item.get("seed", seed)
            groups.setdefault((voice, item_seed), []).append((idx, item))

        for (voice, group_seed), entries in groups.items():
            group_texts = [str(it["text"]) for _, it in entries]
            wavs = self._infer_group(group_texts, voice, sampling, group_seed)
            if len(wavs) != len(entries):
                raise RuntimeError(f"VieNeu trả {len(wavs)} audio cho {len(entries)} chunk.")
            for (_, it), wav in zip(entries, wavs):
                _write_wav_file(str(it["out_path"]), wav, sr)

        return {
            "ok": True,
            "sample_rate": sr,
            "count": len(items),
            "elapsed_sec": round(time.time() - started, 3),
        }

    def handle_request(self, req: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        cmd = str(req.get("cmd") or "").strip().lower()
        if cmd == "ping":
            return {"ok": True, "pong": True, "loaded": self.tts is not None}, False
        if cmd == "load":
            return self.load(req), False
        if cmd == "list_voices":
            return self.list_voices(req), False
        if cmd == "synthesize_batch":
            return self.synthesize_batch(req), False
        if cmd == "unload":
            return self.unload(), False
        if cmd == "quit":
            self.unload()
            return {"ok": True, "bye": True}, True
        return {"ok": False, "error": f"Lệnh không hợp lệ: {cmd!r}"}, False

    def serve(self, stdin=None, stdout=None) -> int:
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            should_quit = False
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    resp = {"ok": False, "error": "Yêu cầu phải là JSON object."}
                else:
                    resp, should_quit = self.handle_request(req)
            except Exception as exc:
                resp = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
            if should_quit:
                break
        self.unload()
        return 0


def main() -> int:
    protocol_out = sys.stdout
    # Chuyển mọi print() của thư viện AI sang stderr để không làm hỏng giao thức JSON trên stdout.
    sys.stdout = sys.stderr
    worker = VieNeuWorker()
    return worker.serve(sys.stdin, protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
