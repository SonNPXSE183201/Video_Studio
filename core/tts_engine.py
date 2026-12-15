"""TTS Engine: hỗ trợ VieNeu-TTS v3 Turbo (48 kHz, worker venv cô lập) và OmniVoice dự phòng."""
import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.audio_utils import normalize_rms, read_wav, to_mono_float, trim_silence, write_wav
from core.utils import log

DEFAULT_VIENEU_VENV = "/opt/vieneu-venv"
VIENEU_SAMPLE_RATE = 48_000
DEFAULT_NARRATOR_VOICE = "Ngọc Huyền"


def _resolve_venv_python(venv_path: str) -> str:
    """Tìm đường dẫn binary python bên trong venv (hỗ trợ cả Linux và Windows)."""
    if os.path.isfile(venv_path):
        return venv_path
    candidates = [
        os.path.join(venv_path, "bin", "python"),
        os.path.join(venv_path, "Scripts", "python.exe"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _install_torch_accelerator_polyfill(torch) -> None:
    """transformers mới gọi torch.accelerator; PyTorch < 2.6 không có."""
    if hasattr(torch, "accelerator"):
        return

    class _PolyfillAccelerator:
        @staticmethod
        def current_accelerator():
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

        @staticmethod
        def is_available():
            return torch.cuda.is_available()

        @staticmethod
        def device_count():
            return torch.cuda.device_count()

    torch.accelerator = _PolyfillAccelerator()


class _VieNeuWorkerClient:
    """Client giao tiếp stdin/stdout JSON với tiến trình core/vieneu_worker.py trong /opt/vieneu-venv."""

    def __init__(self, cfg: Dict[str, Any]):
        vcfg = dict(cfg.get("vieneu") or {})
        self.cfg = cfg
        self.vcfg = vcfg
        self.venv_path = str(
            vcfg.get("venv_path")
            or cfg.get("venv_path")
            or os.environ.get("VIENEU_VENV")
            or DEFAULT_VIENEU_VENV
        )
        self.worker_python = str(
            vcfg.get("worker_python")
            or cfg.get("worker_python")
            or _resolve_venv_python(self.venv_path)
        )
        self.worker_script = str(
            vcfg.get("worker_script")
            or cfg.get("worker_script")
            or os.path.join(os.path.dirname(os.path.abspath(__file__)), "vieneu_worker.py")
        )
        self.proc: Optional[subprocess.Popen] = None
        self.loaded: bool = False
        self.sample_rate: int = int(vcfg.get("sample_rate", VIENEU_SAMPLE_RATE))
        self.runtime_backend: str = "?"
        self._voices_cache: Optional[List[Dict[str, Any]]] = None

    def _opt(self, key: str, default: Any = None) -> Any:
        if key in self.vcfg and self.vcfg[key] is not None:
            return self.vcfg[key]
        if key in self.cfg and self.cfg[key] is not None:
            return self.cfg[key]
        return default

    def _load_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "cmd": "load",
            "mode": str(self._opt("mode", "v3turbo")),
            "backend": str(self._opt("device_backend", self.vcfg.get("backend", "auto"))),
            "batch_size": int(self._opt("batch_size", 32)),
        }
        backbone = self._opt("backbone_repo")
        if backbone:
            payload["backbone_repo"] = str(backbone)
        precision = self._opt("precision")
        if precision:
            payload["precision"] = str(precision)
        return payload

    def sampling_params(self, override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = {
            "temperature": float(self._opt("temperature", 0.8)),
            "top_k": int(self._opt("top_k", 25)),
            "top_p": float(self._opt("top_p", 0.95)),
            "repetition_penalty": float(self._opt("repetition_penalty", 1.2)),
            "max_new_frames": int(self._opt("max_new_frames", 300)),
        }
        if override:
            params.update({k: v for k, v in override.items() if v is not None})
        return params

    def _is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _ensure_started(self) -> None:
        if self._is_alive():
            return
        if not os.path.exists(self.worker_python):
            raise RuntimeError(
                f"Không tìm thấy Python của VieNeu venv tại '{self.worker_python}'. "
                "Hãy chạy `bash pod/setup_vieneu.sh` để cài /opt/vieneu-venv."
            )
        if not os.path.exists(self.worker_script):
            raise RuntimeError(f"Không tìm thấy script worker VieNeu tại '{self.worker_script}'.")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        cache_dir = self._opt("cache_dir")
        if cache_dir:
            env["HF_HOME"] = str(cache_dir)
        self.proc = subprocess.Popen(
            [self.worker_python, "-u", self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.loaded = False

    def _send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_started()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except Exception as exc:
            self._kill_proc()
            raise RuntimeError(f"Lỗi giao tiếp worker VieNeu: {exc}") from exc

        if not line:
            err_text = ""
            if self.proc and self.proc.stderr is not None:
                try:
                    err_text = self.proc.stderr.read()[-800:].strip()
                except Exception:
                    err_text = ""
            code = self.proc.poll() if self.proc else None
            self._kill_proc()
            raise RuntimeError(f"Worker VieNeu thoát bất ngờ (code={code}): {err_text}")

        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Worker VieNeu trả về dữ liệu không phải JSON: {line[:200]!r}") from exc

        if not resp.get("ok"):
            raise RuntimeError(f"VieNeu worker lỗi ({payload.get('cmd')}): {resp.get('error', 'unknown')}")
        return resp

    def _kill_proc(self) -> None:
        proc = self.proc
        self.proc = None
        self.loaded = False
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass

    def load(self) -> None:
        if self.loaded and self._is_alive():
            return
        payload = self._load_payload()
        log(f"Nạp VieNeu-TTS v3 Turbo qua worker ({self.worker_python})...", "TTS")
        resp = self._send(payload)
        self.loaded = True
        self.runtime_backend = str(resp.get("backend") or payload["backend"])
        if resp.get("sample_rate"):
            self.sample_rate = int(resp["sample_rate"])
        elapsed = resp.get("elapsed_sec")
        if elapsed is not None:
            log(f"VieNeu sẵn sàng (backend {self.runtime_backend}, {self.sample_rate} Hz, {elapsed:.1f}s)", "TTS")

    def list_voices(self, force_load: bool = False) -> List[Dict[str, Any]]:
        if self._voices_cache is not None and not force_load:
            return list(self._voices_cache)
        payload: Dict[str, Any] = {
            "cmd": "list_voices",
            "force_load": bool(force_load),
        }
        backbone = self._opt("backbone_repo")
        if backbone:
            payload["backbone_repo"] = str(backbone)
        if force_load:
            payload.update({k: v for k, v in self._load_payload().items() if k != "cmd"})
        resp = self._send(payload)
        voices = list(resp.get("voices") or [])
        self._voices_cache = voices
        return list(voices)

    def synthesize_batch(
        self,
        texts: Sequence[str],
        voices: Sequence[str],
        seed: Optional[int] = None,
        sampling_override: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        if not texts:
            return []
        self.load()
        sampling = self.sampling_params(sampling_override)
        with tempfile.TemporaryDirectory(prefix="vieneu_batch_") as tmp_dir:
            items = []
            out_paths: List[str] = []
            for idx, (text, voice) in enumerate(zip(texts, voices)):
                out_path = os.path.join(tmp_dir, f"chunk_{idx:05d}.wav")
                out_paths.append(out_path)
                items.append({"text": str(text), "voice": str(voice), "out_path": out_path})
            resp = self._send({
                "cmd": "synthesize_batch",
                "items": items,
                "sampling": sampling,
                "seed": seed,
            })
            if resp.get("sample_rate"):
                self.sample_rate = int(resp["sample_rate"])
            results: List[Tuple[np.ndarray, int]] = []
            for path in out_paths:
                samples, sr = read_wav(path)
                results.append((samples, sr))
            return results

    def unload(self, stop_worker: bool = True) -> None:
        if not self._is_alive():
            self._kill_proc()
            return
        try:
            if stop_worker:
                self._send({"cmd": "quit"})
            else:
                self._send({"cmd": "unload"})
                self.loaded = False
                log("Đã giải phóng model VieNeu trong worker.", "TTS")
                return
        except Exception:
            pass
        self._kill_proc()
        log("Đã giải phóng và dừng worker VieNeu.", "TTS")


class TTSEngine:
    OPTIONAL_KWARGS = ("num_step", "guidance_scale", "speed", "t_shift", "denoise")

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg or {}
        self.backend = str(self.cfg.get("backend") or self.cfg.get("engine") or "omnivoice").strip().lower()
        if self.backend not in ("vieneu", "omnivoice"):
            raise ValueError(f"TTS backend không hợp lệ: {self.backend!r} (chỉ hỗ trợ 'vieneu' hoặc 'omnivoice').")

        self.model_id = self.cfg.get("model_id", "k2-fsa/OmniVoice")
        self.model = None
        self._unsupported: set = set()
        self._vieneu: Optional[_VieNeuWorkerClient] = None

        if self.backend == "vieneu":
            vcfg = self.cfg.get("vieneu") or {}
            self.default_voice = str(
                vcfg.get("narrator_voice")
                or self.cfg.get("narrator_voice")
                or vcfg.get("voice")
                or self.cfg.get("voice")
                or DEFAULT_NARRATOR_VOICE
            )
            self._vieneu = _VieNeuWorkerClient(self.cfg)
            self.sample_rate = self._vieneu.sample_rate
        else:
            self.default_voice = str(self.cfg.get("narrator_voice") or DEFAULT_NARRATOR_VOICE)
            self.sample_rate = int(self.cfg.get("sample_rate", 24000))

    def load(self) -> None:
        if self.backend == "vieneu":
            assert self._vieneu is not None
            self._vieneu.load()
            self.sample_rate = self._vieneu.sample_rate
            return
        if self.model is not None:
            return
        import torch

        _install_torch_accelerator_polyfill(torch)
        from omnivoice import OmniVoice

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        log(f"Nạp OmniVoice '{self.model_id}' trên {device.upper()}...", "TTS")
        self.model = OmniVoice.from_pretrained(self.model_id, device_map=device, dtype=dtype)
        model_sr = getattr(self.model, "sampling_rate", None) or getattr(self.model, "sample_rate", None)
        if model_sr:
            self.sample_rate = int(model_sr)

    def unload(self, stop_worker: bool = True) -> None:
        if self.backend == "vieneu":
            if self._vieneu is not None:
                self._vieneu.unload(stop_worker=stop_worker)
            return
        if self.model is None:
            return
        import torch

        del self.model
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log("Đã giải phóng OmniVoice khỏi VRAM.", "TTS")

    def list_voices(self, force_load: bool = False) -> List[Dict[str, Any]]:
        """Lấy danh sách preset giọng thật từ backend (VieNeu: qua worker; OmniVoice: rỗng)."""
        if self.backend == "vieneu":
            assert self._vieneu is not None
            return self._vieneu.list_voices(force_load=force_load)
        return []

    def _gen_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        for key in self.OPTIONAL_KWARGS:
            value = self.cfg.get(key)
            if value is not None and key not in self._unsupported:
                kwargs[key] = value
        return kwargs

    def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        seed: int = 1234,
        voice: Optional[str] = None,
    ) -> Tuple[np.ndarray, int]:
        if self.backend == "vieneu":
            chosen = voice or self.default_voice
            return self.synthesize_batch([text], voice=chosen, seed=seed)[0]

        self.load()
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        kwargs: Dict[str, Any] = {"text": text}
        if ref_audio and os.path.exists(ref_audio):
            kwargs["ref_audio"] = ref_audio
            if ref_text:
                kwargs["ref_text"] = ref_text
        kwargs.update(self._gen_kwargs())

        while True:
            try:
                audio = self.model.generate(**kwargs)
                break
            except TypeError as exc:
                # Phiên bản OmniVoice khác có thể không nhận một số tham số.
                bad = next((k for k in self.OPTIONAL_KWARGS if k in kwargs and k in str(exc)), None)
                if not bad:
                    raise
                log(f"OmniVoice không hỗ trợ tham số '{bad}', bỏ qua.", "TTS")
                self._unsupported.add(bad)
                kwargs.pop(bad, None)

        samples = audio[0] if isinstance(audio, (list, tuple)) else audio
        return to_mono_float(samples), self.sample_rate

    def synthesize_batch(
        self,
        texts: Sequence[str],
        voice: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        seed: int = 1234,
        voices: Optional[Sequence[Optional[str]]] = None,
        sampling_override: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        """Sinh hàng loạt nhiều chunk. VieNeu chạy batch trong worker; OmniVoice lặp tuần tự."""
        text_list = list(texts)
        if not text_list:
            return []
        if voices is not None:
            if len(voices) != len(text_list):
                raise ValueError("voices và texts phải có cùng số phần tử.")
            voice_list = [str(v or voice or self.default_voice) for v in voices]
        else:
            default_v = str(voice or self.default_voice)
            voice_list = [default_v] * len(text_list)

        if self.backend == "vieneu":
            assert self._vieneu is not None
            results = self._vieneu.synthesize_batch(
                text_list,
                voice_list,
                seed=seed,
                sampling_override=sampling_override,
            )
            self.sample_rate = self._vieneu.sample_rate
            return results

        # OmniVoice fallback: gọi synthesize tuần tự
        out: List[Tuple[np.ndarray, int]] = []
        for idx, (text, chosen_voice) in enumerate(zip(text_list, voice_list)):
            # Nếu synthesize bị monkeypatch 4 tham số (như test_e2e), tránh truyền kwarg thừa.
            if "synthesize" in self.__dict__:
                out.append(self.synthesize(text, ref_audio, ref_text, seed + idx))
            else:
                out.append(self.synthesize(text, ref_audio, ref_text, seed, voice=chosen_voice))
        return out

    def __del__(self) -> None:
        try:
            if getattr(self, "_vieneu", None) is not None:
                self._vieneu._kill_proc()
        except Exception:
            pass

    @staticmethod
    def prepare_reference(src_wav: str, dst_wav: str, max_seconds: float = 12.0) -> str:
        """Cắt lặng, chuẩn hóa âm lượng, giới hạn độ dài giọng mẫu."""
        samples, sr = read_wav(src_wav)
        samples = trim_silence(samples, sr, threshold_db=-45, lead_ms=50, tail_ms=120)
        if samples.size > sr * max_seconds:
            log(
                f"Giọng mẫu dài {samples.size / sr:.1f}s > {max_seconds}s; nên dùng mẫu 6-10s "
                "và sửa file .txt cho khớp.",
                "Cảnh báo",
            )
        samples = normalize_rms(samples, -20.0)
        write_wav(dst_wav, samples, sr)
        return dst_wav
