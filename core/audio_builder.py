"""Sinh giọng đọc cả chương: đa giọng theo speaker_id, cache theo nội dung+giọng, kiểm tra ASR, timeline cho lip-sync."""
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from core.asr_checker import ASRChecker, char_error_rate, repeated_words
from core.audio_utils import (
    apply_fade,
    duration_ms,
    normalize_rms,
    read_wav,
    resample,
    silence,
    trim_silence,
    write_wav,
)
from core.tts_engine import DEFAULT_NARRATOR_VOICE, TTSEngine
from core.utils import fingerprint, log, read_json, write_json
from core.vi_normalizer import speakable_length


class AudioBuilder:
    VERSION = 3

    def __init__(
        self,
        tts: TTSEngine,
        asr: ASRChecker,
        tts_cfg: Dict[str, Any],
        asr_cfg: Dict[str, Any],
        cache_dir: str,
        voice_resolver: Optional[Any] = None,
        ignore_terms: Optional[Iterable[str]] = None,
    ):
        self.tts = tts
        self.asr = asr
        self.cfg = tts_cfg or {}
        self.asr_cfg = asr_cfg or {}
        self.cache_dir = os.path.join(cache_dir, "tts")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.force = False  # True: bỏ qua cache chunk, sinh lại toàn bộ giọng
        self.voice_resolver = voice_resolver
        self.ignore_terms: List[str] = list(ignore_terms or ())

    def _params_fp(self, voice_fp: str) -> str:
        backend = getattr(self.tts, "backend", "omnivoice")
        omni_keys = ("model_id", "num_step", "guidance_scale", "speed", "t_shift", "denoise", "seed")
        vieneu_keys = (
            "backbone_repo",
            "mode",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "max_new_frames",
            "sample_rate",
            "level_db",
        )
        vcfg = self.cfg.get("vieneu") or {}
        params: Dict[str, Any] = {"backend": backend}
        for k in omni_keys:
            params[k] = self.cfg.get(k)
        if backend == "vieneu":
            params["vieneu"] = {k: vcfg.get(k, self.cfg.get(k)) for k in vieneu_keys}
        return fingerprint(self.VERSION, voice_fp, params)

    def _merged_ignore_terms(self, extra: Optional[Iterable[str]] = None) -> List[str]:
        terms: List[str] = []
        for src in (self.ignore_terms, getattr(self.asr, "ignore_terms", ()), extra or ()):
            for item in src:
                if item:
                    terms.append(str(item))
        return terms

    def _default_voice(self) -> str:
        return str(getattr(self.tts, "default_voice", DEFAULT_NARRATOR_VOICE) or DEFAULT_NARRATOR_VOICE)

    def _resolve_chunk_voice(
        self,
        chunk: Dict[str, Any],
        voice_resolver: Optional[Any] = None,
        registry: Optional[Any] = None,
    ) -> str:
        resolver = voice_resolver if voice_resolver is not None else self.voice_resolver
        default_voice = self._default_voice()
        # Chế độ single: TUYỆT ĐỐI chỉ dùng giọng narrator (Ngọc Huyền), bỏ qua mọi voice_id đã lưu hay chunk["voice"].
        if getattr(resolver, "mode", None) == "single":
            return str(getattr(resolver, "narrator_voice", None) or default_voice)
        if resolver is None and str(self.cfg.get("voice_mode") or "").strip().lower() == "single":
            return str(self.cfg.get("narrator_voice") or default_voice)
        if chunk.get("voice"):
            return str(chunk["voice"])
        speaker_id = chunk.get("speaker_id") or None
        kind = str(chunk.get("kind") or "narration").strip().lower()

        if resolver is None:
            return default_voice
        if hasattr(resolver, "voice_for_chunk"):
            return str(resolver.voice_for_chunk(chunk, registry) or default_voice)
        if isinstance(resolver, dict):
            if speaker_id and kind != "narration" and speaker_id in resolver and resolver[speaker_id]:
                return str(resolver[speaker_id])
            return str(resolver.get(None) or resolver.get("narrator") or default_voice)
        if callable(resolver):
            return str(resolver(chunk) or default_voice)
        return default_voice

    def _postprocess(self, samples: np.ndarray, sr: int) -> np.ndarray:
        out = trim_silence(
            samples,
            sr,
            threshold_db=float(self.cfg.get("trim_silence_db", -42)),
            lead_ms=int(self.cfg.get("lead_ms", 30)),
            tail_ms=int(self.cfg.get("tail_ms", 60)),
        )
        vcfg = self.cfg.get("vieneu") or {}
        level_db = vcfg.get("level_db", self.cfg.get("level_db"))
        if level_db is not None and out.size > 0:
            out = normalize_rms(out, float(level_db))
        return out

    def _evaluate(
        self,
        text: str,
        samples: np.ndarray,
        sr: int,
        hyp: Optional[str],
        ignore_terms: List[str],
    ) -> Dict[str, Any]:
        dur_s = samples.size / float(sr) if sr else 0.0
        cps = speakable_length(text) / dur_s if dur_s > 0 else 0.0
        result: Dict[str, Any] = {"duration_s": round(dur_s, 3), "cps": round(cps, 2), "cer": None, "asr": None}
        ok = dur_s > 0.25
        cps_min = float(self.asr_cfg.get("cps_min", 7))
        cps_max = float(self.asr_cfg.get("cps_max", 28))
        if speakable_length(text) >= 8 and not (cps_min <= cps <= cps_max):
            ok = False
        if hyp is not None:
            cer = char_error_rate(text, hyp, ignore=ignore_terms)
            result["cer"] = round(cer, 3)
            result["asr"] = hyp
            if cer > float(self.asr_cfg.get("max_cer", 0.15)):
                ok = False
            if repeated_words(hyp, text):
                result["repeated"] = True
                ok = False
        result["ok"] = ok
        return result

    def _check(
        self,
        text: str,
        samples: np.ndarray,
        sr: int,
        ignore_terms: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        hyp = self.asr.transcribe(samples, sr) if self.asr.enabled else None
        return self._evaluate(text, samples, sr, hyp, ignore_terms if ignore_terms is not None else self._merged_ignore_terms())

    def _score(self, check: Dict[str, Any]) -> float:
        cer = check.get("cer")
        return (0 if check.get("ok") else 10) + (cer if cer is not None else 0.5)

    def _chunk_cache_paths(self, params_fp: str, chunk_voice: str, tts_text: str) -> Tuple[str, str, str]:
        key = fingerprint(params_fp, chunk_voice, tts_text)
        wav_path = os.path.join(self.cache_dir, f"{key}.wav")
        meta_path = os.path.join(self.cache_dir, f"{key}.json")
        return key, wav_path, meta_path

    def _render_chunk(
        self,
        chunk: Dict[str, Any],
        chunk_voice: str,
        ref_audio: Optional[str],
        ref_text: Optional[str],
        params_fp: str,
        ignore_terms: List[str],
    ) -> Dict[str, Any]:
        _, wav_path, meta_path = self._chunk_cache_paths(params_fp, chunk_voice, chunk["tts"])
        meta = None if self.force else read_json(meta_path)
        if meta and os.path.exists(wav_path):
            return {"path": wav_path, **meta}

        attempts = max(1, int(self.asr_cfg.get("max_attempts", 3)))
        base_seed = int(self.cfg.get("seed", 1234))
        best = None
        last_error = None
        patched_synth = "synthesize" in getattr(self.tts, "__dict__", {})
        for attempt in range(attempts):
            seed = base_seed + attempt * 7919
            try:
                if patched_synth:
                    samples, sr = self.tts.synthesize(chunk["tts"], ref_audio, ref_text, seed)
                else:
                    samples, sr = self.tts.synthesize(chunk["tts"], ref_audio, ref_text, seed, voice=chunk_voice)
            except Exception as exc:
                last_error = exc
                log(f"Chunk {chunk['id']} lỗi lần {attempt + 1}: {exc}", "TTS")
                continue
            samples = self._postprocess(samples, sr)
            check = self._check(chunk["tts"], samples, sr, ignore_terms)
            check.update({"attempt": attempt + 1, "seed": seed})
            if best is None or self._score(check) < self._score(best[2]):
                best = (samples, sr, check)
            if check["ok"]:
                break
            log(
                f"Chunk {chunk['id']} chưa đạt (CER={check.get('cer')}, {check['cps']} ký tự/s), "
                f"sinh lại lần {attempt + 2}...",
                "TTS",
            )
        if best is None:
            raise RuntimeError(f"Không sinh được audio cho chunk {chunk['id']}: {last_error}")
        samples, sr, check = best
        write_wav(wav_path, samples, sr)
        meta = {k: v for k, v in check.items()}
        meta["text"] = chunk["tts"]
        meta["voice"] = chunk_voice
        meta["speaker_id"] = chunk.get("speaker_id") or None
        meta["kind"] = chunk.get("kind") or "narration"
        write_json(meta_path, meta)
        return {"path": wav_path, **meta}

    def _render_chunks_batched(
        self,
        chunks: List[Dict[str, Any]],
        chunk_voices: List[str],
        ref_audio: Optional[str],
        ref_text: Optional[str],
        params_fp: str,
        ignore_terms: List[str],
    ) -> List[Dict[str, Any]]:
        """Sinh hàng loạt theo lô cho VieNeu (worker gom theo giọng trên GPU) + kiểm tra ASR theo lô."""
        infos: List[Optional[Dict[str, Any]]] = [None] * len(chunks)
        todo: List[int] = []
        cache_targets: Dict[int, Tuple[str, str]] = {}
        key_owner: Dict[str, int] = {}
        dup_of: Dict[int, int] = {}

        for idx, (chunk, voice) in enumerate(zip(chunks, chunk_voices)):
            key, wav_path, meta_path = self._chunk_cache_paths(params_fp, voice, chunk["tts"])
            cache_targets[idx] = (wav_path, meta_path)
            meta = None if self.force else read_json(meta_path)
            if meta and os.path.exists(wav_path):
                infos[idx] = {"path": wav_path, **meta}
            elif key in key_owner:
                dup_of[idx] = key_owner[key]
            else:
                key_owner[key] = idx
                todo.append(idx)

        if not todo:
            return [info for info in infos if info is not None]

        attempts = max(1, int(self.asr_cfg.get("max_attempts", 3)))
        base_seed = int(self.cfg.get("seed", 1234))
        best: Dict[int, Tuple[np.ndarray, int, Dict[str, Any]]] = {}

        for attempt in range(attempts):
            if not todo:
                break
            seed = base_seed + attempt * 7919
            batch_texts = [chunks[i]["tts"] for i in todo]
            batch_voices = [chunk_voices[i] for i in todo]
            batch_audio = self.tts.synthesize_batch(
                batch_texts,
                voices=batch_voices,
                ref_audio=ref_audio,
                ref_text=ref_text,
                seed=seed,
            )
            processed: List[Tuple[np.ndarray, int]] = [
                (self._postprocess(samples, sr), sr) for samples, sr in batch_audio
            ]
            if self.asr.enabled:
                if hasattr(self.asr, "transcribe_batch"):
                    hyps = self.asr.transcribe_batch(processed)
                else:
                    hyps = [self.asr.transcribe(s, sr) for s, sr in processed]
            else:
                hyps = [None] * len(todo)

            next_todo: List[int] = []
            for idx, (samples, sr), hyp in zip(todo, processed, hyps):
                check = self._evaluate(chunks[idx]["tts"], samples, sr, hyp, ignore_terms)
                check.update({"attempt": attempt + 1, "seed": seed})
                if idx not in best or self._score(check) < self._score(best[idx][2]):
                    best[idx] = (samples, sr, check)
                if not check["ok"]:
                    next_todo.append(idx)
            if next_todo and attempt + 1 < attempts:
                log(f"  lượt {attempt + 2}: đọc lại {len(next_todo)} chunk nghi lỗi", "TTS")
            todo = next_todo

        for idx, (samples, sr, check) in best.items():
            wav_path, meta_path = cache_targets[idx]
            write_wav(wav_path, samples, sr)
            meta = {k: v for k, v in check.items()}
            meta["text"] = chunks[idx]["tts"]
            meta["voice"] = chunk_voices[idx]
            meta["speaker_id"] = chunks[idx].get("speaker_id") or None
            meta["kind"] = chunks[idx].get("kind") or "narration"
            write_json(meta_path, meta)
            infos[idx] = {"path": wav_path, **meta}

        for dup_idx, owner_idx in dup_of.items():
            infos[dup_idx] = dict(infos[owner_idx])  # type: ignore[arg-type]

        return [info for info in infos if info is not None]

    def build(
        self,
        chunks: List[Dict[str, Any]],
        ref_audio: Optional[str],
        ref_text: Optional[str],
        voice_fp: str,
        out_wav: str,
        timeline_path: str,
        voice_resolver: Optional[Any] = None,
        ignore_terms: Optional[Iterable[str]] = None,
        registry: Optional[Any] = None,
        silent_shots: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    ) -> Dict[str, Any]:
        """silent_shots ánh xạ số chunk đã phát sang các cặp (shot_index, thời lượng ms)."""
        chunk_voices = [self._resolve_chunk_voice(c, voice_resolver, registry) for c in chunks]
        params_fp = self._params_fp(voice_fp)
        audio_fp = fingerprint(
            params_fp,
            [
                (
                    c["tts"],
                    c["pause_after_ms"],
                    v,
                    c.get("speaker_id") or None,
                    c.get("kind") or "narration",
                )
                for c, v in zip(chunks, chunk_voices)
            ],
            self.cfg.get("fade_ms", 10),
        )
        if silent_shots:
            audio_fp = fingerprint(audio_fp, silent_shots)
        cached = read_json(timeline_path)
        if cached and cached.get("audio_fp") == audio_fp and os.path.exists(out_wav) and not self.force:
            log(f"Audio chương đã có ({cached['total_duration_sec']:.1f}s), dùng cache.", "TTS")
            return cached

        merged_ignore = self._merged_ignore_terms(ignore_terms)
        log(f"Sinh giọng đọc {len(chunks)} chunk...", "TTS")
        use_batch = (
            getattr(self.tts, "backend", "omnivoice") == "vieneu"
            and "synthesize" not in getattr(self.tts, "__dict__", {})
            and hasattr(self.tts, "synthesize_batch")
        )
        if use_batch:
            rendered = self._render_chunks_batched(chunks, chunk_voices, ref_audio, ref_text, params_fp, merged_ignore)
        else:
            rendered = []
            for index, (chunk, chunk_voice) in enumerate(zip(chunks, chunk_voices)):
                rendered.append(self._render_chunk(chunk, chunk_voice, ref_audio, ref_text, params_fp, merged_ignore))
                if (index + 1) % 20 == 0:
                    log(f"  {index + 1}/{len(chunks)} chunk", "TTS")

        target_sr = int(self.tts.sample_rate)
        pieces: List[np.ndarray] = []
        entries: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []
        cursor = 0
        sample_count = 0
        silent_windows = []

        def insert_silence(position: int) -> None:
            nonlocal cursor, sample_count
            windows = (silent_shots or {}).get(position)
            if not windows:
                return
            # Căn lên mốc ms kế tiếp để mẫu đầu của lời thoại sau không lọt vào shot im lặng.
            cursor = (sample_count * 1000 + target_sr - 1) // target_sr
            for shot_index, ms in windows:
                end = cursor + ms
                end_sample = round(end * target_sr / 1000)
                pieces.append(np.zeros(end_sample - sample_count, dtype=np.float32))
                sample_count = end_sample
                silent_windows.append({"shot_index": shot_index, "start_ms": cursor, "end_ms": end})
                cursor = end

        fade_ms = int(self.cfg.get("fade_ms", 10))
        for index, (chunk, chunk_voice, info) in enumerate(zip(chunks, chunk_voices, rendered)):
            samples, sr = read_wav(info["path"])
            if index == 0:
                target_sr = sr
            insert_silence(index)
            samples = apply_fade(resample(samples, sr, target_sr), target_sr, fade_ms)
            length = duration_ms(samples, target_sr)
            speaker_id = chunk.get("speaker_id") or None
            kind = chunk.get("kind") or "narration"
            entries.append(
                {
                    "id": chunk["id"],
                    "para": chunk.get("para", 0),
                    "display": chunk.get("display", chunk["tts"]),
                    "start_ms": cursor,
                    "end_ms": cursor + length,
                    "speaker_id": speaker_id,
                    "kind": kind,
                    "voice": chunk_voice,
                }
            )
            if not info.get("ok", True):
                warnings.append(
                    {
                        "id": chunk["id"],
                        "text": chunk.get("display", chunk["tts"]),
                        "speaker_id": speaker_id,
                        "kind": kind,
                        "voice": chunk_voice,
                        "cer": info.get("cer"),
                        "asr": info.get("asr"),
                    }
                )
            pieces.append(samples)
            pause = silence(int(chunk["pause_after_ms"]), target_sr)
            pieces.append(pause)
            sample_count += samples.size + pause.size
            if silent_shots:
                cursor = round(sample_count * 1000 / target_sr)
            else:
                cursor += length + duration_ms(pause, target_sr)

        insert_silence(len(chunks))
        full = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
        write_wav(out_wav, full, target_sr)
        timeline = {
            "audio_fp": audio_fp,
            "backend": getattr(self.tts, "backend", "omnivoice"),
            "sample_rate": target_sr,
            "total_duration_ms": duration_ms(full, target_sr),
            "total_duration_sec": full.size / float(target_sr),
            "chunks": entries,
            "warnings": warnings,
        }
        if silent_windows:
            timeline["silent_shots"] = silent_windows
        write_json(timeline_path, timeline)
        if warnings:
            log(f"{len(warnings)} chunk vẫn có dấu hiệu đọc sai sau khi thử lại (xem report).", "Cảnh báo")
        log(f"Audio chương: {timeline['total_duration_sec']:.1f}s", "TTS")
        return timeline
