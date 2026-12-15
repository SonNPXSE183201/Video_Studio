"""Unit tests cho Workstream B: VieNeu-TTS worker, voice casting, multi-voice AudioBuilder, ASR ignore terms."""
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from core.asr_checker import ASRChecker, char_error_rate, collect_ignore_terms, repeated_words
from core.audio_builder import AudioBuilder
from core.audio_utils import extract_speaker_track, read_wav, speaker_intervals
from core.character_registry import CharacterRegistry
from core.tts_engine import TTSEngine
from core.vieneu_worker import SAMPLE_RATE, VieNeuWorker
from core.voice_casting import NARRATOR_VOICE, VoiceCaster


class FakeVieneuSDK:
    """Giả lập gói vieneu==3.8.5 trong bộ nhớ cho unit test không cần GPU."""

    backend = "fake-pytorch"
    sample_rate = SAMPLE_RATE
    max_batch_size = 32

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.closed = False
        self.resolve_calls = []
        self.infer_calls = []
        self._presets = [
            ("Ngọc Huyền (Nữ miền Bắc)", "Ngọc Huyền"),
            ("Anh Khôi (Nam miền Bắc)", "Anh Khôi"),
            ("Trúc Ly (Nữ miền Bắc)", "Trúc Ly"),
            ("Thiền Tâm Đức (Nam miền Bắc)", "Thiền Tâm Đức"),
            ("Quỳnh Anh (Nữ miền Bắc)", "Quỳnh Anh"),
        ]

    def list_preset_voices(self):
        return list(self._presets)

    def resolve_voice_name(self, name):
        for _, vid in self._presets:
            if vid.casefold() == str(name).casefold():
                return vid
        return None

    def _resolve_ref(self, voice_name, ref_audio, denoise, use_codes):
        self.resolve_calls.append(voice_name)
        return f"emb:{voice_name}", f"codes:{voice_name}"

    def _infer_chunks(self, texts, speaker_emb, ref_codes, has_codes, max_batch, sampling):
        self.infer_calls.append({"texts": list(texts), "emb": speaker_emb, "sampling": dict(sampling)})
        voice_tag = str(speaker_emb).split(":", 1)[-1]
        freq = 220.0 + (sum(ord(c) for c in voice_tag) % 200)
        wavs = []
        for text in texts:
            sec = max(0.35, len(text) / 16.0)
            t = np.linspace(0.0, sec, int(self.sample_rate * sec), endpoint=False)
            wavs.append((0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32))
        return wavs

    def close(self):
        self.closed = True


class ContractRegistryMock:
    """Mock cài đúng interface CharacterRegistry trong CONTRACT.md (Workstream A)."""

    def __init__(self, records):
        self.characters = {}
        self._meta = {}
        self.set_voice_calls = []
        for cid, info in records.items():
            self.characters[cid] = {
                "ten_chuan": info.get("name", cid),
                "gioi_tinh": info.get("gender", "unknown"),
                "vai_tro": info.get("role", "minor"),
                "first_seen_chapter": info.get("first_seen", 1),
                "mentions": info.get("mentions", 1),
            }
            self._meta[cid] = dict(info)

    def get_voice(self, char_id):
        return self._meta.get(char_id, {}).get("voice")

    def set_voice(self, char_id, voice_id):
        self.set_voice_calls.append((char_id, voice_id))
        self._meta.setdefault(char_id, {})["voice"] = voice_id

    def get_gender(self, char_id):
        return self._meta.get(char_id, {}).get("gender", "unknown")

    def get_age_group(self, char_id):
        return self._meta.get(char_id, {}).get("age_group", "unknown")

    def get_role(self, char_id):
        return self._meta.get(char_id, {}).get("role", "minor")


def _write_fake_worker_script(directory: str) -> str:
    """Tạo script worker Python nhẹ chạy qua subprocess.Popen để test giao tiếp JSON thật."""
    script_path = os.path.join(directory, "fake_vieneu_worker.py")
    code = textwrap.dedent(
        """\
        import json, os, sys, wave
        import numpy as np

        protocol_out = sys.stdout
        sys.stdout = sys.stderr

        VOICES = [
            {"id": "Ngọc Huyền", "label": "Ngọc Huyền (Nữ miền Bắc)", "gender": "female", "region": "north"},
            {"id": "Anh Khôi", "label": "Anh Khôi (Nam miền Bắc)", "gender": "male", "region": "north"},
            {"id": "Trúc Ly", "label": "Trúc Ly (Nữ miền Bắc)", "gender": "female", "region": "north"},
            {"id": "Thiền Tâm Đức", "label": "Thiền Tâm Đức (Nam miền Bắc)", "gender": "male", "region": "north"},
        ]
        SR = 48000
        loaded = False
        load_count = 0
        batch_count = 0

        def write_tone(path, voice, text):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            # Tần số khác nhau theo từng giọng để test phân biệt track audio thật
            freq_map = {"Ngọc Huyền": 220.0, "Anh Khôi": 330.0, "Trúc Ly": 440.0, "Thiền Tâm Đức": 165.0}
            freq = freq_map.get(voice, 280.0)
            sec = max(0.35, len(text) / 16.0)
            t = np.linspace(0.0, sec, int(SR * sec), endpoint=False)
            sig = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            pcm = (sig * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as h:
                h.setnchannels(1)
                h.setsampwidth(2)
                h.setframerate(SR)
                h.writeframes(pcm.tobytes())

        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            # Cố ý in log ra stdout (đã chuyển sang stderr) để kiểm chứng không hỏng JSON
            print(f"[fake-worker] cmd={cmd}")
            if cmd == "ping":
                resp = {"ok": True, "pong": True, "loaded": loaded, "load_count": load_count, "batch_count": batch_count}
            elif cmd == "load":
                if not loaded:
                    loaded = True
                    load_count += 1
                resp = {"ok": True, "backend": "fake-cuda", "sample_rate": SR, "elapsed_sec": 0.01, "load_count": load_count}
            elif cmd == "list_voices":
                resp = {"ok": True, "voices": VOICES}
            elif cmd == "synthesize_batch":
                if not loaded:
                    loaded = True
                    load_count += 1
                batch_count += 1
                items = req.get("items") or []
                for it in items:
                    write_tone(it["out_path"], it["voice"], it["text"])
                resp = {"ok": True, "sample_rate": SR, "count": len(items), "elapsed_sec": 0.02}
            elif cmd == "unload":
                loaded = False
                resp = {"ok": True, "unloaded": True}
            elif cmd == "quit":
                loaded = False
                protocol_out.write(json.dumps({"ok": True, "bye": True}) + "\\n")
                protocol_out.flush()
                break
            else:
                resp = {"ok": False, "error": f"unknown cmd {cmd}"}
            protocol_out.write(json.dumps(resp, ensure_ascii=False) + "\\n")
            protocol_out.flush()
        """
    )
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write(code)
    return script_path


class VieNeuWorkerTests(unittest.TestCase):
    def test_worker_lifecycle_load_once_batch_and_unload(self):
        created = []

        def factory(**kwargs):
            inst = FakeVieneuSDK(**kwargs)
            created.append(inst)
            return inst

        worker = VieNeuWorker(factory=factory)

        # Load lần 1 -> tạo SDK; load lần 2 cùng cấu hình -> dùng lại, không nạp lại
        r1, _ = worker.handle_request({"cmd": "load", "mode": "v3turbo", "backend": "auto", "batch_size": 16})
        r2, _ = worker.handle_request({"cmd": "load", "mode": "v3turbo", "backend": "auto", "batch_size": 16})
        self.assertTrue(r1["ok"])
        self.assertFalse(r1["already_loaded"])
        self.assertTrue(r2["already_loaded"])
        self.assertEqual(1, len(created))
        self.assertEqual(48000, r1["sample_rate"])

        # list_voices trả đúng preset thật
        rv, _ = worker.handle_request({"cmd": "list_voices"})
        self.assertTrue(rv["ok"])
        ids = [v["id"] for v in rv["voices"]]
        self.assertIn("Ngọc Huyền", ids)
        self.assertIn("Anh Khôi", ids)

        # synthesize_batch gom theo giọng và cache ref
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "a.wav")
            p2 = os.path.join(tmp, "b.wav")
            p3 = os.path.join(tmp, "c.wav")
            rs, _ = worker.handle_request({
                "cmd": "synthesize_batch",
                "items": [
                    {"text": "Xin chào đạo hữu.", "voice": "Ngọc Huyền", "out_path": p1},
                    {"text": "Ngươi là ai?", "voice": "Anh Khôi", "out_path": p2},
                    {"text": "Trời hôm nay đẹp.", "voice": "Ngọc Huyền", "out_path": p3},
                ],
                "seed": 1234,
            })
            self.assertTrue(rs["ok"])
            self.assertEqual(3, rs["count"])
            for p in (p1, p2, p3):
                data, sr = read_wav(p)
                self.assertEqual(48000, sr)
                self.assertGreater(data.size, 0)
            # 2 nhóm giọng -> đúng 2 lần _resolve_ref và 2 lần _infer_chunks
            self.assertEqual(2, len(created[0].resolve_calls))
            self.assertEqual(2, len(created[0].infer_calls))

        # unload giải phóng SDK và cho phép nạp lại khi cần
        ru, quit_flag = worker.handle_request({"cmd": "unload"})
        self.assertTrue(ru["ok"])
        self.assertFalse(quit_flag)
        self.assertTrue(created[0].closed)
        self.assertIsNone(worker.tts)

    def test_worker_json_serve_loop_handles_errors_without_crashing(self):
        worker = VieNeuWorker(factory=lambda **kw: FakeVieneuSDK(**kw))
        stdin = io.StringIO(
            json.dumps({"cmd": "ping"}) + "\n"
            + json.dumps({"cmd": "unknown_cmd"}) + "\n"
            + json.dumps({"cmd": "quit"}) + "\n"
        )
        stdout = io.StringIO()
        code = worker.serve(stdin, stdout)
        self.assertEqual(0, code)
        lines = [json.loads(l) for l in stdout.getvalue().strip().splitlines()]
        self.assertEqual(3, len(lines))
        self.assertTrue(lines[0]["ok"] and lines[0]["pong"])
        self.assertFalse(lines[1]["ok"])
        self.assertTrue(lines[2]["ok"] and lines[2]["bye"])


class TTSEngineBackendTests(unittest.TestCase):
    def test_vieneu_backend_via_subprocess_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = _write_fake_worker_script(tmp)
            engine = TTSEngine({
                "backend": "vieneu",
                "vieneu": {
                    "worker_python": sys.executable,
                    "worker_script": script,
                    "batch_size": 8,
                },
            })
            self.assertEqual("vieneu", engine.backend)
            self.assertEqual(48000, engine.sample_rate)

            voices = engine.list_voices()
            self.assertIn("Ngọc Huyền", [v["id"] for v in voices])
            self.assertIn("Anh Khôi", [v["id"] for v in voices])

            # Nạp 1 lần rồi sinh batch nhiều giọng
            engine.load()
            engine.load()
            batch = engine.synthesize_batch(
                ["Chương một bắt đầu.", "Lâm Phong rút kiếm."],
                voices=["Ngọc Huyền", "Anh Khôi"],
                seed=42,
            )
            self.assertEqual(2, len(batch))
            for samples, sr in batch:
                self.assertEqual(48000, sr)
                self.assertGreater(samples.size, 0)

            # Unload model nhưng giữ worker sống, sau đó dừng hẳn worker
            engine.unload(stop_worker=False)
            self.assertFalse(engine._vieneu.loaded)
            self.assertTrue(engine._vieneu._is_alive())

            # Gọi synthesize đơn lẻ tự nạp lại trên demand
            single_wav, single_sr = engine.synthesize("Xin chào.", voice="Trúc Ly", seed=99)
            self.assertEqual(48000, single_sr)
            self.assertGreater(single_wav.size, 0)

            engine.unload(stop_worker=True)
            self.assertIsNone(engine._vieneu.proc)

    def test_omnivoice_fallback_default(self):
        engine = TTSEngine({"model_id": "k2-fsa/OmniVoice", "sample_rate": 24000})
        self.assertEqual("omnivoice", engine.backend)
        self.assertEqual(24000, engine.sample_rate)
        self.assertEqual([], engine.list_voices())


class VoiceCastingTests(unittest.TestCase):
    PRESETS = [
        {"id": "Ngọc Huyền", "label": "Ngọc Huyền (Nữ miền Bắc)", "gender": "female", "region": "north"},
        {"id": "Trúc Ly", "label": "Trúc Ly (Nữ miền Bắc)", "gender": "female", "region": "north"},
        {"id": "Quỳnh Anh", "label": "Quỳnh Anh (Nữ miền Bắc)", "gender": "female", "region": "north"},
        {"id": "Anh Khôi", "label": "Anh Khôi (Nam miền Bắc)", "gender": "male", "region": "north"},
        {"id": "Hải Đăng", "label": "Hải Đăng (Nam miền Bắc)", "gender": "male", "region": "north"},
        {"id": "Thiền Tâm Đức", "label": "Thiền Tâm Đức (Nam miền Bắc)", "gender": "male", "region": "north"},
    ]

    def test_single_mode_always_uses_ngoc_huyen(self):
        reg = ContractRegistryMock({
            "lamphong": {"gender": "male", "age_group": "young", "role": "main"},
            "tothanhtuyet": {"gender": "female", "age_group": "young", "role": "support"},
        })
        caster = VoiceCaster(self.PRESETS, mode="single")
        self.assertEqual(NARRATOR_VOICE, caster.narrator_voice)
        self.assertEqual(NARRATOR_VOICE, caster.cast_character("lamphong", reg))
        self.assertEqual(NARRATOR_VOICE, caster.voice_for_chunk({"speaker_id": "lamphong", "kind": "dialogue"}, reg))
        self.assertEqual([], reg.set_voice_calls)

    def test_per_character_casting_by_gender_age_role_and_locks_in_registry(self):
        reg = ContractRegistryMock({
            "lamphong": {"gender": "male", "age_group": "young", "role": "main", "first_seen": 1},
            "thanhvanlaoto": {"gender": "male", "age_group": "elder", "role": "support", "first_seen": 2},
            "tothanhtuyet": {"gender": "female", "age_group": "young", "role": "main", "first_seen": 1},
            "thaihaolao": {"gender": "female", "age_group": "elder", "role": "support", "first_seen": 3},
            "linhcanh": {"gender": "male", "age_group": "adult", "role": "minor", "first_seen": 1},
        })
        caster = VoiceCaster(self.PRESETS, mode="per_character")
        mapping = caster.cast_characters(list(reg.characters.keys()), reg)

        self.assertEqual("Anh Khôi", mapping["lamphong"])
        self.assertEqual("Thiền Tâm Đức", mapping["thanhvanlaoto"])
        self.assertEqual("Trúc Ly", mapping["tothanhtuyet"])
        self.assertEqual("Quỳnh Anh", mapping["thaihaolao"])
        # Nhân vật minor dùng narrator và KHÔNG bị gọi set_voice
        self.assertEqual(NARRATOR_VOICE, mapping["linhcanh"])
        self.assertIsNone(reg.get_voice("linhcanh"))

        # Kiểm tra đã khóa qua registry.set_voice và không ai được cấp Ngọc Huyền
        for cid in ("lamphong", "thanhvanlaoto", "tothanhtuyet", "thaihaolao"):
            locked = reg.get_voice(cid)
            self.assertEqual(mapping[cid], locked)
            self.assertNotEqual(NARRATOR_VOICE, locked)

        # Gọi lại lần sau giữ nguyên giọng đã khóa
        calls_before = len(reg.set_voice_calls)
        self.assertEqual("Anh Khôi", caster.cast_character("lamphong", reg))
        self.assertEqual(calls_before, len(reg.set_voice_calls))

        # Chunk narration luôn về Ngọc Huyền dù có speaker_id; chunk dialogue dùng giọng nhân vật
        self.assertEqual(NARRATOR_VOICE, caster.voice_for_chunk({"speaker_id": None, "kind": "narration"}, reg))
        self.assertEqual(NARRATOR_VOICE, caster.voice_for_chunk({"speaker_id": "lamphong", "kind": "narration"}, reg))
        self.assertEqual("Anh Khôi", caster.voice_for_chunk({"speaker_id": "lamphong", "kind": "dialogue"}, reg))
        self.assertEqual(NARRATOR_VOICE, caster.voice_for_chunk({"speaker_id": "linhcanh", "kind": "dialogue"}, reg))

    def test_ngoc_huyen_never_given_to_character_and_never_invents_names(self):
        # Danh sách chỉ có Ngọc Huyền + 1 giọng nam tùy biến (không có trong bảng gợi ý)
        restricted = [
            {"id": "Ngọc Huyền", "gender": "female"},
            {"id": "GiongNamThucTe", "gender": "male"},
        ]
        reg = ContractRegistryMock({
            "nu_chinh": {"gender": "female", "age_group": "young", "role": "main"},
            "nam_chinh": {"gender": "male", "age_group": "young", "role": "main"},
        })
        # Thử ép override thành Ngọc Huyền hoặc tên giọng bịa -> đều bị từ chối
        caster = VoiceCaster(
            restricted,
            mode="per_character",
            overrides={"nu_chinh": "Ngọc Huyền", "nam_chinh": "GiongBiaKhongTonTai"},
        )
        v_nam = caster.cast_character("nam_chinh", reg)
        v_nu = caster.cast_character("nu_chinh", reg)
        self.assertEqual("GiongNamThucTe", v_nam)
        self.assertEqual("GiongNamThucTe", v_nu)  # không bao giờ lấy Ngọc Huyền và không bịa tên mới
        self.assertNotEqual(NARRATOR_VOICE, reg.get_voice("nu_chinh"))
        self.assertNotEqual("GiongBiaKhongTonTai", reg.get_voice("nam_chinh"))

    def test_only_narrator_preset_available_never_calls_set_voice(self):
        reg = ContractRegistryMock({"hero": {"gender": "male", "age_group": "young", "role": "main"}})
        caster = VoiceCaster(["Ngọc Huyền"], mode="per_character")
        self.assertEqual(NARRATOR_VOICE, caster.cast_character("hero", reg))
        self.assertEqual([], reg.set_voice_calls)

    def test_real_character_registry_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "characters.json")
            reg = CharacterRegistry(path)
            cid = reg.upsert_from_analysis(
                {"canonical_name": "Lâm Phong", "gender": "male", "role": "main", "age_en": "young man"}, 1
            )
            caster = VoiceCaster(self.PRESETS, mode="per_character")
            voice = caster.cast_character(cid, reg)
            self.assertEqual("Anh Khôi", voice)
            if hasattr(reg, "get_voice"):
                self.assertEqual("Anh Khôi", reg.get_voice(cid))
            else:
                self.assertEqual("Anh Khôi", reg.characters[cid].get("voice_id") or reg.characters[cid].get("voice"))
            reg.save()
            reg2 = CharacterRegistry(path)
            if hasattr(reg2, "get_voice"):
                self.assertEqual("Anh Khôi", reg2.get_voice(cid))


class ASRIgnoreTermsTests(unittest.TestCase):
    def test_glossary_and_proper_names_ignored_in_cer(self):
        ignore = ["Tằng Đầu Thị", "Kế Duyên", "Lâm Phong", "Thanh Vân Kiếm", "vi ai pi", "VIP"]
        # ASR viết sai dấu tên Hán-Việt nhưng phần chữ thường đọc đúng -> CER phải = 0
        cer_ok = char_error_rate(
            "Lâm Phong cầm Thanh Vân Kiếm đến Tằng Đầu Thị gặp Kế Duyên.",
            "lâm phông cầm thanh vân kiếm đến tầng đầu thị gặp kẻ duyên",
            ignore=ignore,
        )
        self.assertEqual(0.0, cer_ok)

        # Từ thường bị đọc sai thật -> CER vẫn cao để kích hoạt retry
        cer_bad = char_error_rate(
            "Lâm Phong bước vào đại điện rất trang nghiêm.",
            "lâm phông chạy ra ngoài đường quá ồn ào",
            ignore=ignore,
        )
        self.assertGreater(cer_bad, 0.35)

        # Câu chỉ gồm tên riêng: ASR nghe thấy tiếng -> 0.0; ASR câm -> 1.0
        self.assertEqual(0.0, char_error_rate("Tằng Đầu Thị!", "tầng đầu thị", ignore=ignore))
        self.assertEqual(1.0, char_error_rate("Tằng Đầu Thị!", "", ignore=ignore))

    def test_collect_ignore_terms_from_bible_and_glossary(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = CharacterRegistry(os.path.join(tmp, "characters.json"))
            reg.upsert_from_analysis(
                {"canonical_name": "Kế Duyên", "aliases": ["Kế tiên sinh", "người thanh niên"], "gender": "male"}, 1
            )
            names_txt = os.path.join(tmp, "names.txt")
            with open(names_txt, "w", encoding="utf-8") as h:
                h.write("# comment\nTằng Đầu Thị\n")
            terms = collect_ignore_terms(
                glossary={"_huong_dan": "bỏ qua", "VIP": "vi ai pi", "Lv": "cấp"},
                characters=reg,
                locations={"loc1": {"name": "Thanh Vân Tông", "aliases": ["Thanh Vân"]}},
                props={"p1": {"name_vi": "Thanh Vân Kiếm"}},
                names_file=names_txt,
            )
            self.assertIn("VIP", terms)
            self.assertIn("vi ai pi", terms)
            self.assertIn("Kế Duyên", terms)
            self.assertIn("Kế tiên sinh", terms)
            self.assertNotIn("người thanh niên", terms)  # alias chữ thường không đưa vào
            self.assertIn("Thanh Vân Tông", terms)
            self.assertIn("Thanh Vân Kiếm", terms)
            self.assertIn("Tằng Đầu Thị", terms)
            self.assertNotIn("_huong_dan", terms)

    def test_repeated_words_detection(self):
        self.assertTrue(repeated_words("hắn bước bước bước vào cửa", "hắn bước vào cửa"))
        self.assertFalse(repeated_words("hắn bước vào cửa", "hắn bước vào cửa"))
        # Lặp có sẵn trong văn bản gốc thì không báo lỗi
        self.assertFalse(repeated_words("rất lâu rất lâu rồi", "rất lâu rất lâu rồi"))


class MultiVoiceAudioBuilderTests(unittest.TestCase):
    def test_multivoice_synthesis_cache_keys_timeline_and_speaker_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = _write_fake_worker_script(tmp)
            tts = TTSEngine({
                "backend": "vieneu",
                "vieneu": {"worker_python": sys.executable, "worker_script": script},
            })
            self.addCleanup(tts.unload, True)

            class FakeBatchASR:
                enabled = True
                ignore_terms = []

                def __init__(self, expected_map):
                    self.expected_map = expected_map
                    self.calls = 0

                def transcribe_batch(self, items):
                    self.calls += 1
                    # Trả về hypothesis với tên riêng bị ASR đổi dấu để kiểm chứng ignore_terms
                    return [self.expected_map[i] for i in range(len(items))]

                def transcribe(self, samples, sr):
                    return ""

            reg = ContractRegistryMock({
                "lamphong": {"gender": "male", "age_group": "young", "role": "main"},
                "tothanhtuyet": {"gender": "female", "age_group": "young", "role": "support"},
                "linhcanh": {"gender": "male", "age_group": "adult", "role": "minor"},
            })
            caster = VoiceCaster(tts.list_voices(), mode="per_character")
            chunks = [
                {"id": 0, "para": 0, "display": "Lâm Phong đứng trên đỉnh núi.", "tts": "Lâm Phong đứng trên đỉnh núi.", "pause_after_ms": 200},
                {"id": 1, "para": 1, "display": "Ngươi đến rồi sao?", "tts": "Ngươi đến rồi sao?", "pause_after_ms": 200, "speaker_id": "lamphong", "kind": "dialogue"},
                {"id": 2, "para": 2, "display": "Ngươi đến rồi sao?", "tts": "Ngươi đến rồi sao?", "pause_after_ms": 200, "speaker_id": "tothanhtuyet", "kind": "dialogue"},
                {"id": 3, "para": 3, "display": "Báo cáo chưởng môn!", "tts": "Báo cáo chưởng môn!", "pause_after_ms": 200, "speaker_id": "linhcanh", "kind": "dialogue"},
            ]
            caster.cast_for_chunks(chunks, reg)

            # Chunk 0: ASR nghe sai dấu tên "Lâm Phong" -> "lam phông", nhưng có trong ignore_terms nên KHÔNG retry
            asr = FakeBatchASR({
                0: "lam phông đứng trên đỉnh núi",
                1: "ngươi đến rồi sao",
                2: "ngươi đến rồi sao",
                3: "báo cáo chưởng môn",
            })
            builder = AudioBuilder(tts, asr, {"backend": "vieneu", "seed": 1234}, {"enabled": True, "max_cer": 0.12, "max_attempts": 3}, tmp)
            out_wav = os.path.join(tmp, "chapter.wav")
            tl_path = os.path.join(tmp, "timeline.json")

            timeline = builder.build(
                chunks,
                ref_audio=None,
                ref_text=None,
                voice_fp="vieneu-test",
                out_wav=out_wav,
                timeline_path=tl_path,
                voice_resolver=caster,
                ignore_terms=["Lâm Phong"],
                registry=reg,
            )

            self.assertEqual("vieneu", timeline["backend"])
            self.assertEqual(48000, timeline["sample_rate"])
            self.assertEqual([], timeline["warnings"])
            self.assertEqual(1, asr.calls)  # Không bị retry sai vì tên riêng "Lâm Phong" đã bị bỏ qua

            entries = timeline["chunks"]
            self.assertEqual(4, len(entries))
            # Kiểm tra speaker_id, kind và voice trong timeline
            self.assertIsNone(entries[0]["speaker_id"])
            self.assertEqual("narration", entries[0]["kind"])
            self.assertEqual("Ngọc Huyền", entries[0]["voice"])

            self.assertEqual("lamphong", entries[1]["speaker_id"])
            self.assertEqual("dialogue", entries[1]["kind"])
            self.assertEqual("Anh Khôi", entries[1]["voice"])

            self.assertEqual("tothanhtuyet", entries[2]["speaker_id"])
            self.assertEqual("dialogue", entries[2]["kind"])
            self.assertEqual("Trúc Ly", entries[2]["voice"])

            self.assertEqual("linhcanh", entries[3]["speaker_id"])
            self.assertEqual("dialogue", entries[3]["kind"])
            self.assertEqual("Ngọc Huyền", entries[3]["voice"])

            # Chunk 1 và Chunk 2 cùng văn bản nhưng khác giọng -> phải có 2 file cache riêng biệt!
            cached_wavs = [f for f in os.listdir(builder.cache_dir) if f.endswith(".wav")]
            self.assertEqual(4, len(cached_wavs))

            # Chạy lại cùng cấu hình -> dùng cache hoàn toàn, không gọi ASR thêm lần nào
            asr_calls_before = asr.calls
            timeline2 = builder.build(
                chunks, None, None, "vieneu-test", out_wav, tl_path,
                voice_resolver=caster, ignore_terms=["Lâm Phong"], registry=reg,
            )
            self.assertEqual(asr_calls_before, asr.calls)
            self.assertEqual(timeline["audio_fp"], timeline2["audio_fp"])

            # Tách track chỉ của lamphong cho lip-sync S2V
            intervals = speaker_intervals(timeline, "lamphong", kinds=("dialogue",))
            self.assertEqual([(entries[1]["start_ms"], entries[1]["end_ms"])], intervals)

            lp_wav = os.path.join(tmp, "speech_lamphong.wav")
            extract_speaker_track(out_wav, timeline, "lamphong", lp_wav, kinds=("dialogue",), pad_ms=0, target_sr=16000)
            lp_data, lp_sr = read_wav(lp_wav)
            self.assertEqual(16000, lp_sr)
            # Khoảng của chunk 0 (narrator) và chunk 2 (tothanhtuyet) phải bị tắt tiếng
            c0_mid = int(((entries[0]["start_ms"] + entries[0]["end_ms"]) / 2.0) * lp_sr / 1000)
            c1_mid = int(((entries[1]["start_ms"] + entries[1]["end_ms"]) / 2.0) * lp_sr / 1000)
            c2_mid = int(((entries[2]["start_ms"] + entries[2]["end_ms"]) / 2.0) * lp_sr / 1000)
            self.assertLess(float(np.max(np.abs(lp_data[max(0, c0_mid - 100):c0_mid + 100]))), 1e-4)
            self.assertGreater(float(np.max(np.abs(lp_data[max(0, c1_mid - 100):c1_mid + 100]))), 0.05)
            self.assertLess(float(np.max(np.abs(lp_data[max(0, c2_mid - 100):c2_mid + 100]))), 1e-4)

            # Đổi sang chế độ single -> audio_fp đổi và dùng Ngọc Huyền cho mọi chunk
            caster_single = VoiceCaster(tts.list_voices(), mode="single")
            timeline_single = builder.build(
                chunks, None, None, "vieneu-test", out_wav, tl_path,
                voice_resolver=caster_single, ignore_terms=["Lâm Phong"], registry=reg,
            )
            self.assertNotEqual(timeline["audio_fp"], timeline_single["audio_fp"])
            self.assertTrue(all(e["voice"] == NARRATOR_VOICE for e in timeline_single["chunks"]))


class SetupVieneuScriptTests(unittest.TestCase):
    def test_setup_script_pins_and_lf_endings(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "pod", "setup_vieneu.sh")
        self.assertTrue(os.path.isfile(path))
        raw = open(path, "rb").read()
        self.assertNotIn(b"\r\n", raw, "setup_vieneu.sh phải dùng LF để chạy trên Linux")
        text = raw.decode("utf-8")
        self.assertIn("/opt/vieneu-venv", text)
        self.assertIn('TORCH_VER="2.8.0"', text)
        self.assertIn('TORCHAUDIO_VER="2.8.0"', text)
        self.assertIn('VIENEU_VER="3.8.5"', text)
        self.assertIn('TRANSFORMERS_VER="4.57.6"', text)
        self.assertIn("pnnbao-ump/VieNeu-TTS-v3-Turbo", text)
        self.assertIn("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", text)


if __name__ == "__main__":
    unittest.main()
