"""Đạo diễn dựa trên screenplay, không cần model hay dự án thật."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core.adaptation import adapt_output_path
from core.audio_utils import read_wav
from core.character_registry import CharacterRegistry
from core.director_batch import run_director_batch
from core.director_script import convert_director_script, extract_director_state, validate_director_script
from core.location_registry import LocationRegistry
from core.pipeline import Studio
from core.project import Project
from core.utils import read_json, set_log_file, write_json, write_yaml
from tests.test_adaptation_pack import BEATS, RAW, SCREENPLAY
from tests.test_integration import BatchFakeTTS

ROOT = Path(__file__).resolve().parents[1]


def _shot(ids, kind, speaker, framing, visible=True):
    return {
        "line_ids": ids, "kind": kind, "speaker_id": speaker, "shot_type": framing,
        "visible_character_ids": ["lam"] if visible else [],
        "action_start_en": "lantern tilts", "action_end_en": "wick goes dark",
        "camera_motion_en": "slow pan", "visual_en": "golden sparks",
        "motion_prompt_en": "sparks drift away", "lipsync": kind == "dialogue",
        "positions_en": "center", "eyeline_en": "down", "expression_en": "worried",
    }


@pytest.fixture
def case(tmp_path):
    p = Project(str(tmp_path), "p3")
    p.create("P3")
    path = Path(p.chapters_dir) / "Chuong_0001.txt"
    path.write_text(RAW, encoding="utf-8")
    write_json(p.characters_path, {"lam": {"ten_chuan": "Lam", "role": "main"}})
    write_json(p.locations_path, {"tram": {"name": "Trạm đá"}})
    sp = deepcopy(SCREENPLAY)
    shots = [
        _shot(["l0", "l1"], "narration", "narrator", "wide_shot", False),
        _shot(["l2"], "action", "narrator", "medium_shot"),
        _shot(["l3"], "dialogue", "lam", "close_up"),
        _shot(["l4"], "inner_thought", "lam", "profile"),
        _shot(["l5"], "system_voice", "system", "insert", False),
    ]
    script = {
        "schema_version": 3, "chapter": 1, "title": "Trạm", "summary_vi": "Đèn tắt.",
        "characters_present": ["lam"], "location_ids": ["tram"], "outfit_by_character": {"lam": "blue robe"},
        "scenes": [
            {"scene_index": 1, "location_id": "tram", "location_state_en": "night", "shots": shots[:2]},
            {"scene_index": 2, "shots": shots[2:]},
        ],
    }
    write_json(str(adapt_output_path(p, 1, "beats")), BEATS)
    write_json(str(adapt_output_path(p, 1, "screenplay")), sp)
    write_json(p.director_script_path(1), script)
    cfg = {"paths": {"projects_dir": str(tmp_path)}, "director": {"source_mode": "adapted", "external_required": False},
           "tts": {"backend": "vieneu"}, "asr": {"enabled": False}, "upload": {"enabled": False}}
    return SimpleNamespace(p=p, path=path, cfg=cfg, sp=sp, script=script, shots=shots,
                           chars=CharacterRegistry(p.characters_path), locs=LocationRegistry(p.locations_path))


def _validate(c):
    return validate_director_script(c.script, [RAW], 1, c.chars, c.locs, screenplay=c.sp)


def test_v3_conversion_and_state(case):
    c = case
    result = _validate(c)
    assert result.ok, result.errors
    assert result.stats["shots"] == 5
    scenes, chunks = convert_director_script(c.script, [RAW], 1, c.chars, c.locs, screenplay=c.sp,
                                             tts_cfg={"max_chars": 8})
    silent = scenes[0]["shots"][1]
    assert silent["chunk_ids"] == silent["audio_chunks"] == []
    assert silent["estimated_sec"] == 3
    assert [x["id"] for x in chunks] == list(range(len(chunks)))
    assert [x["line_id"] for x in chunks if x["kind"] == "dialogue"] == ["l3", "l3"]
    assert {x["speaker_id"] for x in chunks if x["kind"] == "dialogue"} == {"lam"}
    assert chunks[-1]["kind"] == "system_voice" and chunks[-1]["speaker_id"] == "system"
    assert all("l2" != x["line_id"] for x in chunks)
    state = extract_director_state(c.script, 1, c.chars, c.locs)
    assert state["last_location"]["location_id"] == "tram"
    assert state["last_action_end_en"] == "wick goes dark"


@pytest.mark.parametrize("index, field, value, error", [
    (0, "line_ids", ["l0"], "Thiếu dòng"),
    (2, "line_ids", ["l2", "l3"], "trùng"),
    (0, "line_ids", ["l1", "l0"], "sai thứ tự"),
    (0, "line_ids", ["l0", "x", "l1"], "không tồn tại"),
    (0, "line_ids", [], "không rỗng"),
    (2, "speaker_id", "narrator", "speaker_id"),
    (2, "kind", "inner_thought", "kind"),
    (1, "duration_sec", -1, "duration_sec"),
    (1, "visible_character_ids", [], "Tỷ lệ shot không người"),
    (2, "visible_character_ids", [], "hiển thị người nói"),
    (1, "visual_en", 7, "visual_en"),
])
def test_reject_invalid_shots(case, index, field, value, error):
    case.shots[index][field] = value
    result = _validate(case)
    assert not result.ok and error in "\n".join(result.errors)


def test_action_with_speech(case):
    c = case
    c.script["scenes"][0]["shots"].pop()
    c.shots[2]["line_ids"] = ["l2", "l3"]
    assert _validate(c).ok
    scenes, chunks = convert_director_script(c.script, [], 1, c.chars, c.locs, screenplay=c.sp)
    assert scenes[1]["shots"][0]["chunk_ids"] == [2]
    assert chunks[2]["display"] == "Đèn tắt rồi!" and chunks[2]["speaker_id"] == "lam"
    assert "giơ đèn" not in str(chunks)


def test_silent_shot_override_and_cross_scene_order(case):
    c = case
    c.shots[1].pop("speaker_id")
    c.shots[1]["duration_sec"] = 2.75
    assert _validate(c).ok
    scenes, _ = convert_director_script(c.script, [], 1, c.chars, c.locs, screenplay=c.sp)
    assert scenes[0]["shots"][1]["estimated_sec"] == 2.75
    c.script["scenes"][1]["shots"].insert(1, c.script["scenes"][0]["shots"].pop())
    assert "sai thứ tự" in "\n".join(_validate(c).errors)


@pytest.mark.parametrize("adapted", [True, False])
def test_plan_dry_cli(case, tmp_path, adapted):
    c = case
    if not adapted:
        c.cfg.pop("director")
        shot = c.shots[1]
        del shot["line_ids"]
        shot["text"] = RAW
        c.script["schema_version"] = 2
        c.script["scenes"] = [dict(c.script["scenes"][0], shots=[shot], text=RAW)]
        write_json(c.p.director_script_path(1), c.script)
    config = tmp_path / "test.yaml"
    write_yaml(str(config), c.cfg)
    run = subprocess.run([sys.executable, "studio.py", "--config", str(config), "plan-dry", "p3", "--ch", "1"],
                         cwd=ROOT, capture_output=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    plan = read_json(str(adapt_output_path(c.p, 1, "plan")))
    assert plan["source_mode"] == ("adapted" if adapted else "verbatim")
    assert plan["tts_chunks"] and plan["stats"]["estimated_duration_sec"] > 0
    if adapted:
        assert "2 cảnh | 5 shot | 5 chunk" in run.stdout
        assert "40.0% shot không người | 1 shot thoại" in run.stdout
    else:
        assert plan["scenes"][0]["shots"][0]["chunk_ids"]  # action v2 vẫn có lời


def test_batch_retry_and_skip(case, monkeypatch):
    c = case
    attempts = []

    def agent(*args, env, **kwargs):
        pack = Path(env["AI_STUDIO_PACK_FILE"]).read_text(encoding="utf-8")
        prompt = Path(env["AI_STUDIO_PROMPT_FILE"]).read_text(encoding="utf-8")
        assert "schema_version: 3" in pack and "line_ids" in pack and "Sương xuống." in pack
        assert "Trăng vừa ló" not in pack and "Schema v2" not in pack + prompt
        assert "Schema v3" in prompt
        attempts.append(env["AI_STUDIO_ATTEMPT"])
        write_json(env["AI_STUDIO_OUTPUT_FILE"], c.script if len(attempts) > 1 else {"schema_version": 2})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("core.director_batch.subprocess.run", agent)
    assert run_director_batch(c.cfg, c.p, [1], str(ROOT))["ok"]
    assert attempts == ["1", "2"]
    assert Path(c.p.director_state_path(1)).is_file()
    assert run_director_batch(c.cfg, c.p, [1], str(ROOT), skip_existing=True)["skipped"] == [1]


@pytest.fixture
def pipeline(case, monkeypatch):
    monkeypatch.setattr("core.pipeline.detect", lambda **kwargs: {})
    monkeypatch.setattr("core.pipeline.OllamaClient.health", lambda self: False)
    monkeypatch.setattr("core.pipeline.ComfyClient.health", lambda self: False)
    app = Studio(case.cfg, case.p, {"until": "audio", "no_state_sync": True})
    app.series = {"genre": "tien_hiep", "themes": []}
    app.audio.tts = app.tts = BatchFakeTTS()
    try:
        yield app
    finally:
        set_log_file(None)


def test_pipeline_requires_both_sources(case, pipeline):
    Path(case.p.director_script_path(1)).unlink()
    with pytest.raises(RuntimeError, match="director-batch p3 --ch 1"):
        pipeline.process_chapter(1, case.path)
    write_json(case.p.director_script_path(1), {"schema_version": 2})
    with pytest.raises(RuntimeError, match="director-batch p3 --ch 1"):
        pipeline.process_chapter(1, case.path)
    write_json(str(adapt_output_path(case.p, 1, "screenplay")), {})
    with pytest.raises(RuntimeError, match="adapt-batch p3 --ch 1"):
        pipeline.process_chapter(1, case.path)


def test_pipeline_real_silence_voice_alignment_and_cache(case, pipeline):
    c = case
    folder = Path(c.p.chapter_dir(1))
    for seconds, voice in [(3, "Ngọc Huyền"), (2.25, "Ngọc Huyền"), (2.25, "Trúc Ly")]:
        c.sp["scenes"][0]["lines"][2]["duration_sec"] = seconds
        write_json(str(adapt_output_path(c.p, 1, "screenplay")), c.sp)
        if voice != "Ngọc Huyền":
            pipeline.chars.set_voice("lam", voice)
        pipeline.process_chapter(1, c.path)
        timeline = read_json(str(folder / "audio" / "timeline.json"))
        assert timeline["chunks"][2]["voice"] == voice
        assert timeline["chunks"][0]["voice"] == "Ngọc Huyền"
        scenes = read_json(str(folder / "scenes.json"))["scenes"]
        assert scenes[0]["shots"][1]["estimated_sec"] == seconds
        aligned = pipeline.director().align_shots_to_timeline(scenes, timeline, 1)
        compiled = pipeline.director().compile(aligned, 1)
        assert "blue robe" in compiled[1]["positive"] and "golden sparks" in compiled[1]["positive"]
        assert pipeline._scene_durations(compiled, timeline)[2] == seconds
        start, end = aligned[1]["start_ms"], aligned[1]["end_ms"]
        assert end - start == seconds * 1000
        assert aligned[0]["end_ms"] == start and aligned[2]["start_ms"] == end
        assert end == timeline["chunks"][2]["start_ms"]
        samples, sr = read_wav(str(folder / "audio" / "chapter.wav"))
        assert not samples[start * sr // 1000:end * sr // 1000].any()
        assert samples[end * sr // 1000:].any()


def test_silent_only_audio_and_consecutive_shots(pipeline, tmp_path):
    timeline = pipeline.audio.build([], None, None, "silent", str(tmp_path / "silent.wav"),
                                    str(tmp_path / "timeline.json"), silent_shots={0: [(1, 1500), (2, 2000)]})
    assert timeline["chunks"] == [] and timeline["total_duration_ms"] == 3500
    assert [w["start_ms"] for w in timeline["silent_shots"]] == [0, 1500]
    assert not pipeline.tts.batch_calls
