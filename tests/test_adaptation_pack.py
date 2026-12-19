"""Prompt và batch chuyển thể từ chương hư cấu trong dự án tạm."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from core.adaptation import adapt_output_path, load_and_validate_adaptation, split_paragraphs_with_pid
from core.adaptation_pack import build_adapt_pack, run_adapt_batch
from core.project import Project
from core.utils import write_json


RAW = """Trăng vừa ló, sương đã phủ kín trạm đá.
Lam nhấc chiếc đèn đồng lên khỏi bệ cửa.
Lam nói rõ từng tiếng: “Đèn tắt rồi!”
Lam thầm lo trạm sẽ mất điện suốt đêm.
Chiếc máy cạnh cửa báo: 【Hết điện.】
"""
BEATS = {
    "beats": [
        {"id": "b01", "pids": ["p001", "p002", "p003"], "summary_vi": "Lam thấy đèn tắt.",
         "type": "reveal", "importance": 4, "characters": ["lam"], "location": "tram", "props": ["đèn"]},
        {"id": "b02", "pids": ["p004", "p005"], "summary_vi": "Máy báo hết điện.",
         "type": "system", "importance": 5, "characters": ["lam"], "location": "tram", "props": ["máy"]},
    ],
    "keep_quotes": [{"pid": "p003", "quote": "Đèn tắt rồi!", "speaker": "lam"}],
}
SCREENPLAY = {"version": 1, "target_ratio": 0.5, "scenes": [
    {"id": "s1", "location_id": "tram", "time_of_day": "night", "beat_ids": ["b01", "b02"], "lines": [
        {"id": "l0", "kind": "narration", "speaker_id": "narrator",
         "text_vi": "Sương xuống.", "source_refs": ["p001"]},
        {"id": "l1", "kind": "narration", "speaker_id": "narrator",
         "text_vi": "Sương che kín trạm đá.", "source_refs": ["p001"]},
        {"id": "l2", "kind": "action", "visual_vi": "Lam giơ đèn đồng.",
         "duration_sec": 3, "source_refs": ["p002"]},
        {"id": "l3", "kind": "dialogue", "speaker_id": "lam", "text_vi": "Đèn tắt rồi!",
         "verbatim": True, "source_refs": ["p003"]},
        {"id": "l4", "kind": "inner_thought", "speaker_id": "lam",
         "text_vi": "Liệu trạm có điện suốt đêm?", "source_refs": ["p004"]},
        {"id": "l5", "kind": "system_voice", "speaker_id": "system", "text_vi": "【Hết điện.】",
         "verbatim": True, "source_refs": ["p005"]},
    ]},
]}


@pytest.fixture
def project(tmp_path):
    proj = Project(str(tmp_path), "truyen-thu")
    Path(proj.chapters_dir).mkdir(parents=True)
    for chapter in (1, 2):
        (Path(proj.chapters_dir) / f"Chuong_{chapter:04d}.txt").write_text(RAW, encoding="utf-8")
    write_json(proj.characters_path, {"lam": {"ten_chuan": "Lam"}, "mai": {"ten_chuan": "Mai"}})
    write_json(proj.locations_path, {"tram": {"name": "Trạm đá"}})
    return proj


@pytest.fixture
def agent(project, tmp_path):
    calls_path = tmp_path / "calls.jsonl"
    fixtures = tmp_path / "fixtures.json"
    write_json(str(fixtures), {"beats": BEATS, "screenplay": SCREENPLAY})
    script = tmp_path / "fake agent.py"
    script.write_text(
        """import json
import os
from pathlib import Path
import sys

mode, fixtures, calls, inline_prompt = sys.argv[1:]
chapter = int(os.environ["AI_STUDIO_CHAPTER"])
stage = os.environ["AI_STUDIO_STAGE"]
attempt = int(os.environ["AI_STUDIO_ATTEMPT"])
prompt_file = Path(os.environ["AI_STUDIO_PROMPT_FILE"])
pack = Path(os.environ["AI_STUDIO_PACK_FILE"])
output = Path(os.environ["AI_STUDIO_OUTPUT_FILE"])
with open(calls, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({
        "chapter": chapter, "stage": stage, "attempt": attempt, "inline": inline_prompt,
        "prompt": prompt_file.read_text(encoding="utf-8"),
        "has_prev_ending": '"present_character_ids"' in pack.read_text(encoding="utf-8"),
    }) + "\\n")
if mode == "noop":
    sys.exit(0)
data = json.loads(Path(fixtures).read_text(encoding="utf-8"))[stage]
if stage == "screenplay":
    data["chapter"] = chapter
if mode == "retry" and chapter == 1 and attempt == 1:
    if stage == "beats":
        data["beats"][0]["type"] = "bad_type"
    else:
        data["scenes"][0]["lines"][3]["text_vi"] = "Lời đã đổi."
if mode == "fail_first" and chapter == 1 and stage == "beats":
    data = {"beats": []}
output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )

    def command(mode):
        return f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}" {mode} "{fixtures.as_posix()}" "{calls_path.as_posix()}" "{{prompt}}"'

    return command, calls_path


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_pack_contains_source_bible_schemas_rules_and_config(project):
    cfg = {"adapt": {
        "min_ratio": 0.31, "max_ratio": 0.64, "max_line_chars": 199, "action_ratio": [0.12, 0.33],
        "max_minutes": 8, "chars_per_sec": 16, "target_ratio": 0.48,
    }}
    pack = build_adapt_pack(project, 1, "beats", cfg=cfg)
    assert pack == Path(project.root, "adapt", "packs", "Chuong_0001.beats.prompt.md")
    body = pack.read_text(encoding="utf-8")
    assert json.loads(body.split("## Các đoạn gốc đã có pid")[1].split("```")[1].removeprefix("json\n")) == (
        split_paragraphs_with_pid(RAW)
    )
    assert adapt_output_path(project, 1, "beats").as_posix() in body
    for token in ("donghua", "ngôi thứ ba", "Không tự đánh số", "keep_quotes", "summary_vi",
                  "setup, conflict, reveal", '"id": "lam"', '"id": "mai"', '"id": "tram"'):
        assert token in body

    beats_path = adapt_output_path(project, 1, "beats")
    with pytest.raises(ValueError, match="Cần beats.json hợp lệ"):
        build_adapt_pack(project, 1, "screenplay", cfg=cfg)
    write_json(str(beats_path), {**BEATS, "chapter": 2})
    with pytest.raises(ValueError, match="chapter đúng bằng 1"):
        build_adapt_pack(project, 1, "screenplay", cfg=cfg)
    write_json(str(beats_path), {**BEATS, "chapter": 1})
    pack = build_adapt_pack(project, 1, "screenplay", cfg=cfg)
    body = pack.read_text(encoding="utf-8")
    assert adapt_output_path(project, 1, "screenplay").as_posix() in body
    for token in ("beats.json đã qua kiểm tra", "Lam thấy đèn tắt.", "location_id", "beat_ids",
                  "source_refs", "importance >= 4", "tối đa\n  2 đoạn", "flashback: true",
                  "speaker_id", "narration", "dialogue", "visual_vi", "1.5 đến 8", "inner_thought",
                  "system_voice", "verbatim: true", "【】", "Chỉ ghi một đối tượng JSON"):
        assert token in body
    assert json.loads(body.split("## Ngưỡng adapt")[1].split("```")[1].removeprefix("json\n")) == cfg["adapt"]


def test_batch_retries_each_stage_and_hands_off_last_five_lines(project, agent):
    command, calls_path = agent
    summary = run_adapt_batch(project, [2, 1], cfg={"adapt": {"agent_cmd": command("retry")}})
    assert summary["ok"] and summary["succeeded"] == [1, 2]
    calls = _jsonl(calls_path)
    assert [(row["chapter"], row["stage"], row["attempt"]) for row in calls] == [
        (1, "beats", 1), (1, "beats", 2), (1, "screenplay", 1), (1, "screenplay", 2),
        (2, "beats", 1), (2, "screenplay", 1),
    ]
    assert "Read and follow all instructions in" in calls[0]["inline"]
    assert "Beat 1 (b01) cần type" in calls[1]["prompt"]
    assert "l3" in calls[3]["prompt"] and "chép nguyên văn" in calls[3]["prompt"]
    assert not calls[2]["has_prev_ending"] and calls[5]["has_prev_ending"]
    pack = Path(project.root, "adapt", "packs", "Chuong_0002.screenplay.prompt.md").read_text(encoding="utf-8")
    ending = json.loads(pack.split("## Tóm tắt cuối chương trước")[1].split("```")[1].removeprefix("json\n"))
    assert ending["last_location_id"] == "tram"
    assert ending["present_character_ids"] == ["lam"]
    assert [line["id"] for line in ending["last_lines"]] == ["l1", "l2", "l3", "l4", "l5"]
    rows = _jsonl(summary["log_path"])
    assert [row["attempts"] for row in rows] == [2, 2, 1, 1]
    assert all(row["status"] == "ok" and row["timestamp"] and row["elapsed_sec"] >= 0 for row in rows)
    assert rows[0]["stats"]["beats"] == 2 and rows[1]["stats"]["lines"] == 6
    beats = json.loads(adapt_output_path(project, 1, "beats").read_text(encoding="utf-8"))
    assert beats["paragraphs"] == split_paragraphs_with_pid(RAW) and beats["chapter"] == 1
    assert load_and_validate_adaptation(project, 1).ok


def test_batch_skips_valid_stages_and_force_preserves_output_on_failure(project, agent):
    command, calls_path = agent
    assert run_adapt_batch(project, [1], command("ok"))["ok"]
    screenplay_path = adapt_output_path(project, 1, "screenplay")
    screenplay_path.unlink()
    assert run_adapt_batch(project, [1], command("ok"))["succeeded"] == [1]
    summary = run_adapt_batch(project, [1], command("noop"))
    assert summary["skipped"] == [1]
    assert [(row["stage"], row["status"], row["attempts"]) for row in _jsonl(summary["log_path"])[-4:]] == [
        ("beats", "skipped", 0), ("screenplay", "ok", 1),
        ("beats", "skipped", 0), ("screenplay", "skipped", 0),
    ]
    assert len(_jsonl(calls_path)) == 3

    beats_path = adapt_output_path(project, 1, "beats")
    original = beats_path.read_bytes()
    summary = run_adapt_batch(project, [1], command("noop"), retries=0, force=True)
    assert not summary["ok"] and summary["failed"] == [1]
    assert beats_path.read_bytes() == original
    assert _jsonl(summary["log_path"])[-1]["attempts"] == 1
    assert len(_jsonl(calls_path)) == 4
    assert run_adapt_batch(project, [1], command("ok"), force=True)["ok"]
    assert len(_jsonl(calls_path)) == 6


def test_batch_continues_after_chapter_uses_all_retries(project, agent):
    command, calls_path = agent
    summary = run_adapt_batch(project, [1, 2], command("fail_first"), retries=2)
    assert not summary["ok"] and summary["failed"] == [1] and summary["succeeded"] == [2]
    assert [(row["chapter"], row["stage"]) for row in _jsonl(calls_path)] == [
        (1, "beats"), (1, "beats"), (1, "beats"), (2, "beats"), (2, "screenplay"),
    ]
    failure = _jsonl(summary["log_path"])[0]
    assert failure["status"] == "failed" and failure["attempts"] == 3
    assert "beats phải là danh sách" in failure["errors"][0]
    assert not adapt_output_path(project, 1, "screenplay").exists()


def test_cli_adapt_pack_and_batch(project, agent, tmp_path):
    command, calls_path = agent
    config = tmp_path / "settings.json"
    write_json(str(config), {
        "paths": {"projects_dir": str(tmp_path)}, "adapt": {"agent_cmd": command("noop"), "target_ratio": 0.52},
    })
    studio = Path(__file__).resolve().parents[1] / "studio.py"

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(studio), "--config", str(config), *args],
            capture_output=True, encoding="utf-8", timeout=30,
        )

    result = cli("adapt-pack", project.slug, "--ch", "1", "--stage", "beats")
    assert result.returncode == 0, result.stderr
    pack = Path(project.root, "adapt", "packs", "Chuong_0001.beats.prompt.md")
    assert '"target_ratio": 0.52' in pack.read_text(encoding="utf-8")
    result = cli("adapt-batch", project.slug, "--ch", "1", "--to", "2", "--retries", "1",
                 "--agent-cmd", command("ok"), "--force")
    assert result.returncode == 0, result.stderr
    assert [(row["chapter"], row["stage"]) for row in _jsonl(calls_path)] == [
        (1, "beats"), (1, "screenplay"), (2, "beats"), (2, "screenplay"),
    ]
    result = cli("adapt-batch", project.slug, "--ch", "1", "--retries", "0", "--force")
    assert result.returncode == 1
    assert "Lỗi 1" in result.stdout
