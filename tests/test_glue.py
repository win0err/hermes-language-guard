"""Hermes-glue tests: settings validation, register() wiring, the transform
hook end-to-end, metrics and manifest consistency — against a fake
PluginContext with the verified surface (get_config / register_hook /
register_auxiliary_task / register_command / state / llm / redact_text).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest
import yaml

import language_guard
from language_guard import _SETTINGS, register

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = ROOT / "language_guard"
MANIFEST = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8"))


class FakeState:
    def __init__(self):
        self.store = {}

    def get(self, key, default=None):
        return self.store.get(key, default)

    def set(self, key, value):
        self.store[key] = value


class FakeResult:
    def __init__(self, text="", parsed=None, model="fake/repair-model"):
        self.text = text
        self.parsed = parsed
        self.model = model


class FakeLlm:
    def __init__(self):
        self.calls = []
        self.replies = []  # FIFO of FakeResult or exceptions
        self.reenter_hook = None  # optional: re-invoke the hook mid-call

    def complete_structured(self, **kwargs):
        self.calls.append(kwargs)
        if self.reenter_hook is not None:
            self.reenter_hook()
        reply = self.replies.pop(0) if self.replies else FakeResult(parsed={"replacements": []})
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeCtx:
    def __init__(self, settings=None):
        self._settings = settings or {}
        self.hooks = []  # (name, callback, kwargs)
        self.commands = {}  # name -> handler
        self.aux_tasks = []  # (key, kwargs)
        self.unload_callbacks = []  # callbacks registered via on_unload
        self.state = FakeState()
        self.llm = FakeLlm()

    def get_config(self, key, default=None):
        return self._settings.get(key, default)

    def register_hook(self, name, callback, **kwargs):
        self.hooks.append((name, callback, kwargs))

    def register_command(self, name, handler, **kwargs):
        self.commands[name] = handler

    def register_auxiliary_task(self, key, **kwargs):
        self.aux_tasks.append((key, kwargs))

    def on_unload(self, callback):
        self.unload_callbacks.append(callback)

    def redact_text(self, text, force=False):
        return text

    # convenience ---------------------------------------------------------

    def hook_callback(self):
        (name, callback, _kwargs) = self.hooks[0]
        assert name == "transform_llm_output"
        return callback

    def call_hook(self, text, model="zai/glm-5.4", platform="telegram"):
        return self.hook_callback()(
            response_text=text, session_id="s1", model=model, platform=platform
        )


@pytest.fixture
def ctx():
    fake = FakeCtx()
    register(fake)
    return fake


# --- registration ------------------------------------------------------------


def test_register_wires_everything(ctx):
    assert len(ctx.hooks) == 1
    name, _callback, kwargs = ctx.hooks[0]
    assert name == "transform_llm_output"
    assert kwargs == {"hold_stream": False}

    (task_key, task_kwargs) = ctx.aux_tasks[0]
    assert task_key == "language_guard_repair"
    assert task_kwargs["defaults"]["reasoning_effort"] == "low"
    assert task_kwargs["defaults"]["timeout"] == 20.0

    assert "langguard" in ctx.commands


def test_register_hold_stream_strict_mode():
    fake = FakeCtx({"hold_stream": True})
    register(fake)
    assert fake.hooks[0][2] == {"hold_stream": True}


def test_register_disabled_registers_nothing():
    fake = FakeCtx({"enabled": False})
    register(fake)
    assert fake.hooks == []
    assert fake.commands == {}


def test_register_reads_every_declared_key():
    seen = []

    class RecordingCtx(FakeCtx):
        def get_config(self, key, default=None):
            seen.append(key)
            return default

    register(RecordingCtx())
    assert set(seen) == set(_SETTINGS)


def test_register_survives_missing_hook_api(caplog):
    class OldCtx(FakeCtx):
        def register_hook(self, name, callback, **kwargs):
            raise RuntimeError("no such hook")

    with caplog.at_level(logging.WARNING, logger="language_guard"):
        register(OldCtx())
    assert "inert" in caplog.text


# --- settings validation --------------------------------------------------------


@pytest.mark.parametrize(
    "raw,key",
    [
        ({"enabled": "yes"}, "enabled"),
        ({"repair": 1}, "repair"),
        ({"repair_timeout_seconds": "20"}, "repair_timeout_seconds"),
        ({"repair_timeout_seconds": 0}, "repair_timeout_seconds"),
        ({"repair_timeout_seconds": 99999}, "repair_timeout_seconds"),
        ({"repair_max_attempts": 0}, "repair_max_attempts"),
        ({"repair_max_attempts": True}, "repair_max_attempts"),
        ({"repair_max_attempts": 10}, "repair_max_attempts"),
    ],
)
def test_bad_settings_warn_and_fall_back(raw, key, caplog):
    with caplog.at_level(logging.WARNING, logger="language_guard"):
        fake = FakeCtx(raw)
        register(fake)
    assert key in caplog.text
    assert len(fake.hooks) == 1  # still registered with safe defaults


def test_valid_settings_no_warnings(caplog):
    with caplog.at_level(logging.WARNING, logger="language_guard"):
        register(FakeCtx({"repair_timeout_seconds": 30, "repair_max_attempts": 2}))
    assert caplog.text == ""


# --- hook behaviour -----------------------------------------------------------


def test_clean_reply_no_llm_call(ctx):
    assert ctx.call_hook("Совершенно нормальный ответ") is None
    assert ctx.llm.calls == []
    assert "checked replies:        1" in ctx.commands["langguard"]("")


def test_clean_reply_returns_none_so_other_transforms_run(ctx):
    # Returning None (not the original text) matters: first non-empty string
    # across plugins wins.
    assert ctx.call_hook("clean") is None


def test_corrupted_reply_repaired(ctx):
    ctx.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "нормальный"}]})
    )
    assert ctx.call_hook("Это нормаль正常ный ответ") == "Это нормальный ответ"
    assert len(ctx.llm.calls) == 1


def test_llm_call_shape(ctx):
    ctx.llm.replies.append(FakeResult(parsed={"replacements": []}))
    ctx.call_hook("Это нормаль正常ный ответ")
    (call,) = ctx.llm.calls
    assert call["task"] == "language_guard_repair"
    assert call["purpose"] == "language-guard.repair"
    assert call["json_schema"] == language_guard._repair.REPLACEMENTS_SCHEMA
    assert 0 < call["timeout"] <= 20.0
    assert call["max_tokens"] == language_guard._repair.MAX_OUTPUT_TOKENS
    assert call["temperature"] == language_guard._repair.TEMPERATURE
    payload = json.loads(call["input"][0]["text"])
    assert payload["fragments"][0]["text"] == "нормаль正常ный"


def test_retry_setting_reaches_llm():
    fake = FakeCtx({"repair_max_attempts": 3})
    register(fake)
    fake.llm.replies = [TimeoutError("down")] * 3
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert len(fake.llm.calls) == 3


def test_llm_provider_error_fails_open(ctx):
    ctx.llm.replies.append(RuntimeError("503 service unavailable"))
    assert ctx.call_hook("Это нормаль正常ный ответ") is None


def test_llm_timeout_fails_open(ctx):
    ctx.llm.replies.append(TimeoutError("timed out"))
    assert ctx.call_hook("Это нормаль正常ный ответ") is None


def test_llm_raw_text_used_when_parse_missing(ctx):
    ctx.llm.replies.append(
        FakeResult(text='{"replacements": [{"id": 1, "replacement": "нормальный"}]}')
    )
    assert ctx.call_hook("Это нормаль正常ный ответ") == "Это нормальный ответ"


def test_anomaly_only_in_protected_span_no_llm_call(ctx):
    text = "Вот код:\n```\nнормаль正常ный = 1\n```\nи всё хорошо."
    assert ctx.call_hook(text) is None
    assert ctx.llm.calls == []


def test_repair_disabled_leaves_text():
    fake = FakeCtx({"repair": False})
    register(fake)
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert fake.llm.calls == []


def test_non_string_response_text(ctx):
    callback = ctx.hook_callback()
    assert callback(response_text=None, session_id="s", model="m", platform="cli") is None
    assert callback(response_text="", session_id="s", model="m", platform="cli") is None


def test_hook_raises_never(caplog):
    class ExplodingLlm(FakeLlm):
        def complete_structured(self, **kwargs):
            raise RuntimeError("kaboom")

    fake = FakeCtx()
    fake.llm = ExplodingLlm()
    register(fake)
    with caplog.at_level(logging.WARNING, logger="language_guard"):
        assert fake.call_hook("Это нормаль正常ный ответ") is None


def test_repair_error_isolated_from_clean_processing():
    # A failing repair must not poison anything: the next clean reply still
    # passes through untouched.
    fake = FakeCtx()
    fake.llm.replies.append(RuntimeError("fail once"))
    register(fake)
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert fake.call_hook("чистый ответ") is None
    assert len(fake.llm.calls) == 1


# --- recursion guard -----------------------------------------------------------


def test_own_llm_output_is_not_reintercepted(ctx):
    # The fake LLM re-fires the hook (as if the host transformed the aux
    # output) while the guard is repairing: the inner call must be a no-op.
    ctx.llm.reenter_hook = lambda: ctx.call_hook("модельный配置ответ внутри")
    ctx.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "нормальный"}]})
    )
    assert ctx.call_hook("Это нормаль正常ный ответ") == "Это нормальный ответ"
    assert len(ctx.llm.calls) == 1


# --- metrics & command -----------------------------------------------------------


def test_langguard_command_reports_and_resets(ctx):
    ctx.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "нормальный"}]})
    )
    ctx.call_hook("Это нормаль正常ный ответ")
    report = ctx.commands["langguard"]("")
    assert "checked replies:        1" in report
    assert "replies with anomalies: 1" in report
    assert "zai/glm-5.4" in report  # source model attribution
    assert "fake/repair-model" in report  # repair model attribution

    ctx.commands["langguard"]("reset")
    assert "checked replies:        0" in ctx.commands["langguard"]("")


def test_metrics_persisted_into_plugin_state():
    fake = FakeCtx()
    register(fake)
    fake.llm.replies = [TimeoutError("nope")] * 25
    for _ in range(25):
        fake.call_hook("Это нормаль正常ный ответ")
    assert "metrics" in fake.state.store
    assert fake.state.store["metrics"]["checked"] == 25
    assert fake.state.store["metrics"]["repairs_failed"] == 25


def test_metrics_restored_from_state():
    fake = FakeCtx()
    fake.state.store["metrics"] = {
        "checked": 7,
        "flagged": 3,
        "anomalies": 4,
        "models": {"old/model": {"checked": 7, "flagged": 3}},
    }
    register(fake)
    report = fake.commands["langguard"]("")
    assert "checked replies:        7" in report
    assert "old/model" in report


def test_metrics_restored_ignores_garbage():
    fake = FakeCtx()
    fake.state.store["metrics"] = {"checked": "junk", "models": "junk", "nope": 1}
    register(fake)
    assert "checked replies:        0" in fake.commands["langguard"]("")


def test_metrics_disabled():
    fake = FakeCtx({"metrics": False})
    register(fake)
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert fake.state.store == {}


# --- manifest consistency --------------------------------------------------------


def test_manifest_basics():
    assert MANIFEST["name"] == "language-guard"
    assert MANIFEST["version"] == language_guard.__version__
    assert MANIFEST["provides_hooks"] == ["transform_llm_output"]
    assert any(d.startswith("regex") for d in MANIFEST.get("python_dependencies", []))


def test_config_schema_matches_runtime_defaults():
    schema = MANIFEST["config_schema"]
    assert set(schema) == set(_SETTINGS), "config_schema and runtime _SETTINGS drifted out of sync"
    for key, default in _SETTINGS.items():
        assert schema[key].get("default") == default, (
            f"default mismatch for {key}: manifest={schema[key].get('default')!r} "
            f"runtime={default!r}"
        )


def test_config_schema_keys_are_plugin_readable():
    segment = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    for key, spec in MANIFEST["config_schema"].items():
        assert segment.match(key), key
        assert spec["type"] in {"bool", "int", "float", "str", "list", "dict", "secret"}, key


def test_plugin_files_present():
    for name in ("plugin.yaml", "__init__.py", "detector.py", "repair.py"):
        assert (PLUGIN_DIR / name).is_file(), name


# --- redaction fail-closed --------------------------------------------------------


def test_missing_redactor_disables_repair():
    class NoRedactCtx(FakeCtx):
        redact_text = None  # type: ignore[assignment]

    fake = NoRedactCtx()
    register(fake)
    fake.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "нормальный"}]})
    )
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert fake.llm.calls == []  # nothing sent without redaction
    report = fake.commands["langguard"]("")
    assert "redaction unavailable" in report


def test_failing_redactor_fails_closed():
    class BrokenRedactCtx(FakeCtx):
        def redact_text(self, text, force=False):
            raise RuntimeError("redaction engine broken")

    fake = BrokenRedactCtx()
    register(fake)
    fake.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "нормальный"}]})
    )
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    assert fake.llm.calls == []
    assert "redaction_unavailable" in fake.commands["langguard"]("")


# --- metrics persistence across restart -------------------------------------------


def test_clean_reply_counters_survive_restart_via_unload_flush():
    fake = FakeCtx()
    register(fake)
    for _ in range(7):
        assert fake.call_hook("чистый ответ") is None
    assert "metrics" not in fake.state.store  # no disk write per clean reply

    for callback in fake.unload_callbacks:  # gateway shutdown
        callback()
    assert fake.state.store["metrics"]["checked"] == 7

    reborn = FakeCtx()
    reborn.state.store = fake.state.store
    register(reborn)
    assert "checked replies:        7" in reborn.commands["langguard"]("")


def test_metrics_error_category_not_raw_text():
    fake = FakeCtx()
    register(fake)
    fake.llm.replies.append(TimeoutError("boom with possibly sensitive text"))
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    snapshot = fake.state.store["metrics"]
    assert snapshot["last_error"] == "timeout"
    assert "boom" not in fake.commands["langguard"]("")


def test_anomaly_counters_split():
    fake = FakeCtx()
    register(fake)
    fake.llm.replies.append(
        FakeResult(parsed={"replacements": [{"id": 1, "replacement": "configuration"}]})
    )
    # One protected anomaly (inline code) + one repairable one.
    text = "Код `нормаль正常ный` и слово configura配置tion тут."
    assert fake.call_hook(text) is not None
    snapshot = fake.state.store["metrics"]
    assert snapshot["anomalies_detected"] == 2
    assert snapshot["anomalies_protected"] == 1
    assert snapshot["flagged_actionable"] == 1
    assert snapshot["anomalies_left"] == 0
    assert snapshot["replacements_applied"] == 1


def test_metrics_left_counted_in_observe_mode():
    fake = FakeCtx({"repair": False})
    register(fake)
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    snapshot = fake.state.store["metrics"]
    assert snapshot["flagged"] == 1
    assert snapshot["flagged_actionable"] == 1
    assert snapshot["anomalies_left"] == 1
    assert snapshot["llm_calls"] == 0


def test_metrics_left_counted_when_redaction_unavailable():
    class NoRedactCtx(FakeCtx):
        redact_text = None  # type: ignore[assignment]

    fake = NoRedactCtx()
    register(fake)
    assert fake.call_hook("Это нормаль正常ный ответ") is None
    snapshot = fake.state.store["metrics"]
    assert snapshot["anomalies_left"] == 1
    assert snapshot["repairs_redaction_unavailable"] == 1


def test_metrics_protected_only_reply_not_actionable():
    fake = FakeCtx()
    register(fake)
    assert fake.call_hook("Код: `нормаль正常ный` и всё.") is None
    snapshot = fake.state.store["metrics"]
    assert snapshot["flagged"] == 1
    assert snapshot["flagged_actionable"] == 0
    assert snapshot["anomalies_left"] == 0
    assert fake.llm.calls == []


def test_metrics_detection_timing_covers_clean_replies(ctx):
    assert ctx.call_hook("чистый ответ") is None
    report = ctx.commands["langguard"]("")
    line = next(entry for entry in report.splitlines() if "detector avg" in entry)
    detector_part = line.split(",")[0]
    assert "n/a" not in detector_part  # clean replies count toward detection timing
    assert "n/a" in line.split(",")[1]  # no repair happened for this reply
