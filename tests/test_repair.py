"""Repair engine tests with a mock LLM: validation, application, retries,
failures."""

from __future__ import annotations

import json

import pytest

from language_guard.detector import find_mixed_words
from language_guard.repair import (
    STATUS_FAILED,
    STATUS_FULL,
    STATUS_PARTIAL,
    STATUS_UNCHANGED,
    group_fragments,
    parse_reply,
    repair_text,
)


class FakeModel:
    """Scripted repair model: replies come from a queue; every call counts."""

    def __init__(self, *replies, error=None):
        self.replies = list(replies)
        self.error = error
        self.payloads = []

    def __call__(self, payload: str):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        if not self.replies:
            return json.dumps({"replacements": []})
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def fix(text, model, **kwargs):
    return repair_text(text, find_mixed_words(text), call_model=model, **kwargs)


# --- happy paths ------------------------------------------------------------


def test_single_replacement():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ"
    assert outcome.llm_calls == 1


def test_multiple_replacements_single_call():
    model = FakeModel(
        {
            "replacements": [
                {"id": 1, "replacement": "нормальный"},
                {"id": 2, "replacement": "перестроить"},
            ]
        }
    )
    outcome = fix("Это нормаль正常ный ответ, нужно пере配置строить контейнер", model)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ, нужно перестроить контейнер"
    assert outcome.llm_calls == 1


def test_text_outside_replacements_is_byte_identical():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    original = "Это нормаль正常ный ответ"
    outcome = fix(original, model)
    prefix, suffix = original.split("нормаль正常ный")
    assert outcome.text == prefix + "нормальный" + suffix


def test_model_replies_with_raw_text():
    model = FakeModel('{"replacements": [{"id": 1, "replacement": "нормальный"}]}')
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ"


def test_model_reply_in_code_fence():
    model = FakeModel('```json\n{"replacements": [{"id": 1, "replacement": "нормальный"}]}\n```')
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FULL


def test_informal_tone_fragment_replacement():
    # Informal tone (the Russian fixture below is roughly "damn, finally :)")
    # — replacements are single words, style untouched.
    model = FakeModel({"replacements": [{"id": 1, "replacement": "наконец-то"}]})
    outcome = fix("блин, ну наконец配置-то :)", model)
    assert outcome.text == "блин, ну наконец-то :)"


# --- no LLM work when nothing to do ----------------------------------------


def test_no_findings_means_no_llm_call():
    model = FakeModel()
    outcome = fix("Полностью корректный ответ без аномалий", model)
    assert outcome.status == STATUS_UNCHANGED
    assert model.payloads == []
    assert outcome.llm_calls == 0


def test_model_returns_zero_replacements_is_unchanged():
    model = FakeModel({"replacements": []})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_UNCHANGED
    assert outcome.text == "Это нормаль正常ный ответ"
    assert outcome.llm_calls == 1


# --- invalid model output ---------------------------------------------------


def test_invalid_json():
    model = FakeModel("совсем не JSON")
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == "Это нормаль正常ный ответ"
    assert "JSON" in outcome.error


def test_reply_without_replacements_array():
    model = FakeModel({"answer": 42})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED


def test_unknown_id_rejected():
    model = FakeModel({"replacements": [{"id": 99, "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == "Это нормаль正常ный ответ"
    assert any("unknown" in r.reason for r in outcome.rejected)


def test_non_integer_id_rejected():
    model = FakeModel({"replacements": [{"id": "1", "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED


def test_duplicate_id_rejected_once():
    model = FakeModel(
        {
            "replacements": [
                {"id": 1, "replacement": "нормальный"},
                {"id": 1, "replacement": "другой"},
            ]
        }
    )
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ"
    assert any("duplicate" in r.reason for r in outcome.rejected)


@pytest.mark.parametrize(
    "replacement,reason_part",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("два слова", "whitespace"),
        ("word\nword", "whitespace"),
        ("a" * 200, "longer"),
        ("нормальный`", "markup"),
        ("словоredacted:sk-123", "redaction"),
        ("слово配置тут", "anomaly"),
        ("но\u0000рмальный", "control"),
    ],
)
def test_invalid_replacements_rejected(replacement, reason_part):
    model = FakeModel({"replacements": [{"id": 1, "replacement": replacement}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == "Это нормаль正常ный ответ"
    assert any(reason_part in r.reason for r in outcome.rejected), outcome.rejected


def test_replacement_equal_to_original_is_noop():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормаль正常ный"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == "Это нормаль正常ный ответ"


# --- partial success ---------------------------------------------------------


def test_partial_success():
    model = FakeModel(
        {
            "replacements": [
                {"id": 1, "replacement": "нормальный"},
                {"id": 2, "replacement": "два слова"},  # rejected: whitespace
            ]
        }
    )
    text = "Это нормаль正常ный ответ и тут configura配置tion тоже"
    outcome = fix(text, model)
    assert outcome.status == STATUS_PARTIAL
    assert "нормальный" in outcome.text
    assert "configura配置tion" in outcome.text  # unfixable fragment kept as-is
    assert "два слова" not in outcome.text


# --- provider failures and retries ------------------------------------------


def test_timeout_error_keeps_original():
    model = FakeModel(error=TimeoutError("aux call timed out"))
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert "timed out" in outcome.error
    assert outcome.text == "Это нормаль正常ный ответ"
    assert outcome.llm_calls == 1  # default: one attempt


def test_provider_error_keeps_original():
    model = FakeModel(error=RuntimeError("429 quota exceeded"))
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert "quota" in outcome.error


def test_retry_after_error_then_success():
    text = "Это нормаль正常ный ответ"
    scripted = [TimeoutError("boom"), {"replacements": [{"id": 1, "replacement": "нормальный"}]}]

    def call(payload):
        step = scripted.pop(0)
        if isinstance(step, Exception):
            raise step
        return json.dumps(step, ensure_ascii=False)

    outcome = repair_text(text, find_mixed_words(text), call_model=call, max_attempts=2)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ"
    assert outcome.llm_calls == 2


def test_retry_then_second_error():
    def call(payload):
        raise TimeoutError("still down")

    outcome = fix("Это нормаль正常ный ответ", call, max_attempts=3)
    assert outcome.status == STATUS_FAILED
    assert outcome.llm_calls == 3


def test_no_retry_on_content_rejection():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "два слова"}]})
    outcome = fix("Это нормаль正常ный ответ", model, max_attempts=3)
    assert outcome.llm_calls == 1


def test_no_retry_on_model_refusal():
    model = FakeModel({"replacements": []})
    outcome = fix("Это нормаль正常ный ответ", model, max_attempts=3)
    assert outcome.status == STATUS_UNCHANGED
    assert outcome.llm_calls == 1


def test_max_attempts_clamped():
    def call(payload):
        raise TimeoutError("no")

    outcome = fix("Это нормаль正常ный ответ", call, max_attempts=99)
    assert outcome.llm_calls == 3  # hard cap


# --- safety ------------------------------------------------------------------


def test_post_check_reverts_worsening_repair():
    """Strictly-reduce-anomalies: if the repaired text would end up with MORE
    findings than the original, the whole repair is reverted (simulated by a
    detect stub that reports extra findings for any modified text)."""
    text = "аа配置бб и вторая配置проблема тут"
    findings = find_mixed_words(text)
    assert len(findings) == 2

    def call(payload):
        return json.dumps(
            {
                "replacements": [
                    {"id": 1, "replacement": "первое"},
                    {"id": 2, "replacement": "проблем"},
                ]
            },
            ensure_ascii=False,
        )

    real_detect = find_mixed_words

    def detect(t):
        if t == text:
            return real_detect(t)
        if t in ("первое", "проблем"):
            return []
        return real_detect(t) + [type(findings[0])(0, 1, "x")] * 3

    outcome = repair_text(text, findings, call_model=call, detect=detect)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == text
    assert "post-check" in outcome.error


def test_secret_bearing_fragment_is_not_sent():
    def redact(t):
        return "«redacted»" if "пароль配置тут" in t else t

    model = FakeModel({"replacements": [{"id": 1, "replacement": "x"}]})
    outcome = fix("Введи пароль配置тут пожалуйста", model, redact=redact)
    assert outcome.status == STATUS_UNCHANGED
    assert model.payloads == []  # nothing was sent to the model
    assert outcome.skipped == 1


def test_payload_is_redacted_before_sending():
    def redact(t):
        return t.replace("sk-secret", "«redacted»")

    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    text = "Ключ sk-secret и слово нормаль正常ный тут"
    outcome = fix(text, model, redact=redact)
    payload = model.payloads[0]
    assert "sk-secret" not in payload
    assert "«redacted»" in payload
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Ключ sk-secret и слово нормальный тут"


def test_max_fragments_cap():
    words = " ".join(f"а{i}配置б" for i in range(30))
    model = FakeModel({"replacements": []})
    outcome = fix(words, model)
    payload = json.loads(model.payloads[0])
    assert len(payload["fragments"]) == 25
    assert outcome.skipped == 5


def test_too_long_fragment_skipped():
    giant = "а" * 250 + "配置" + "б" * 250
    model = FakeModel()
    outcome = fix(f"Ответ: {giant}", model)
    assert model.payloads == []
    assert outcome.skipped == 1


# --- payload shape ------------------------------------------------------------


def test_payload_contains_ids_fragments_and_language():
    model = FakeModel({"replacements": []})
    fix("Это нормаль正常ный ответ", model)
    payload = json.loads(model.payloads[0])
    assert payload["expected_language"] == "Russian"
    (frag,) = payload["fragments"]
    assert frag["id"] == 1
    assert frag["text"] == "нормаль正常ный"
    assert "нормаль" in frag["context"]


def test_payload_ids_match_detected_fragments():
    model = FakeModel({"replacements": []})
    fix("Первая нор配置ма и вторая configura配置tion вещь", model)
    payload = json.loads(model.payloads[0])
    assert [f["id"] for f in payload["fragments"]] == [1, 2]
    assert payload["fragments"][0]["text"] == "нор配置ма"


# --- parsing corner cases ------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"replacements": []}\n```',
        'Here you go: {"replacements": []} hope it helps',
        '  {"replacements": []}  ',
    ],
)
def test_parse_reply_lenient_wrappers(raw):
    assert parse_reply(raw) == {"replacements": []}


def test_parse_reply_dict_passthrough():
    assert parse_reply({"replacements": []}) == {"replacements": []}


@pytest.mark.parametrize("raw", ["", "no json at all", "[1, 2, 3]", "42"])
def test_parse_reply_strict_failures(raw):
    with pytest.raises(ValueError):
        parse_reply(raw)


# --- grouping ------------------------------------------------------------------


def test_group_fragments_dedupes_same_span():
    findings = find_mixed_words("абв配置abc")
    frags = group_fragments(findings + findings)
    assert [(f.id, f.text) for f in frags] == [(1, "абв配置abc")]
