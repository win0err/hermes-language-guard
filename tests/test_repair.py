"""Repair engine tests with a mock LLM: validation, application, retries,
timeouts, redaction, failures."""

from __future__ import annotations

import json
import threading

import pytest

from language_guard.detector import find_mixed_words
from language_guard.repair import (
    CATEGORY_POST_CHECK,
    CATEGORY_REDACTION,
    CATEGORY_TIMEOUT,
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
        self.timeouts = []

    def __call__(self, payload: str, timeout: float | None = None):
        self.payloads.append(payload)
        self.timeouts.append(timeout)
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
    outcome = fix("Это нормаль正确ный ответ, нужно пере配置строить контейнер", model)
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


def test_mixed_ru_en_reply_each_word_in_own_script():
    model = FakeModel(
        {
            "replacements": [
                {"id": 1, "replacement": "configuration"},
                {"id": 2, "replacement": "перестроить"},
            ]
        }
    )
    text = "Use the configura配置tion file, затем пере配置строить контейнер."
    outcome = fix(text, model)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Use the configuration file, затем перестроить контейнер."


def test_replacement_matching_both_scripts_of_fragment():
    # The fragment has both Cyrillic and Latin letters: either script is fine.
    model = FakeModel({"replacements": [{"id": 1, "replacement": "configuration"}]})
    outcome = fix("абв配置abc есть", model)
    assert outcome.status == STATUS_FULL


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


def test_model_refuses_false_positive_and_text_survives():
    # The model decides the flagged token is intentional (A型B-style) and
    # returns no replacement: the reply must ship byte-identical.
    model = FakeModel({"replacements": []})
    outcome = fix("Класс A型B встречается редко.", model)
    assert outcome.status == STATUS_UNCHANGED
    assert outcome.text == "Класс A型B встречается редко."
    assert outcome.rejected == []


# --- invalid model output ---------------------------------------------------


def test_invalid_json():
    model = FakeModel("совсем не JSON")
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == "invalid_reply"
    assert outcome.text == "Это нормаль正常ный ответ"


def test_reply_without_replacements_array():
    model = FakeModel({"answer": 42})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == "invalid_reply"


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


def test_english_word_for_russian_fragment_rejected():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "configuration"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.text == "Это нормаль正常ный ответ"
    assert any("Latin" in r.reason for r in outcome.rejected)


def test_russian_word_for_latin_fragment_rejected():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "перестроить"}]})
    outcome = fix("Use the configura配置tion file", model)
    assert outcome.status == STATUS_FAILED
    assert any("Cyrillic" in r.reason for r in outcome.rejected)


def test_greek_word_for_russian_fragment_rejected():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "λέξη"}]})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert any("GREEK" in r.reason for r in outcome.rejected)


@pytest.mark.parametrize(
    "replacement,reason_part",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("猫猫", "Han"),  # pure Han
        ("нормальный配置", "Han"),  # Han at the word edge
        ("**bold**", "plain single word"),  # markdown
        ("[link](url)", "plain single word"),  # markdown link
        ("example.com", "plain single word"),  # URL
        ("https://example.com", "plain single word"),
        ("🎉🎉", "plain single word"),  # emoji
        ("word\nword", "plain single word"),
        ("12345", "no letters"),  # digits-only
        ("-", "no letters"),
        ("но\u0000рмальный", "plain single word"),
        ("словоredacted:sk-123", "plain single word"),
        ("а" * 200, "longer"),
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
                {"id": 2, "replacement": "два слова"},  # rejected: not a plain word
            ]
        }
    )
    text = "Это нормаль正常ный ответ и тут configura配置tion тоже"
    outcome = fix(text, model)
    assert outcome.status == STATUS_PARTIAL
    assert "нормальный" in outcome.text
    assert "configura配置tion" in outcome.text  # unfixable fragment kept as-is
    assert "два слова" not in outcome.text


def test_full_means_no_repairable_anomaly_left():
    # 30 anomalies, cap 25: even a perfect repair of all 25 is PARTIAL,
    # because 5 repairable anomalies of this reply remain.
    words = " ".join(f"а{i}配置б" for i in range(30))
    model = FakeModel({"replacements": []})
    outcome = fix(words, model)
    assert len(json.loads(model.payloads[0])["fragments"]) == 25
    assert outcome.skipped == 5

    def fix_all(payload, timeout=None):
        data = json.loads(payload)
        return json.dumps(
            {
                "replacements": [
                    {"id": frag["id"], "replacement": f"слово{frag['id']}"}
                    for frag in data["fragments"]
                ]
            },
            ensure_ascii=False,
        )

    outcome = repair_text(words, find_mixed_words(words), call_model=fix_all)
    assert outcome.status == STATUS_PARTIAL
    assert outcome.text.count("配置") == 5  # the capped-out words remain


# --- provider failures and retries ------------------------------------------


def test_timeout_error_keeps_original():
    model = FakeModel(error=TimeoutError("aux call timed out"))
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == CATEGORY_TIMEOUT
    assert outcome.text == "Это нормаль正常ный ответ"
    assert outcome.llm_calls == 1  # default: one attempt


def test_provider_error_keeps_original_and_categorizes():
    model = FakeModel(error=RuntimeError("429 quota exceeded"))
    outcome = fix("Это нормаль正常ный ответ", model)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == "provider_error"


def test_retry_after_error_then_success():
    text = "Это нормаль正常ный ответ"
    scripted = [TimeoutError("boom"), {"replacements": [{"id": 1, "replacement": "нормальный"}]}]

    def call(payload, timeout=None):
        step = scripted.pop(0)
        if isinstance(step, Exception):
            raise step
        return json.dumps(step, ensure_ascii=False)

    outcome = repair_text(text, find_mixed_words(text), call_model=call, max_attempts=2)
    assert outcome.status == STATUS_FULL
    assert outcome.text == "Это нормальный ответ"
    assert outcome.llm_calls == 2


def test_retry_then_second_error():
    def call(payload, timeout=None):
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
    def call(payload, timeout=None):
        raise TimeoutError("no")

    outcome = fix("Это нормаль正常ный ответ", call, max_attempts=99)
    assert outcome.llm_calls == 3  # hard cap


# --- total timeout budget ----------------------------------------------------


def test_total_timeout_zero_means_no_call():
    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model, total_timeout=0)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == CATEGORY_TIMEOUT
    assert model.payloads == []
    assert outcome.llm_calls == 0


def test_attempt_receives_remaining_budget():
    model = FakeModel({"replacements": []})
    fix("Это нормаль正常ный ответ", model, total_timeout=10.0)
    (timeout,) = model.timeouts
    assert 0 < timeout <= 10.0


def test_total_timeout_bounds_all_attempts():
    scripted = {"n": 0}

    def call(payload, timeout=None):
        scripted["n"] += 1
        scripted["last_timeout"] = timeout
        raise TimeoutError("slow")

    outcome = fix("Это нормаль正常ный ответ", call, max_attempts=3, total_timeout=5.0)
    assert outcome.llm_calls == 3
    assert all(0 < t <= 5.0 for t in [scripted["last_timeout"]])
    assert scripted["last_timeout"] <= 5.0


# --- safety ------------------------------------------------------------------


def test_post_check_reverts_worsening_repair():
    """Strictly-reduce-anomalies: if the repaired text would end up with MORE
    findings than the original, the whole repair is reverted (simulated by a
    detect stub that reports extra findings for any modified text)."""
    text = "аа配置бб и вторая配置проблема тут"
    findings = find_mixed_words(text)
    assert len(findings) == 2

    def call(payload, timeout=None):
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
    assert outcome.error_category == CATEGORY_POST_CHECK
    assert outcome.text == text


def test_secret_bearing_fragment_is_not_sent():
    def redact(t):
        return "«redacted»" if "пароль配置тут" in t else t

    model = FakeModel({"replacements": [{"id": 1, "replacement": "x"}]})
    outcome = fix("Введи пароль配置тут пожалуйста", model, redact=redact)
    assert outcome.status == STATUS_UNCHANGED
    assert model.payloads == []  # nothing was sent to the model
    assert outcome.skipped == 1


def test_failing_redactor_aborts_repair():
    def redact(t):
        raise RuntimeError("redaction engine broken")

    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model, redact=redact)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == CATEGORY_REDACTION
    assert model.payloads == []  # fail-closed: nothing sent
    assert outcome.text == "Это нормаль正常ный ответ"


def test_payload_redaction_failure_aborts_repair():
    calls = {"fragment": False}

    def redact(t):
        if t.startswith("{"):
            raise RuntimeError("redaction engine broken on payload")
        calls["fragment"] = True
        return t

    model = FakeModel({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    outcome = fix("Это нормаль正常ный ответ", model, redact=redact)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == CATEGORY_REDACTION
    assert model.payloads == []
    assert calls["fragment"] is True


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


def test_payload_contains_ids_fragments_scripts():
    model = FakeModel({"replacements": []})
    fix("Это нормаль正常ный ответ", model)
    payload = json.loads(model.payloads[0])
    assert set(payload) == {"fragments"}  # no global language hint by design
    (frag,) = payload["fragments"]
    assert frag["id"] == 1
    assert frag["text"] == "нормаль正常ный"
    assert frag["scripts"] == ["Cyrillic"]
    assert "нормаль" in frag["context"]


def test_payload_scripts_are_per_fragment():
    model = FakeModel({"replacements": []})
    fix("Первая нор配置ма и вторая configura配置tion вещь", model)
    payload = json.loads(model.payloads[0])
    assert [f["scripts"] for f in payload["fragments"]] == [["Cyrillic"], ["Latin"]]


def test_payload_ids_match_detected_fragments():
    model = FakeModel({"replacements": []})
    fix("Первая нор配置ма и вторая configura配置tion вещь", model)
    payload = json.loads(model.payloads[0])
    assert [f["id"] for f in payload["fragments"]] == [1, 2]
    assert payload["fragments"][0]["text"] == "нор配置ма"


def test_context_hard_capped_next_to_unbroken_token():
    # A 30k-char unbroken token next to the fragment must not swallow the
    # context budget (word-boundary snapping cannot expand without limit).
    giant = "z" * 30000
    text = f"{giant} нормаль正常ный ответ"
    model = FakeModel({"replacements": []})
    fix(text, model)
    payload = json.loads(model.payloads[0])
    context = payload["fragments"][0]["context"]
    assert len(context) <= 1600 + 80  # MAX_CONTEXT_CHARS (1 fragment) + slack
    assert len(model.payloads[0]) <= 4000


def test_total_payload_bounded_for_many_fragments():
    words = " ".join(f"а{i}配置б" for i in range(25))
    model = FakeModel({"replacements": []})
    fix(words, model)
    assert len(model.payloads[0]) <= 8000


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
    assert frags[0].scripts == {"Cyrillic", "Latin"}


# --- thread safety smoke --------------------------------------------------------


def test_metrics_thread_safety():
    from language_guard import _Metrics

    metrics = _Metrics()
    threads = [threading.Thread(target=lambda: metrics.note_checked("m")) for _ in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert metrics.snapshot()["checked"] == 32
    assert metrics.snapshot()["models"]["m"]["checked"] == 32


# --- payload hard limit -----------------------------------------------------------


def test_payload_hard_limit_drops_trailing_fragments(monkeypatch):
    from language_guard import repair as repair_mod

    monkeypatch.setattr(repair_mod, "MAX_PAYLOAD_CHARS", 600)
    words = " ".join(f"а{i}配置б" for i in range(20))
    model = FakeModel({"replacements": []})
    outcome = fix(words, model)
    payload = json.loads(model.payloads[0])
    assert len(model.payloads[0]) <= 600
    assert len(payload["fragments"]) < 20
    assert outcome.skipped == 20 - len(payload["fragments"])


def test_payload_hard_limit_single_fragment_shrinks_context(monkeypatch):
    from language_guard import repair as repair_mod

    monkeypatch.setattr(repair_mod, "MAX_PAYLOAD_CHARS", 400)
    model = FakeModel({"replacements": []})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert len(model.payloads[0]) <= 400
    assert len(json.loads(model.payloads[0])["fragments"]) == 1
    assert outcome.skipped == 0


def test_payload_hard_limit_impossible_fit_sends_nothing(monkeypatch):
    from language_guard import repair as repair_mod

    monkeypatch.setattr(repair_mod, "MAX_PAYLOAD_CHARS", 50)  # below any payload
    model = FakeModel({"replacements": []})
    outcome = fix("Это нормаль正常ный ответ", model)
    assert model.payloads == []
    assert outcome.skipped == 1
    assert outcome.status == STATUS_UNCHANGED


def test_redaction_inflating_payload_aborts():
    def redact(t):
        if t.startswith("{"):  # the serialized payload: inflate it
            return t + "«redacted:sk-very-long-secret-marker»" * 400
        return t  # fragments stay unchanged

    model = FakeModel({"replacements": []})
    outcome = fix("Это нормаль正确ный ответ", model, redact=redact)
    assert outcome.status == STATUS_FAILED
    assert outcome.error_category == "payload_too_large"
    assert model.payloads == []


# --- error categories --------------------------------------------------------------


def test_error_category_permission_error_beats_oserror():
    from language_guard.repair import _error_category

    assert _error_category(PermissionError("trust gate")) == "forbidden"
    assert _error_category(TimeoutError("t")) == "timeout"
    assert _error_category(ConnectionError("c")) == "network"


# --- total timeout with a fake clock ------------------------------------------------


def test_budget_exhaustion_stops_retries(monkeypatch):
    from language_guard import repair as repair_mod

    clock = {"now": 0.0}

    def fake_monotonic():
        return clock["now"]

    monkeypatch.setattr(repair_mod.time, "monotonic", fake_monotonic)

    def slow_call(payload, timeout=None):
        clock["now"] += 10.0  # each attempt eats the whole 10s budget
        raise TimeoutError("slow")

    outcome = fix("Это нормаль正常ный ответ", slow_call, max_attempts=3, total_timeout=10.0)
    assert outcome.llm_calls == 1  # no retry: budget exhausted
    assert outcome.error_category == CATEGORY_TIMEOUT
    assert outcome.status == STATUS_FAILED
