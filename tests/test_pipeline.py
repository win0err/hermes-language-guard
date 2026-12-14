"""Full-pipeline tests: detector -> protected spans -> repair, mixing
protected and repairable anomalies in one reply (no Hermes involved).
"""

from __future__ import annotations

import json

from language_guard import detector, repair
from language_guard.repair import STATUS_FULL, STATUS_UNCHANGED


class Reply:
    def __init__(self, mapping):
        self.mapping = mapping
        self.payloads = []

    def __call__(self, payload: str, timeout: float | None = None):
        self.payloads.append(payload)
        return json.dumps(self.mapping, ensure_ascii=False)


def run_pipeline(text, model):
    findings = detector.find_mixed_words(text)
    spans = detector.protected_spans(text)
    actionable = [f for f in findings if not detector.is_protected(f.start, f.end, spans)]
    return findings, repair.repair_text(text, actionable, call_model=model)


def test_code_markdown_url_quote_and_prose_in_one_reply():
    text = (
        "Вот решение:\n\n"
        "```yaml\n"
        "container: нормаль正常ный\n"
        "```\n\n"
        "Используй `podman配置run` и ссылку https://ex配置ample.com/docs,\n"
        "> цитата с нор配置мой внутри\n\n"
        "а в обычном тексте слово реш策ение нужно исправить."
    )
    reply = Reply({"replacements": [{"id": 1, "replacement": "решение"}]})
    findings, outcome = run_pipeline(text, reply)

    # Everything was detected…
    assert len(findings) >= 5
    # …but only the prose fragment reached the model.
    (payload,) = reply.payloads
    fragments = json.loads(payload)["fragments"]
    assert [f["text"] for f in fragments] == ["реш策ение"]
    assert outcome.status == STATUS_FULL
    # Protected regions survive byte-for-byte.
    assert "container: нормаль正常ный" in outcome.text
    assert "`podman配置run`" in outcome.text
    assert "https://ex配置ample.com/docs" in outcome.text
    assert "нор配置мой" in outcome.text
    assert "а в обычном тексте слово решение нужно исправить." in outcome.text


def test_clean_reply_end_to_end():
    text = (
        "Обычный ответ с кодом `ls -la`, ссылкой https://example.com и "
        "китайским словом 猫. Всё чисто."
    )
    reply = Reply({"replacements": [{"id": 1, "replacement": "x"}]})
    findings, outcome = run_pipeline(text, reply)
    assert findings == []
    assert reply.payloads == []
    assert outcome.status == STATUS_UNCHANGED
    assert outcome.text == text


def test_only_protected_anomalies_mean_no_llm_call():
    text = "Код: `нормаль正常ный` и всё."
    reply = Reply({"replacements": [{"id": 1, "replacement": "нормальный"}]})
    findings, outcome = run_pipeline(text, reply)
    assert len(findings) == 1
    assert reply.payloads == []
    assert outcome.text == text


def test_many_anomalies_single_call():
    words = " ".join(f"a{i}配置b" for i in range(10))
    reply = Reply({"replacements": [{"id": i, "replacement": f"word{i}"} for i in range(1, 11)]})
    _findings, outcome = run_pipeline(words, reply)
    assert len(reply.payloads) == 1
    assert outcome.status == STATUS_FULL
    assert outcome.text == " ".join(f"word{i}" for i in range(1, 11))
