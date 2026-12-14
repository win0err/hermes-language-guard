"""Benchmark: detection and full-pipeline overhead (no real LLM — a fake
model returns instantly, so the numbers show the plugin's own cost only).

Run:  python3 bench/benchmark.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from language_guard import detector, repair  # noqa: E402

RU = (
    "Вот довольно обычный абзац ответа ассистента: пара предложений о "
    "контейнерах, Podman-профиле и конфигурации. "
)
EN = (
    "This is a fairly ordinary assistant reply paragraph: a couple of "
    "sentences about containers, the Podman profile and configuration. "
)
CJK = "Слово 猫 означает кошку, станция 新宿 находится в Токио, и это нормальный текст. "


def bench(fn, n=50):
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return min(samples), statistics.median(samples)


def corrupted(n_words, filler_len):
    words = [f"а{i}配置б" for i in range(n_words)]
    filler = (RU + EN + CJK) * (filler_len // len(RU + EN + CJK) + 1)
    return filler + " " + " ".join(words)


def main():
    cases = {
        "short clean (~0.3 KiB)": (RU + EN + CJK)[:300],
        "10 KiB clean": (RU + EN + CJK) * 16,
        "50 KiB clean (research)": (RU + EN + CJK) * 80,
        "10 KiB, 10 mixed words": corrupted(10, 9000),
    }

    print(f"{'case':32} {'min':>10} {'median':>10}")
    print("-" * 56)
    for name, text in cases.items():
        lo, med = bench(lambda t=text: detector.find_mixed_words(t))
        print(f"{name:32} {lo:8.2f}ms {med:8.2f}ms")

    # Full pipeline (detect + protected spans + repair with instant fake model).
    text = corrupted(10, 9000)
    findings = detector.find_mixed_words(text)
    spans = detector.protected_spans(text)
    actionable = [f for f in findings if not detector.is_protected(f.start, f.end, spans)]

    def payload_aware_model(payload):
        data = json.loads(payload)
        return json.dumps(
            {
                "replacements": [
                    {"id": frag["id"], "replacement": f"word{frag['id']}"}
                    for frag in data["fragments"]
                ]
            },
            ensure_ascii=False,
        )

    lo, med = bench(lambda: repair.repair_text(text, actionable, call_model=payload_aware_model))
    print(f"{'10 KiB, full repair pipeline':32} {lo:8.2f}ms {med:8.2f}ms")

    # LLM-call accounting: clean replies must cost zero calls.
    clean_calls = []

    def counting_model(payload):
        clean_calls.append(payload)
        return '{"replacements": []}'

    for sample in (cases["short clean (~0.3 KiB)"], cases["10 KiB clean"]):
        fs = detector.find_mixed_words(sample)
        repair.repair_text(sample, fs, call_model=counting_model)
    print(f"\nextra LLM calls for clean replies: {len(clean_calls)} (expected 0)")


if __name__ == "__main__":
    main()
