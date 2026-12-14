"""Validate subagent repair replies through the real plugin pipeline.

Each reply file contains what a "repair model" answered to the plugin's
exact prompt + payload. This runs it through repair_text (parse, validate,
apply, post-check) exactly as the hook would.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from language_guard import detector, repair

CASES = {
    "A": "Это нормаль正常ный ответ, всё работает.",
    "B": (
        "Use the configura配置tion file, then пере配置строить "
        "the container and check the реш策ение."
    ),
    "C": "блин, ну наконец配置-то :) погнали",
    "D": (
        "Запускаем так:\n\n```bash\npodman run -d --name myapp myapp:latest\n```\n\n"
        "После этого нужно пере配置строить конфигурацию, проверь файла配置й "
        "и перезапусти сервис. Если увидишь ошибку сегмента配置ции — глянь логи."
    ),
    "E": "Тут вот это配置слово вообще непонятно, что имелось в виду.",
}


def main() -> None:
    for name, text in CASES.items():
        reply_file = Path(f"/tmp/opencode/reply_{name}.json")
        print(f"=== CASE {name} ===")
        if not reply_file.exists():
            print("  reply file missing\n")
            continue
        raw = reply_file.read_text(encoding="utf-8")
        print(f"  raw reply: {raw.strip()[:200]!r}")

        findings = detector.find_mixed_words(text)
        spans = detector.protected_spans(text)
        actionable = [f for f in findings if not detector.is_protected(f.start, f.end, spans)]
        outcome = repair.repair_text(
            text, actionable, call_model=lambda payload, timeout=None, raw=raw: raw
        )

        print(f"  status: {outcome.status}  (fragments: {[f.text for f in actionable]})")
        for item in outcome.applied:
            print(f"  APPLIED  {item.fragment.text!r} -> {item.replacement!r}")
        for item in outcome.rejected:
            print(f"  REJECTED {item.fragment.text if item.fragment else '?'!r}: {item.reason}")
        if outcome.error:
            print(f"  error: {outcome.error}")
        print(f"  result: {outcome.text!r}")
        print()


if __name__ == "__main__":
    main()
