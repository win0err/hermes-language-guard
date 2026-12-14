"""Detection of corrupted "mixed" words, plus protected spans.

A mixed word is a word with Han (Chinese) characters embedded *inside* it —
a Han run with Latin/Cyrillic letters on both sides:
``нормаль正常ный``, ``configura配置tion``. That sandwich shape is the
signature of tokenizer-level language bleed; no human or healthy model
writing produces it.

Legitimate multilingual text never has this shape, so it needs no
allowlists: ``GLM模型`` (Han glued at the word edge), ``Слово 猫 означает
кошка`` (standalone Han word), ``测试API接口`` (Latin inside Han) all pass
untouched. Runs that contain kana are always left alone — kanji + kana
mixing *is* Japanese, so ``A型Bの分類`` passes too.

Also here: protected spans (fenced/inline code, URLs, block quotes) that the
repair step must never modify — extracted conservatively, always on.

Pure Python (``regex`` only), no Hermes imports.
"""

from __future__ import annotations

from dataclasses import dataclass

import regex

Span = tuple[int, int]


@dataclass(frozen=True)
class Finding:
    """One mixed word. ``text[start:end] == text`` for the scanned string."""

    start: int
    end: int
    text: str


# A word: run of word characters plus intra-word hyphen/apostrophes.
# Whitespace, punctuation and emoji delimit words.
_WORD_RUN = regex.compile(r"[\w\-\u2019\']+")
_HAN_ANY = regex.compile(r"\p{Script=Han}")
_HAN_RUN = regex.compile(r"\p{Script=Han}+")
_LETTER = regex.compile(r"[\p{Script=Latin}\p{Script=Cyrillic}]")
_CYRILLIC_LETTER = regex.compile(r"\p{Script=Cyrillic}")
_LATIN_LETTER = regex.compile(r"\p{Script=Latin}")
# A run containing kana is a real Japanese word (kanji + kana mixing is how
# Japanese is written) — never a corruption candidate, even when a kanji run
# sits between Latin letters (「A型Bの分類」).
_KANA_ANY = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")

# Inline code: N backticks ... N backticks (single line, no backticks inside).
_INLINE_CODE = regex.compile(r"(`+)([^`\n]+?)\1")
# URLs with a scheme, www-prefixed, and markdown autolinks <http...>.
_URL = regex.compile(
    r"<(https?://[^\s<>]+)>|(?:https?://|www\.)[^\s<>\x22\x27)\\]+", regex.IGNORECASE
)
# Block quotation lines: "> quoted text".
_QUOTE_LINE = regex.compile(r"^[ \t]*>[^\n]*", regex.MULTILINE)


def find_mixed_words(text: str) -> list[Finding]:
    """Return every mixed word in ``text`` (Han inside a Latin/Cyrillic word)."""
    if not isinstance(text, str):
        raise TypeError(f"detector expects str, got {type(text).__name__}")
    # Fast path: one scan rejects the overwhelmingly common "no Han at all".
    if not _HAN_ANY.search(text):
        return []

    findings: list[Finding] = []
    for match in _WORD_RUN.finditer(text):
        run = match.group()
        if not _HAN_ANY.search(run):
            continue
        if _KANA_ANY.search(run):
            continue  # a Japanese word (kanji + kana), not a corruption
        letters = [m.start() for m in _LETTER.finditer(run)]
        if not letters:
            continue
        sandwiched = any(
            any(p < h.start() for p in letters) and any(p >= h.end() for p in letters)
            for h in _HAN_RUN.finditer(run)
        )
        if sandwiched:
            findings.append(Finding(match.start(), match.end(), run))
    return findings


def protected_spans(text: str) -> list[Span]:
    """Merged, sorted spans the repair step must never touch."""
    spans: list[Span] = []
    spans.extend(_fenced_code_spans(text))
    spans.extend((m.start(), m.end()) for m in _INLINE_CODE.finditer(text))
    for m in _URL.finditer(text):
        spans.append((m.start(1), m.end(1)) if m.group(1) is not None else (m.start(), m.end()))
    spans.extend((m.start(), m.end()) for m in _QUOTE_LINE.finditer(text))
    return _merge_spans(spans)


def is_protected(start: int, end: int, spans: list[Span]) -> bool:
    """True if [start, end) overlaps any protected span."""
    return any(start < s_end and s_start < end for s_start, s_end in spans)


def dominant_reply_language(text: str) -> str:
    """Rough language hint for the repair prompt, from a letter-script census."""
    if not text:
        return "unknown"
    cyrillic = len(_CYRILLIC_LETTER.findall(text))
    latin = len(_LATIN_LETTER.findall(text))
    han = len(_HAN_ANY.findall(text))
    if han > (cyrillic + latin):
        return "Chinese"
    if cyrillic >= latin:
        return "Russian" if cyrillic else ("English" if latin else "unknown")
    return "English"


def letter_scripts(word: str) -> frozenset[str]:
    """Scripts of the Latin/Cyrillic letters present in ``word`` (Han ignored).

    This is the local, per-word source of truth for what a replacement may
    look like: the intact letters of a corrupted word define its scripts,
    not any reply-level language guess.
    """
    scripts = set()
    if _LATIN_LETTER.search(word):
        scripts.add("Latin")
    if _CYRILLIC_LETTER.search(word):
        scripts.add("Cyrillic")
    return frozenset(scripts)


# --- internals ---------------------------------------------------------------


def _fenced_code_spans(text: str) -> list[Span]:
    """``` / ~~~ fenced blocks; an unterminated fence protects to end."""
    spans: list[Span] = []
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        fence_char = next((ch for ch in ("`", "~") if stripped.startswith(ch * 3)), None)
        if fence_char is None:
            i += 1
            continue
        depth = len(stripped) - len(stripped.lstrip(fence_char))
        end_line = None
        for j in range(i + 1, len(lines)):
            closer = lines[j].strip()
            if closer and set(closer) == {fence_char} and len(closer) >= depth:
                end_line = j
                break
        if end_line is None:
            spans.append((offsets[i], len(text)))
            break
        spans.append((offsets[i], offsets[end_line] + len(lines[end_line])))
        i = end_line + 1
    return spans


def _merge_spans(spans: list[Span]) -> list[Span]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[Span] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged
