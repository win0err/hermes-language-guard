"""Detector tests: the detection matrix plus protected spans."""

from __future__ import annotations

import pytest

from language_guard.detector import (
    Finding,
    dominant_reply_language,
    find_mixed_words,
    is_protected,
    protected_spans,
)


def flagged_words(text):
    return [f.text for f in find_mixed_words(text)]


def span_texts(text, spans):
    return [text[s:e] for s, e in spans]


# --- clean text: never flagged -------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Это совершенно нормальный ответ",
        "Это нормальный ответ, и он довольно подробный.",
        "This is a perfectly normal English answer.",
        "Смешанный ru/en answer — это нормально, Podman-контейнер тоже.",
        "Установи Home Assistant",
        "Настрой Podman-контейнер",
        "GLM-5.4",
        "Слово 猫 означает кошку",
        "Станция 新宿 находится в Токио",
        "Слово 猫 переводится как «кошка».",
        "Станция 新宿 — это Синдзюку.",
        "В японском есть выражение ありがとう.",
        "В китайском техническом тексте встречается GLM模型.",
        "Unicode позволяет использовать переменную 变量.",
        "Индекс A股 вырос сегодня.",  # Latin glued before Han, no sandwich
        "PCR検査を受けた。",  # Japanese: Latin + Kanji + Kana
        "한국어를 공부합니다. 한국어 많이 배웠어.",  # Korean Hangul
        "vitaminC含量很高",  # Latin before Han at word end
        "3D打印很方便",
        "今天天气很好，我们去公园。",
        "私は新宿駅へ行きます",
        "Отлично! 🎉 Так держать 😊",
        "Первое слово нормальный и второе слово correct в одном ответе.",
        "",
        "   \n\t  ",
    ],
)
def test_clean_text(text):
    assert flagged_words(text) == []


# --- corrupted text: flagged ---------------------------------------------


@pytest.mark.parametrize(
    "text,word",
    [
        ("Это нормаль正常ный ответ", "нормаль正常ный"),
        ("Нужно пере配置строить контейнер", "пере配置строить"),
        ("Use the configura配置tion file", "configura配置tion"),
        ("Это хорошее реш策ение", "реш策ение"),
        ("норма配置ль", "норма配置ль"),  # single letter after the Han run
    ],
)
def test_corrupted_text(text, word):
    assert flagged_words(text) == [word]


def test_single_letter_sandwich():
    # One letter on either side is enough — h.end() is exclusive, so the
    # letter immediately after the Han run must count.
    assert flagged_words("н配置л") == ["н配置л"]
    assert flagged_words("c配置d") == ["c配置d"]


def test_multiple_anomalies():
    text = "Первое слово нор配置мальное, second word is rep配置aired here."
    findings = find_mixed_words(text)
    assert [f.text for f in findings] == ["нор配置мальное", "rep配置aired"]


def test_cyrillic_and_latin_around_one_han_run():
    # One mixed word, regardless of which script is on which side.
    assert flagged_words("абв配置abc") == ["абв配置abc"]


# --- shape edge cases ------------------------------------------------------


def test_han_at_word_edges_not_flagged():
    assert flagged_words("配置нормальный нормальный配置 GLM模型 模型GLM") == []


def test_latin_inside_han_not_flagged():
    # Latin embedded inside a Han word (Chinese text) — a different class,
    # deliberately not detected.
    assert flagged_words("测试API接口") == []


def test_kana_around_han_not_flagged():
    assert flagged_words("テスト配置テスト") == []


def test_digits_do_not_make_sandwich():
    assert flagged_words("GLM模型4 v2配置0") == []


@pytest.mark.parametrize(
    "text,word",
    [
        ("по-配置русски", "по-配置русски"),  # hyphen keeps the word whole
        ("ка图кой-то", "ка图кой-то"),
        ("don图't worry", "don图't"),
        ("сл2配置2во", "сл2配置2во"),  # letters beyond digits still count
    ],
)
def test_intra_word_punctuation(text, word):
    assert flagged_words(text) == [word]


def test_han_extension_b_detected():
    # U+20000 (CJK Extension B) — beyond the BMP range U+4E00–U+9FFF.
    assert flagged_words("норма\U00020000ный") == ["норма\U00020000ный"]


def test_han_compatibility_ideograph_detected():
    # U+F900 (CJK Compatibility Ideographs).
    assert flagged_words("слово\uf900тут") == ["слово\uf900тут"]


def test_combining_marks_counted_inside_word():
    # U+0301 combining acute accent: marks are part of the word run.
    assert flagged_words("сло\u0301配置во") == ["сло\u0301配置во"]


def test_offsets_match_python_string():
    text = "Это нормаль正常ный ответ"
    (finding,) = find_mixed_words(text)
    assert isinstance(finding, Finding)
    assert text[finding.start : finding.end] == finding.text


def test_extremely_long_clean_text():
    assert flagged_words("обычный текст " * 20000) == []


def test_non_string_raises():
    with pytest.raises(TypeError):
        find_mixed_words(b"bytes not allowed")  # type: ignore[arg-type]


# --- language coverage -----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # Latin-script languages: extra letters (æøåþðđâ) are Script=Latin and
        # only ever count as word "bread" — pure replies contain no Han at all.
        "Ordene æøå er helt vanlige norske bokstaver, og dette er en vanlig setning.",
        "Feng shui handler om qi og balanse i hjemmet.",
        "Þetta er venjuleg íslensk setning með þ, ð og á.",
        "Đây là một câu tiếng Việt hoàn toàn bình thường.",
        # Devanagari, Arabic, Greek: no Han and no Latin/Cyrillic word mixing —
        # the fast path exits before any word is scanned.
        "यह एक सामान्य हिंदी वाक्य है।",
        "मैंने GLM मॉडल इस्तेमाल किया।",
        "कल मुझे चीनी शब्द 猫 समझाया गया।",
        "هذه جملة عربية عادية تماماً.",
        "النموذج GLM جيد جداً.",
        "Αυτή είναι μια κανονική ελληνική πρόταση.",
        # Korean (Hangul + Hanja at word edges) and Japanese (Kanji + Latin).
        "한국어를 공부합니다. 漢字 교육은 어려워요.",
        "PCR検査を受けた。Windows対応のソフトです。",
    ],
)
def test_other_languages_no_false_positives(text):
    assert flagged_words(text) == []


@pytest.mark.parametrize(
    "text,word",
    [
        # Latin-script languages get the same protection as Russian/English:
        # corruption inside their words is flagged and repaired.
        ("Ordboken forklarer ordbok配置en godt.", "ordbok配置en"),
        ("Þetta er ven配置uleg íslensk setning.", "ven配置uleg"),
        ("Đây là câu配置nói bình thường.", "câu配置nói"),
    ],
)
def test_latin_script_corruption_detected(text, word):
    assert flagged_words(text) == [word]


def test_indic_and_arabic_corruption_documented_miss():
    # Documented false negative: Han inside a Devanagari or Arabic word is
    # outside v1 scope (those scripts' letters do not count as sandwich
    # "bread"). No false positive either — the text is left untouched.
    assert flagged_words("यह सामान्य配置शब्द है।") == []
    assert flagged_words("هذه جملة配置عربية عادية.") == []


def test_japanese_kanji_between_latin_rare_edge():
    # Kana-containing runs are real Japanese words — never flagged, even
    # when a kanji run sits between Latin letters.
    assert flagged_words("A型Bの分類") == []
    assert flagged_words("AB型O型の血液型分類") == []
    # The one remaining edge: pure Latin-Kanji-Latin tokens with no kana
    # (「A型B」-style classification strings). Rare; repair and validation
    # keep such words unchanged in practice.
    assert flagged_words("A型B") == ["A型B"]


# --- language hint ---------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Привет, как дела?", "Russian"),
        ("Hello there, general Kenobi", "English"),
        ("今天天气很好", "Chinese"),
        ("Слово 猫 означает кошку", "Russian"),
        ("GLM模型 is big", "English"),
        ("", "unknown"),
    ],
)
def test_dominant_reply_language(text, expected):
    assert dominant_reply_language(text) == expected


# --- protected spans -------------------------------------------------------


def test_fenced_code_block_protected():
    text = "before\n```python\nнормаль正常ный = 1\n```\nafter"
    spans = protected_spans(text)
    assert any("нормаль正常ный" in text[s:e] for s, e in spans)
    assert any(text[s:e].startswith("```python") for s, e in spans)


def test_fenced_tilde_block_protected():
    text = "text\n~~~\ncorrupted配置word\n~~~\nend"
    assert any("corrupted配置word" in t for t in span_texts(text, protected_spans(text)))


def test_unterminated_fence_protects_to_end():
    text = "intro\n```\nнормаль正常ный без закрытия"
    assert (6, len(text)) in protected_spans(text)


def test_inline_code_protected():
    text = "Вот `нормаль正常ный` пример"
    assert "`нормаль正常ный`" in span_texts(text, protected_spans(text))


def test_double_backtick_inline_code():
    text = "a ``code配置span`` b"
    assert "``code配置span``" in span_texts(text, protected_spans(text))


def test_urls_protected():
    text = "См. https://ex配置ample.com/doc и www.si配置te.ru/page — всё тут."
    covered = span_texts(text, protected_spans(text))
    assert "https://ex配置ample.com/doc" in covered
    assert "www.si配置te.ru/page" in covered


def test_markdown_autolink_protected():
    text = "Go <https://ex配置ample.com/a> now"
    assert "https://ex配置ample.com/a" in span_texts(text, protected_spans(text))


def test_markdown_link_destination_protected():
    text = "[docs](https://ex配置ample.com/docs) — читай"
    assert any("https://ex配置ample.com/docs" in t for t in span_texts(text, protected_spans(text)))


def test_blockquote_protected():
    text = "> нормаль正常ный в цитате\nнормаль正常ный вне цитаты"
    covered = span_texts(text, protected_spans(text))
    assert "> нормаль正常ный в цитате" in covered
    assert "вне цитаты" not in "".join(covered)


def test_fenced_block_inside_blockquote():
    text = "> цитата\n> ```\n> 配置код\n> ```\nнормаль正常ный"
    blob = "".join(span_texts(text, protected_spans(text)))
    assert "配置код" in blob


def test_is_protected_overlap():
    spans = [(10, 20)]
    assert is_protected(12, 18, spans)
    assert is_protected(5, 12, spans)
    assert is_protected(18, 25, spans)
    assert not is_protected(0, 10, spans)
    assert not is_protected(20, 30, spans)
