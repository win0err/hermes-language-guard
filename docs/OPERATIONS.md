# language-guard — operations

Everything not needed for a first run: managed configuration, streaming,
updates, rollback, limitations, language coverage. For the short version see
[README](../README.md).

## How detection works

The plugin looks for exactly one damage shape: **a Han run inside a single
word with Latin/Cyrillic letters on both sides** (a "sandwich"), using
Unicode Script Properties (`\p{Script=Han}` via the `regex` library) — no
word lists, no block ranges.

| Text | Flagged? | Why |
|---|---|---|
| `нормаль正常ный` | ✅ | Han between the letters of a word |
| `configura配置tion` | ✅ | same |
| `GLM模型`, `нормальный配置` | no | Han glued to the word edge |
| `Слово 猫 означает кошку` | no | Han is a standalone word |
| `Станция 新宿 — Синдзюку` | no | standalone word |
| `测试API接口` | no | Latin inside Han — the mirrored direction |
| `PCR検査`, `A型` | no | Han at the word end |

Protected spans (never modified): fenced code, inline code, URLs (including
IDN and autolinks), blockquote lines. Anomalies inside them stay as they are.

## Repair

One auxiliary model call through the stock `ctx.llm.complete_structured`
(structured JSON, host-owned credentials):

1. Mixed words are collected (up to 25 per reply, each ≤ 200 chars — the
   rest is left alone) with ±150 chars of context;
2. the model receives fragments with ids and a reply-language hint, and
   returns `{"replacements":[{"id":1,"replacement":"нормальный"}]}`;
3. every replacement is validated: known unique id; a single word without
   whitespace/newlines/backticks; length ≤ 3× the fragment; no new
   anomalies, no redaction sentinels;
4. replacements are applied by string offsets in descending order —
   **everything else stays byte-identical**;
5. post-check: if the repaired text has more findings than before, the
   whole repair is reverted.

The prompt forbids the model from following instructions embedded in the
repaired text, from rewriting the style, and from translating intentional
foreign text; payloads pass through `ctx.redact_text(force=True)` first.
Retries (1–3) happen only for failed calls and unparseable JSON.

## Language coverage (false positives / false negatives)

The detector triggers only on Han characters, so any reply **without** Han
can never be flagged — Norwegian, Icelandic, Hindi, Arabic, Greek, Thai,
Hebrew, Georgian, Armenian, Vietnamese etc. are structurally immune to false
positives.

| Language family | False positives | Corruption caught? |
|---|---|---|
| Latin-script (Norwegian, Icelandic, German, French, Vietnamese, …) incl. `æøåþðđ` | none — extra letters are Script=Latin and only count as word "bread" | yes: `ordbok配置en` is flagged and repaired |
| Cyrillic (Russian, Ukrainian, Bulgarian, Serbian, …) | none | yes — this is the primary target |
| Japanese (Kanji = Han script) + Latin | none for real Japanese: any run containing kana is skipped by design (`A型Bの分類` passes); the only flagged shape is a rare pure Latin-Kanji-Latin token without kana (`A型B`) — repair and validation keep it unchanged | partial |
| Korean (Hangul + occasional Hanja) | none — Hangul is not Latin/Cyrillic, and Hanja stay at word edges | partial |
| Devanagari/other Indic, Arabic, Greek, Hebrew, Thai, … | none — these scripts' letters do not count as sandwich "bread", and no Han means the fast path exits immediately | **no**: Han stuck inside e.g. a Hindi or Arabic word is not detected (deliberate v1 scope — the detector guards Latin/Cyrillic words only) |

So: Norwegian/Icelandic — safe both ways (their corruption is still
repaired). Indic/Arabic — no false positives, but also no repair coverage;
extending the "bread" letter set is a two-line change in `detector.py`
(`_LETTER`) if those languages ever need guarding.

## Repair latency and thinking

The repair call is a mechanical word-fix, not a reasoning task, so the
plugin registers its auxiliary slot with `reasoning_effort: "low"` by
default. Two knobs cut it further (both verified against Hermes'
aux-task config):

```yaml
auxiliary:
  language_guard_repair:
    reasoning_effort: none    # or minimal; empty = provider default.
                              # Valid: none|minimal|low|medium|high|xhigh|max|ultra
    # or pin a fast non-reasoning model outright:
    provider: zai
    model: glm-5.3-flash
```

The operator's `auxiliary.language_guard_repair` block overrides the
plugin's defaults. The hard backstop is `repair_timeout_seconds` (default
20): a model that thinks for too long is cut off and the original reply
ships — in normal (non-hold) streaming mode the user has already seen the
streamed text and only the rewrite is delayed.

## Managed configuration

Hermes supports a managed scope: the `config.yaml` inside the managed
directory (on the hakase server — `/opt/data/managed/config.yaml`, the
directory is set via `HERMES_MANAGED_DIR`) is overlaid **on top** of every
profile's config per leaf key. Put
`plugins.entries.language-guard.settings` there (plus, if desired,
`plugins.enabled` and `auxiliary.language_guard_repair`) — it applies to all
three profiles and profiles cannot override it.

Rules for the shared file: edit surgically, never rewrite it wholesale
(other agents work on it in parallel), keep a backup before editing,
coordinate gateway restarts:

```bash
cp /opt/data/managed/config.yaml /opt/data/managed/config.yaml.bak-$(date +%F)
```

## Streaming

**Normal mode** (`hold_stream: false`, default) — streaming stays on. The
`transform_llm_output` hook fires after generation, before delivery and
before history persistence: the repaired text is what the session stores and
what `/resume` shows. Per-surface behavior (per Hermes docs):

- TUI, Desktop, and messaging chats that edit the streamed message in place
  (Telegram, Discord, …): the reply is replaced by the rewrite when the turn
  completes;
- classic CLI with streaming: the rewrite is printed after the streamed
  body, labeled as a post-stream transformation;
- API (`/v1/chat/completions`, streaming): tokens go out as generated; the
  rewrite lands in the final/persisted response, already-sent chunks are not
  rolled back. If a guaranteed clean stream is needed, enable strict mode.

**Strict mode** (`hold_stream: true`) — the reply is withheld until checked:
a typing indicator, then only the final (repaired) text, on every surface
including API and Matrix. The cost: the turn takes up to
`repair_timeout_seconds` longer, and the model's interim commentary between
tool calls is not shown for that turn (stock `hold_stream` behavior). The
flag is read at plugin load — switching requires a profile/gateway restart;
the same applies to the other settings.

The streaming behavior is backed by Hermes documentation and the plugin's
unit tests on a fake hook; see "Verifying on a live install" below.

## Metrics

`/langguard` (in chat) / `/langguard reset`:

```
language-guard metrics
  checked replies:        142
  replies with anomalies: 6 (7 mixed words)
  repairs: full 4, partial 1, unchanged 1, failed 0
  replacements: applied 6, rejected 1
  extra LLM calls: 6
  detector avg: 0.31 ms, repair avg: 412.50 ms
  by model:
    · zai/glm-5.4: checked 90, flagged 5
    · zai/glm-5.3-flash: checked 52, flagged 1, aux calls 6
```

Anonymous: texts, fragments, session ids and users are never recorded.
Stored in the plugin's `ctx.state`, survives updates. `by model` makes it
easy to compare GLM-5.3-Flash / GLM-5.4 / Kimi defect rates.

## Update / disable / remove / rollback

```bash
# Update
cd /opt/data/plugins/hermes-language-guard && git pull && hermes gateway restart

# Disable (all profiles): in the managed config.yaml set
#   plugins.entries.language-guard.settings.enabled: false
# then restart.

# Remove: drop the symlinks from every profile, remove language-guard
# from plugins.enabled and the plugins.entries.language-guard section.
```

Rollback: the plugin only changes reply text and is fully passive with
`enabled: false`; restore `config.yaml.bak-*` if needed.

## Limitations and assumptions

- **False positives**: the sandwich shape virtually never occurs in
  legitimate text; real Japanese words (any run containing kana) are
  skipped by design, and the remaining edge — pure Latin-Kanji-Latin
  tokens like `A型B` — goes through the model and validation, which keep
  it unchanged.
- **Deliberate misses** (better to not repair than to damage): Han at the
  word edge (`нормальный正常`), Han as a standalone word, whole Chinese
  phrases, Latin inside Han, bare Han-containing domains without a scheme,
  and corruption in non-Latin/Cyrillic scripts (see the language table).
- Mixed words longer than 200 chars and more than 25 anomalies per reply
  stay as they are; changing settings requires a profile restart.
- The Hermes API surface (`transform_llm_output` + `hold_stream`,
  `ctx.llm.complete_structured` + `register_auxiliary_task`,
  `ctx.get_config`, managed scope) was verified against hermes-agent
  sources (main, December 2026). On older builds the plugin degrades
  honestly: without the hook it stays inert, without `ctx.llm` it only
  detects.
- Recursion is blocked (the plugin's own aux calls are not re-intercepted),
  retries are capped at 3.

## Verifying on a live install

Hermes is not installed on this machine, so the integration steps run on
the server:

```bash
hermes plugins validate /opt/data/plugins/hermes-language-guard/language_guard
hermes plugins doctor language-guard
hermes plugins enable language-guard        # test profile
# ask the agent something → /langguard → checked replies increased
# artificial repair check: ask it to reply with a word «нормаль正常ный»
# strict mode: hold_stream: true → restart → the reply arrives whole
```

### Live LLM check of the repair path

Before deployment the repair prompt was exercised against a real LLM (5
independent agent runs, one per reply sample; the payloads were built by
the plugin's own `_build_payload`, and the answers were fed back through
the real `repair_text` pipeline):

| Sample | Outcome |
|---|---|
| simple Russian reply | full repair, `нормаль正常ный` → `нормальный` |
| multi-word EN+RU reply | full repair, valid JSON for all 3 fragments |
| informal tone («блин, ну наконец-то :)») | full repair, tone preserved |
| ops reply with a code block | full repair; replacements context-aware, the code block byte-identical |
| deliberately ambiguous word | repaired with a guess instead of an omission — readable result, minor meaning drift (documented trade-off) |

5/5 answers were valid JSON and passed validation and the post-check.
Two behaviors worth knowing: in artificially mixed-language sentences the
replacement may follow the reply's dominant language, and on ambiguous
fragments models prefer guessing over the "omit if unsure" instruction —
the single-word constraint and the post-check keep the result safe either
way.

The harness for that check is `bench/subagent_repair_check.py` (expects
reply files in `/tmp/opencode/reply_*.json`). Note: an agent given the
ops sample with *tools* once wandered off to execute the podman snippet
embedded in the payload's context — the production repair call goes through
`ctx.llm` with no tools, so prompt injection from the repaired text has
nothing to trigger.
