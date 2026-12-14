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
   rest is left alone) with a hard-capped context (±150 chars, total
   context budget across fragments, payload ceiling 8000 chars enforced
   by dropping trailing fragments and, post-redaction, by refusing to
   send — word-boundary snapping cannot bypass the budget);
2. the model receives fragments with ids and the scripts of their intact
   letters — the only language hints, deliberately local so the model
   cannot drift into translating — and returns
   `{"replacements":[{"id":1,"replacement":"нормальный"}]}`;
3. every replacement is validated: known unique id; a single plain word
   (letters/marks/digits/hyphen/apostrophe only — no markdown, URLs,
   emoji, control chars, redaction sentinels); written only in the scripts
   of the fragment's intact letters (no Han at all, no third scripts);
   length ≤ 3× the fragment; no new anomalies;
4. replacements are applied by string offsets in descending order —
   **everything else stays byte-identical**;
5. post-check: if the repaired text has more findings than before, the
   whole repair is reverted.

The prompt forbids the model from following instructions embedded in the
repaired text, from rewriting the style, and from translating intentional
foreign text; payloads pass through `ctx.redact_text(force=True)` first.
Redaction is fail-closed: if `redact_text` is unavailable or raises,
nothing is sent to the model (the reply itself still ships unchanged).
Retries (1–3) happen only for failed calls and unparseable JSON, and the
whole repair — all attempts — is bounded by `repair_timeout_seconds`
(each attempt receives the remaining budget, and retries stop once the
budget is spent). One honest caveat: each call carries its timeout to the
host, which applies it to the request — but a provider that ignores the
timeout can overrun a single call; the plugin cannot preempt that
in-process without abandoning the call in a thread, which v1 deliberately
does not do. Failures are recorded as categories (`timeout`, `network`,
`invalid_reply`, `forbidden`, `provider_error`, `replacements_rejected`,
`post_check_failed`, `redaction_unavailable`, `payload_too_large`), never
as raw provider exception text — in metrics and in logs alike.

## Language coverage (false positives / false negatives)

The detector triggers only on Han characters, so any reply **without** Han
can never be flagged — Norwegian, Icelandic, Hindi, Arabic, Greek, Thai,
Hebrew, Georgian, Armenian, Vietnamese etc. are structurally immune to false
positives.

| Language family | False positives | Corruption caught? |
|---|---|---|
| Latin-script (Norwegian, Icelandic, German, French, Vietnamese, …) incl. `æøåþðđ` | none structurally: a reply without Han has nothing to flag, and `æøåþðđ` are Script=Latin word "bread" | yes: `ordbok配置en` is flagged and repaired |
| Cyrillic (Russian, Ukrainian, Bulgarian, Serbian, …) | none structurally (no Han — nothing to flag) | yes — this is the primary target |
| Japanese (Kanji = Han script) + Latin | none for real Japanese: any run containing kana is skipped by design (`A型Bの分類` passes); the only flagged shape is a rare pure Latin-Kanji-Latin token without kana (`A型B`) — repair and validation keep it unchanged | partial |
| Korean (Hangul + occasional Hanja) | none — Hangul is not Latin/Cyrillic, and Hanja stay at word edges | partial |
| Devanagari/other Indic, Arabic, Greek, Hebrew, Thai, … | none structurally: no Han in a normal reply, and these scripts' letters do not count as sandwich "bread" | **no**: Han stuck inside e.g. a Hindi or Arabic word is not detected (deliberate v1 scope — the detector guards Latin/Cyrillic words only) |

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
directory (set via `HERMES_MANAGED_DIR`; in this deployment it is
`/opt/data/managed/config.yaml`) is overlaid **on top** of every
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
  replies with anomalies: 6 (actionable 5; detected 8, protected 1)
  repairs: full 4, partial 1, unchanged 1, failed 0
  anomalies: skipped 1, left unrepaired 2
  replacements: applied 6, rejected 1
  extra LLM calls: 6
  detector avg: 0.31 ms, repair avg: 412.50 ms
  by model:
    · zai/glm-5.4: checked 90, flagged 5
    · zai/glm-5.3-flash: checked 52, flagged 1, aux calls 6
  last failure category: timeout
```

Anonymous: texts, fragments, session ids, users and raw exception text are
never recorded — failures are stored as categories only. The detection
timing covers every checked reply, clean or not. Counters are thread-safe,
persisted in the plugin's `ctx.state` on every anomaly event
and every 50 clean checks, and flushed on profile/gateway unload — clean
replies never pay a disk write per turn, and counters survive restarts
(a hard crash can still lose the last <50 clean checks). `by model` makes
it easy to compare GLM-5.3-Flash / GLM-5.4 / Kimi defect rates.

## Update / disable / remove / rollback

```bash
# Update
# Option A (plugin install, per profile):
hermes plugins update language-guard && hermes gateway restart
# Option B (shared clone outside ~/.hermes, e.g. /opt/data/plugins/):
git -C /opt/data/plugins/hermes-language-guard pull && hermes gateway restart

# Disable (all profiles): in the managed config.yaml set
#   plugins.entries.language-guard.settings.enabled: false
# then restart.

# Remove: for option B drop the symlinks from every profile, for option A
# run `hermes plugins remove language-guard`; then remove language-guard
# from plugins.enabled and the plugins.entries.language-guard section.
```

Rollback: the plugin only changes reply text and is fully passive with
`enabled: false`; restore `config.yaml.bak-*` if needed.

## Limitations and assumptions

- **False positives**: the sandwich shape is rare in legitimate text, but
  not impossible — real Japanese words (any run containing kana) are
  skipped by design, and the remaining edge — pure Latin-Kanji-Latin
  tokens like `A型B` — goes through the model and validation, which keep
  it unchanged. No claim of zero false positives is made.
- **Deliberate misses** (better to not repair than to damage): Han at the
  word edge (`нормальный正常`), Han as a standalone word, whole Chinese
  phrases, Latin inside Han, bare Han-containing domains without a scheme,
  and corruption in non-Latin/Cyrillic scripts (see the language table).
- Mixed words longer than 200 chars and more than 25 anomalies per reply
  stay as they are; a repair that cannot fix every repairable anomaly of a
  reply is reported as `partial`, never as `full`.
- Repair requires a working `ctx.redact_text` (fail-closed by design); on
  hosts without it the plugin detects and logs only.
- Changing settings requires a profile restart.
- The Hermes API surface (`transform_llm_output` + `hold_stream`,
  `ctx.llm.complete_structured` + `register_auxiliary_task`,
  `ctx.get_config`, `ctx.state`, managed scope) was verified against
  hermes-agent sources (main, December 2026). **Verified** here: the
  plugin's own behavior (195 unit tests) and the repair path against a
  live LLM (see below). **Documented, not tested here**: per-surface
  streaming behavior and everything in the live-install checklist.
- Recursion is blocked (the plugin's own aux calls are not re-intercepted),
  retries are capped at 3, and the whole repair is bounded by
  `repair_timeout_seconds`.

## Verifying on a live install

Hermes is not installed on the development machine, so these steps run on
the actual deployment (run them per profile; coordinate shared restarts):

```bash
# For a shared clone (option B) the plugin dir is
# /opt/data/plugins/hermes-language-guard/language_guard; for a
# per-profile install (option A) it is
# ~/.hermes/plugins/hermes-language-guard.
hermes plugins validate <plugin-dir>
hermes plugins doctor language-guard
hermes plugins enable language-guard        # test profile
```

Then, in order:

- ask the agent something → `/langguard` → checked replies increased;
- artificial repair check: ask it to reply with a word «нормаль正常ный»;
- strict mode: `hold_stream: true` → restart → the reply arrives whole;
- all three profiles pick up the same managed settings;
- corrected text is what the session stores (`/resume` shows the repair);
- normal and strict streaming on the surfaces you use (Matrix, Dashboard,
  CLI, API) — Matrix/API in-place replacement is documented behavior, not
  verified here;
- a deliberately slow repair model exercises the real timeout (original
  ships, `last failure category: timeout` in `/langguard`);
- no tools re-run and no recursion during a repair turn (watch the agent
  log);
- coexistence with other `transform_llm_output` hooks (first non-empty
  string wins — check plugin load order);
- ordering with Hindsight retention: the hook runs at turn finalization,
  before persistence — verify the stored reply is the repaired one;
- all aux calls go through the host's provider stack only (`ctx.llm`,
  no custom HTTP) — confirm in the audit log via the
  `language-guard.repair` purpose;
- the repair model is centrally pinnable via
  `auxiliary.language_guard_repair` (shows in `hermes model` → auxiliary).

### Live LLM check of the repair path

Before deployment the repair prompt was exercised against a real LLM (5
independent agent runs, one per reply sample; the payloads were built by
the plugin's own `_build_payload`, and the answers were fed back through
the real `repair_text` pipeline):

| Sample | Outcome |
|---|---|
| simple Russian reply | full repair, `нормаль正常ный` → `нормальный` |
| multi-word EN+RU reply | **partial** (after the script guard): the Latin-fragment replacement applied; the model's English replacements for the Cyrillic fragments were rejected — the guard demonstrably holds against a real model |
| informal tone («блин, ну наконец-то :)») | full repair, tone preserved |
| ops reply with a code block | full repair; replacements context-aware, the code block byte-identical |
| deliberately ambiguous word | repaired with a guess instead of an omission — readable result, minor meaning drift (documented trade-off) |

5/5 answers were valid JSON and passed the pipeline (the multi-word sample
now lands as `partial`: its language-switching replacements are rejected by
the script guard, exactly as designed).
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
