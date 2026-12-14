# Language Guard for Hermes Agent

Detects and repairs "mixed" words in LLM replies — Han (Chinese) characters
stuck *inside* a Russian or English word (a classic glitch of GLM and other
CJK-heavy models):

```
Это нормаль正常ный ответ   →   Это нормальный ответ
Use the configura配置tion  →   Use the configuration
```

It does not strip characters and does not ban languages: `GLM模型`,
`Слово 猫 означает кошку`, `测试API接口` are left untouched.

## How it works

- **Detection** — exactly one damage shape: a Han run between Latin/Cyrillic
  letters within a single word (Unicode Script Properties, no word lists).
  Legitimate multilingual text never has this shape; code, URLs and
  quotations are protected spans; clean replies cost one regex scan.
- **Repair** — one bounded auxiliary LLM call with no tools and host-owned
  credentials, redacted before sending. Every replacement is validated
  (single plain word, the fragment's own scripts, sane size, no new
  anomalies) and applied by exact offsets — **everything else stays
  byte-identical**.
- **Fail-open** — any error, timeout or invalid configuration keeps the
  reply as-is. Clean replies pass through with zero extra LLM calls.

## Install

```bash
hermes plugins install https://github.com/win0err/hermes-language-guard.git#language_guard --enable
```

The `#language_guard` fragment points the installer at the plugin directory
inside the repository: it installs flat under the plugin's manifest name,
without the repository's docs and tests, and stays updatable via
`hermes plugins update language-guard`.

**Multiple profiles sharing one code copy**: install once, then symlink the
installed directory into the other profiles:

```bash
ln -sfn ~/.hermes/plugins/language-guard ~/.hermes-<profile>/plugins/language-guard
```

Verify: `hermes plugins list`, then ask the agent anything and send `/langguard`.

## Configuration

Settings live under `plugins.entries.language-guard.settings` (the profile's
effective config, managed overlay included; also editable in the Desktop and
via `hermes plugins config language-guard`):

```yaml
plugins:
  entries:
    language-guard:
      settings:
        enabled: true                # master switch
        repair: true                 # false = detect and log only
        repair_timeout_seconds: 20   # total budget for all repair attempts
        repair_max_attempts: 1       # 1–3; retries failed calls only
        hold_stream: false           # strict mode: final text only
        metrics: true                # anonymous counters (/langguard)
```

The repair model can be pinned centrally through the plugin's auxiliary slot
(default: the profile's active model, no separate API keys):

```yaml
auxiliary:
  language_guard_repair:
    provider: <provider>
    model: <model>
```

## Documentation

[docs/OPERATIONS.md](docs/OPERATIONS.md) — managed configuration, streaming
modes, language coverage, repair internals, updates and rollback,
limitations.

## Development

```bash
python3 -m pytest
python3 bench/benchmark.py
ruff check . && ruff format --check .
```

MIT — see [LICENSE](LICENSE).

---
_Vibecoded by [Sergei Kolesnikov](https://github.com/win0err)_
