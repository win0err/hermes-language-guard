# language-guard

A [Hermes Agent](https://github.com/NouResearch/hermes-agent) plugin that repairs "mixed" words in LLM replies — Han (Chinese) characters stuck *inside* a Russian or English word (a classic glitch of GLM and other CJK-heavy models):

```
Это нормаль正常ный ответ   →   Это нормальный ответ
Use the configura配置tion  →   Use the configuration
```

It does not strip characters and does not ban languages: `GLM模型`, `Слово 猫 означает кошку`, `测试API接口` are left untouched. Code, URLs and quotations are protected. Clean replies pass through with zero extra LLM calls (detection of a 10 KiB reply ≈ 0.4 ms). Any error or timeout keeps the reply as-is (fail-open).

## Install

The plugin is the `language_guard/` directory.

**Option A — quick, per profile** (Hermes clones it into the profile's
plugins directory):

```bash
hermes plugins install win0err/hermes-language-guard --enable
```

**Option B — one shared copy for all profiles** (recommended for
multi-profile setups; sources live outside `~/.hermes` and survive
container rebuilds):

```bash
git clone https://github.com/win0err/hermes-language-guard.git /opt/data/plugins/hermes-language-guard

ln -sfn /opt/data/plugins/hermes-language-guard/language_guard ~/.hermes/plugins/language-guard
# repeat for every profile (~/.hermes-<profile>/plugins/...)

hermes plugins enable language-guard   # accept the regex dependency install
hermes gateway restart
```

Updates for option B: `git -C /opt/data/plugins/hermes-language-guard pull`
+ restart; for option A: `hermes plugins update language-guard`.

Verify: `hermes plugins list`, then ask the agent anything and send `/langguard`.

## Configuration

Settings live under `plugins.entries.language-guard.settings` (the profile's effective config; also shown in the Desktop and editable via `hermes plugins config language-guard`):

```yaml
plugins:
  entries:
    language-guard:
      settings:
        enabled: true                # master switch
        repair: true                 # false = detect and log only
        repair_timeout_seconds: 20   # total budget for all attempts; timeout = keep original
        repair_max_attempts: 1       # 1–3; retries failed calls only
        hold_stream: false           # strict mode: final text only
        metrics: true                # anonymous counters (/langguard)
```

Repair runs through the auxiliary slot `language_guard_repair`, so the model can be pinned centrally:

```yaml
auxiliary:
  language_guard_repair:
    provider: <provider>
    model: <model>
```

By default it follows the profile's active model; no separate API keys are needed.

Central management of all profiles goes through the managed config (`/opt/data/managed/config.yaml`): Hermes overlays it on top of every profile, so no per-profile duplication. Updates, removal, rollback, streaming details and limitations — in [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Development

```bash
python3 -m pytest            # 196 tests
python3 bench/benchmark.py   # ~0.4 ms on a clean 10 KiB reply
ruff check . && ruff format --check .
```

Code: `detector.py` (detection + protected spans, pure Python), `repair.py` (replacement validation and application), `__init__.py` (Hermes integration). MIT — see [LICENSE](LICENSE).

---
_Vibecoded by [Sergei Kolesnikov](https://github.com/win0err)_
