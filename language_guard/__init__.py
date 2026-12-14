"""language-guard — Hermes Agent plugin for mixed-word repair.

Detects Han characters accidentally embedded inside Russian/English words in
the assistant's final reply (``нормаль正常ный``, ``configura配置tion``) and
repairs them with a bounded auxiliary LLM call (retried on call/parse
failures), before the reply is delivered and persisted. Clean replies pass
through with zero extra LLM calls and sub-millisecond detection.

Integration surface (verified against hermes-agent source):

* ``transform_llm_output`` hook — fires once per turn, after the tool loop,
  before delivery and persistence; first non-empty string replacement wins;
  ``hold_stream=True`` turns on strict mode (the reply is withheld until
  rewritten);
* ``ctx.llm.complete_structured`` — host-owned credentials, structured JSON
  lane, routed through this plugin's registered auxiliary task
  ``language_guard_repair`` so the operator can pin a repair model centrally
  (``auxiliary.language_guard_repair``);
* ``ctx.get_config`` — reads ``plugins.entries.language-guard.settings`` from
  the *effective* config, which includes the managed overlay;
* ``ctx.state`` — durable anonymous counters; ``/langguard`` prints them.

Fail-open everywhere: any error, timeout or invalid configuration keeps the
original reply byte-for-byte.

Settings (``plugins.entries.language-guard.settings``):

    enabled:                true    # master switch
    repair:                 true    # off = detect and log only
    repair_timeout_seconds: 20      # aux call bound; on timeout keep original
    hold_stream:            false   # strict mode: no streaming, final text only
    metrics:                true    # anonymous counters (/langguard)
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import detector as _detector
from . import repair as _repair

__version__ = "1.0.0"

logger = logging.getLogger(__name__)

AUX_TASK = "language_guard_repair"

_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "repair": True,
    "repair_timeout_seconds": 20.0,
    "repair_max_attempts": 1,
    "hold_stream": False,
    "metrics": True,
}


@dataclass(frozen=True)
class _Settings:
    enabled: bool
    repair: bool
    repair_timeout_seconds: float
    repair_max_attempts: int
    hold_stream: bool
    metrics: bool


def _load_settings(ctx: Any) -> tuple:
    """Read the five flat settings via ctx.get_config and validate them."""
    raw: dict[str, Any] = {}
    for key, default in _SETTINGS.items():
        try:
            raw[key] = ctx.get_config(key, default)
        except Exception:
            raw[key] = default

    warnings: list[str] = []
    for key in raw:
        if key not in _SETTINGS:
            warnings.append(f"unknown setting {key!r} ignored")
    for key in ("enabled", "repair", "hold_stream", "metrics"):
        if not isinstance(raw.get(key), bool):
            warnings.append(f"{key}: expected bool, got {raw.get(key)!r}; keeping default")
            raw[key] = _SETTINGS[key]
    timeout = raw.get("repair_timeout_seconds")
    timeout_ok = isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
    if not timeout_ok or not 1 <= timeout <= 300:
        warnings.append(f"repair_timeout_seconds: {timeout!r} outside [1, 300]; keeping default")
        timeout = _SETTINGS["repair_timeout_seconds"]
    attempts = raw.get("repair_max_attempts")
    attempts_ok = isinstance(attempts, int) and not isinstance(attempts, bool)
    if not attempts_ok or not 1 <= attempts <= 3:
        warnings.append(f"repair_max_attempts: {attempts!r} outside [1, 3]; keeping default")
        attempts = _SETTINGS["repair_max_attempts"]
    return _Settings(
        raw["enabled"],
        raw["repair"],
        float(timeout),
        int(attempts),
        raw["hold_stream"],
        raw["metrics"],
    ), warnings


# ---------------------------------------------------------------------------
# Anonymous metrics (compact; never any message content)
# ---------------------------------------------------------------------------


class _Metrics:
    def __init__(self, sink: Callable[[Mapping], None] | None = None) -> None:
        self._sink = sink
        self._c = self._empty()

    def note_checked(self, model: str = "") -> None:
        self._c["checked"] += 1
        self._row(model)["checked"] += 1

    def note_flagged(self, count: int, model: str = "") -> None:
        self._c["flagged"] += 1
        self._c["anomalies"] += count
        self._row(model)["flagged"] += 1
        self._persist()

    def note_repair(
        self,
        status: str,
        *,
        model: str = "",
        repair_model: str = "",
        applied: int = 0,
        rejected: int = 0,
        llm_calls: int = 0,
        detect_ms: float = 0.0,
        repair_ms: float = 0.0,
        error: str | None = None,
    ) -> None:
        self._c[f"repairs_{status}"] += 1
        self._c["replacements_applied"] += applied
        self._c["replacements_rejected"] += rejected
        self._c["llm_calls"] += llm_calls
        self._c["detect_ms"] += detect_ms
        self._c["detect_n"] += 1
        if llm_calls or repair_ms:
            self._c["repair_ms"] += repair_ms
            self._c["repair_n"] += 1
        if repair_model and llm_calls:
            self._row(repair_model)["calls"] += llm_calls
        if status == "failed" and error:
            self._c["last_error"] = str(error)[:200]
        self._persist()

    def report(self) -> str:
        c = self._c

        def avg(total: float, n: int) -> str:
            return f"{total / n:.2f} ms" if n else "n/a"

        lines = [
            "language-guard metrics",
            f"  checked replies:        {c['checked']}",
            f"  replies with anomalies: {c['flagged']} ({c['anomalies']} mixed words)",
            (
                f"  repairs: full {c['repairs_full']}, partial {c['repairs_partial']}, "
                f"unchanged {c['repairs_unchanged']}, failed {c['repairs_failed']}"
            ),
            (
                f"  replacements: applied {c['replacements_applied']}, "
                f"rejected {c['replacements_rejected']}"
            ),
            f"  extra LLM calls: {c['llm_calls']}",
            (
                f"  detector avg: {avg(c['detect_ms'], c['detect_n'])}, "
                f"repair avg: {avg(c['repair_ms'], c['repair_n'])}"
            ),
        ]
        if c["models"]:
            lines.append("  by model:")
            for name in sorted(c["models"]):
                row = c["models"][name]
                calls = f", aux calls {row['calls']}" if row["calls"] else ""
                lines.append(
                    f"    · {name or '(unknown)'}: checked {row['checked']}, "
                    f"flagged {row['flagged']}{calls}"
                )
        if c["last_error"]:
            lines.append(f"  last error: {c['last_error']}")
        return "\n".join(lines)

    def reset(self) -> None:
        self._c = self._empty()
        self._persist()

    def snapshot(self) -> dict:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self._c.items()}

    def merge(self, snapshot: Mapping) -> None:
        if not isinstance(snapshot, Mapping):
            return
        for key, value in snapshot.items():
            if key == "models" and isinstance(value, Mapping):
                for name, row in value.items():
                    target = self._row(str(name))
                    for field_name, count in row.items():
                        if isinstance(count, int):
                            target[field_name] = target.get(field_name, 0) + count
            elif isinstance(value, (int, float)) and isinstance(self._c.get(key), (int, float)):
                self._c[key] += value
            elif key == "last_error" and isinstance(value, str):
                self._c[key] = value

    # internals ------------------------------------------------------------

    def _row(self, model: str) -> dict:
        name = (model or "").strip() or "(unknown)"
        row = self._c["models"].setdefault(name, {"checked": 0, "flagged": 0, "calls": 0})
        return row

    def _persist(self) -> None:
        # Persisted only on anomaly events — clean replies never touch disk.
        if self._sink is not None:
            try:
                self._sink(self.snapshot())
            except Exception:
                pass  # metrics must never break the reply path

    @staticmethod
    def _empty() -> dict:
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        return {
            "checked": 0,
            "flagged": 0,
            "anomalies": 0,
            "repairs_full": 0,
            "repairs_partial": 0,
            "repairs_unchanged": 0,
            "repairs_failed": 0,
            "replacements_applied": 0,
            "replacements_rejected": 0,
            "llm_calls": 0,
            "detect_ms": 0.0,
            "detect_n": 0,
            "repair_ms": 0.0,
            "repair_n": 0,
            "models": {},
            "last_error": "",
            "updated": now,
        }


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register(ctx: Any) -> None:
    """Plugin entry point."""
    settings, warnings = _load_settings(ctx)
    for warning in warnings:
        logger.warning("language-guard: %s", warning)
    if not settings.enabled:
        logger.info("language-guard: disabled by configuration; nothing registered")
        return

    metrics = _Metrics(sink=_state_sink(ctx))
    _restore_metrics(metrics, ctx)

    guard = _Guard(ctx, settings, metrics)
    try:
        ctx.register_hook(
            "transform_llm_output", guard.on_llm_output, hold_stream=settings.hold_stream
        )
    except Exception:
        logger.warning(
            "language-guard: transform_llm_output is not available on "
            "this Hermes build; plugin is inert",
            exc_info=True,
        )
        return

    register_task = getattr(ctx, "register_auxiliary_task", None)
    if register_task is not None:
        try:
            register_task(
                AUX_TASK,
                display_name="Language Guard repair",
                description="Repairs mixed-language corruption in replies (language-guard plugin).",
                defaults={"timeout": settings.repair_timeout_seconds, "reasoning_effort": "low"},
            )
        except Exception:
            logger.warning("language-guard: auxiliary task registration failed", exc_info=True)
    else:
        logger.warning(
            "language-guard: ctx.register_auxiliary_task unavailable; "
            "repair calls follow the active model with no central override"
        )

    register_command = getattr(ctx, "register_command", None)
    if register_command is not None:

        def langguard(raw_args: str, **kwargs: Any) -> str:
            if (raw_args or "").strip().lower() in {"reset", "--reset"}:
                metrics.reset()
                return "language-guard: metrics reset"
            return metrics.report()

        try:
            register_command(
                "langguard",
                langguard,
                description="language-guard: anonymous repair statistics",
                args_hint="[reset]",
            )
        except Exception:
            logger.debug("language-guard: /langguard command not registered", exc_info=True)

    logger.info(
        "language-guard %s active (hold_stream=%s, repair=%s)",
        __version__,
        settings.hold_stream,
        (settings.repair and "on") or "off",
    )


def _state_sink(ctx: Any) -> Callable[[Mapping], None] | None:
    state = getattr(ctx, "state", None)
    if state is None:
        return None

    def sink(snapshot: Mapping) -> None:
        try:
            state.set("metrics", dict(snapshot))
        except Exception:
            logger.debug("language-guard: could not persist metrics", exc_info=True)

    return sink


def _restore_metrics(metrics: _Metrics, ctx: Any) -> None:
    state = getattr(ctx, "state", None)
    if state is None:
        return
    try:
        snapshot = state.get("metrics")
    except Exception:
        return
    if snapshot:
        metrics.merge(snapshot)


# ---------------------------------------------------------------------------
# Hook implementation
# ---------------------------------------------------------------------------


class _Guard:
    """Per-profile guard wired into the transform hook."""

    def __init__(self, ctx: Any, settings: _Settings, metrics: _Metrics) -> None:
        self._settings = settings
        self._metrics = metrics
        self._local = threading.local()
        self._llm = self._safe_llm(ctx)
        self._redactor = self._safe_redactor(ctx)

    def on_llm_output(
        self,
        response_text: str = "",
        session_id: str = "",
        model: str = "",
        platform: str = "",
        **kwargs: Any,
    ) -> str | None:
        """``transform_llm_output`` callback. Returns the repaired text, or
        ``None`` to leave the reply (and other plugins' transforms) alone."""
        try:
            return self._process(response_text, model)
        except Exception:
            # Fail-open is critical: with hold_stream=True a raising hook
            # would withhold the reply entirely.
            logger.warning(
                "language-guard: processing failed; keeping original reply", exc_info=True
            )
            return None

    def _process(self, response_text: Any, model: str) -> str | None:
        if not isinstance(response_text, str) or not response_text:
            return None
        if getattr(self._local, "inside_repair", False):
            # Recursion guard: never intercept our own auxiliary LLM output.
            return None
        settings = self._settings
        if not settings.enabled:
            return None

        t0 = time.perf_counter()
        findings = _detector.find_mixed_words(response_text)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if settings.metrics:
            self._metrics.note_checked(model)
        if not findings:
            return None
        if settings.metrics:
            self._metrics.note_flagged(len(findings), model)

        spans = _detector.protected_spans(response_text)
        actionable = [f for f in findings if not _detector.is_protected(f.start, f.end, spans)]
        if not actionable:
            logger.info(
                "language-guard: %d mixed word(s) all in protected spans; reply unchanged",
                len(findings),
            )
            return None
        if not settings.repair or self._llm is None:
            logger.info(
                "language-guard: repair disabled or ctx.llm unavailable; "
                "%d mixed word(s) left as-is",
                len(actionable),
            )
            return None
        logger.info(
            "language-guard: %d mixed word(s) in reply (model=%s); repairing",
            len(actionable),
            model or "-",
        )

        repair_info: dict[str, Any] = {}

        def call_model(payload: str) -> Any:
            result = self._llm.complete_structured(
                instructions=_repair.INSTRUCTIONS,
                input=[{"type": "text", "text": payload}],
                json_schema=_repair.REPLACEMENTS_SCHEMA,
                schema_name="language_guard.replacements",
                temperature=_repair.TEMPERATURE,
                max_tokens=_repair.MAX_OUTPUT_TOKENS,
                timeout=settings.repair_timeout_seconds,
                purpose="language-guard.repair",
                task=AUX_TASK,
            )
            repair_info["model"] = getattr(result, "model", "")
            parsed = getattr(result, "parsed", None)
            return parsed if parsed is not None else getattr(result, "text", "")

        self._local.inside_repair = True
        t1 = time.perf_counter()
        try:
            outcome = _repair.repair_text(
                response_text,
                actionable,
                call_model=call_model,
                redact=self._redactor,
                max_attempts=settings.repair_max_attempts,
            )
        finally:
            self._local.inside_repair = False
        repair_ms = (time.perf_counter() - t1) * 1000.0

        if settings.metrics:
            self._metrics.note_repair(
                outcome.status,
                model=model,
                repair_model=repair_info.get("model", ""),
                applied=len(outcome.applied),
                rejected=len(outcome.rejected),
                llm_calls=outcome.llm_calls,
                detect_ms=detect_ms,
                repair_ms=repair_ms,
                error=outcome.error,
            )

        if outcome.status in (_repair.STATUS_FULL, _repair.STATUS_PARTIAL) and outcome.applied:
            logger.info(
                "language-guard: repaired %d word(s), rejected %d (%s)",
                len(outcome.applied),
                len(outcome.rejected),
                outcome.status,
            )
            return outcome.text
        if outcome.error:
            logger.warning("language-guard: repair failed (%s); original kept", outcome.error)
        return None

    @staticmethod
    def _safe_llm(ctx: Any) -> Any | None:
        try:
            llm = getattr(ctx, "llm", None)
            return llm if getattr(llm, "complete_structured", None) is not None else None
        except Exception:
            logger.warning("language-guard: ctx.llm unavailable; repair disabled", exc_info=True)
            return None

    @staticmethod
    def _safe_redactor(ctx: Any) -> Callable[[str], str] | None:
        redact = getattr(ctx, "redact_text", None)
        if not callable(redact):
            return None

        def redactor(text: str) -> str:
            try:
                return redact(text, force=True)
            except Exception:
                return text

        return redactor
