"""Thin adapter over the Anthropic SDK.

Why an adapter rather than calling the SDK (or ``ChatAnthropic``) directly from
each agent:

* **Structured output in one place.** Every agent wants "call the model, get
  back a validated Pydantic object, retry if it doesn't validate". Writing that
  once means the retry semantics are identical everywhere.
* **Swappable backend.** The agents depend on :class:`LLMClient`, not on the
  SDK. Swapping in ``langchain_anthropic.ChatAnthropic`` - or a recorded
  fixture for tests - is a change to this file only.
* **Accounting.** Token usage is captured per call and summed into graph state
  without each agent remembering to do it.

API notes that are easy to get wrong on current models and are handled here:

* ``temperature`` / ``top_p`` / ``top_k`` are **rejected** (HTTP 400) on
  Claude Opus 5. We never send them; steer behaviour with the prompt instead.
* ``thinking={"type": "enabled", "budget_tokens": N}`` is also rejected. Depth
  is controlled by ``output_config.effort``.
* Thinking is **on by default** on Opus 5, and ``max_tokens`` caps thinking
  *plus* visible output - so the budget here is sized with that in mind.
* Disabling thinking is only permitted at effort ``high`` or below; pairing it
  with ``xhigh``/``max`` is a 400. :func:`_build_thinking` enforces this.
* Safety classifiers can decline a request with HTTP 200 and
  ``stop_reason == "refusal"``. We check that *before* reading ``content``, and
  enable server-side fallbacks so a decline is transparently re-served.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from aift.config import Settings, get_settings
from aift.models import TokenUsage

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

# Effort levels where disabling thinking is still accepted by the API.
_THINKING_DISABLE_SAFE_EFFORTS = {"low", "medium", "high"}

# Opting into server-side refusal fallbacks. On a policy decline the API
# transparently re-runs the request on Anthropic's recommended fallback model
# instead of handing us an unusable refusal. "default" routes by refusal
# category, so there is no fallback model list to maintain.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """Raised when a model call cannot be completed successfully."""


class LLMRefusalError(LLMError):
    """Raised when safety classifiers declined the request.

    Distinct from :class:`LLMError` because the correct response differs: a
    refusal should not be retried with the same prompt. Agents catch this and
    degrade gracefully (e.g. Agent 3 returns ``INSUFFICIENT_EVIDENCE``) rather
    than failing the run.
    """

    def __init__(self, message: str, category: str | None = None) -> None:
        """Record the refusal and its policy category.

        Args:
            message: Human-readable explanation.
            category: Policy category reported by the API, when present.
        """
        super().__init__(message)
        self.category = category


@dataclass(slots=True)
class LLMResponse:
    """A completed model call: the parsed payload plus accounting."""

    text: str
    usage: TokenUsage
    model: str
    stop_reason: str | None = None


def _build_thinking(effort: str, enable_thinking: bool) -> dict[str, Any] | None:
    """Construct the ``thinking`` parameter for a request.

    Args:
        effort: One of ``low``/``medium``/``high``/``xhigh``/``max``.
        enable_thinking: Whether reasoning should run.

    Returns:
        ``{"type": "adaptive"}`` when thinking is wanted, ``{"type": "disabled"}``
        when it is not *and* the effort level permits disabling, or ``None`` to
        omit the parameter entirely.

    Note:
        When thinking is disabled at ``xhigh``/``max`` the API returns a 400.
        Rather than propagate that, we omit the parameter and let the model run
        adaptively - the alternative (silently downgrading the caller's chosen
        effort) would be a surprising change to output quality.
    """
    if enable_thinking:
        return {"type": "adaptive"}
    if effort in _THINKING_DISABLE_SAFE_EFFORTS:
        return {"type": "disabled"}
    logger.debug(
        "Ignoring enable_thinking=False at effort=%s; the API rejects that "
        "combination, so thinking stays on.",
        effort,
    )
    return None


def _schema_for(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Produce an API-compatible JSON schema for a Pydantic model.

    The structured-output schema dialect does not support every JSON Schema
    keyword. Two adjustments are needed:

    * ``additionalProperties: false`` must be present on every object.
    * Numeric and string bounds (``minimum``, ``maxLength``, ...) are not
      supported and must be stripped. We still enforce them after the fact,
      because the Pydantic model validates the parsed response.

    Args:
        model_cls: The Pydantic model describing the expected output.

    Returns:
        A sanitised JSON schema dict.
    """
    schema = model_cls.model_json_schema()
    unsupported = {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "pattern",
        "format",
    }

    def _clean(node: Any) -> Any:
        """Recursively strip unsupported keywords and close every object."""
        if isinstance(node, dict):
            cleaned = {k: _clean(v) for k, v in node.items() if k not in unsupported}
            if cleaned.get("type") == "object" and "additionalProperties" not in cleaned:
                cleaned["additionalProperties"] = False
            return cleaned
        if isinstance(node, list):
            return [_clean(item) for item in node]
        return node

    return _clean(schema)


def _extract_text(message: Any) -> str:
    """Concatenate the text blocks of a response.

    Responses may interleave ``thinking`` and ``text`` blocks; only the latter
    carry the answer. Indexing ``content[0]`` directly is a common bug - on a
    thinking-enabled model block zero is usually not the text.

    Args:
        message: The SDK response object.

    Returns:
        All text-block content joined together, stripped.
    """
    parts: list[str] = []
    for block in getattr(message, "content", []) or []:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts).strip()


def _usage_from(message: Any) -> TokenUsage:
    """Read token accounting off a response object.

    Args:
        message: The SDK response object.

    Returns:
        A populated :class:`TokenUsage` with ``calls=1``. Missing fields
        default to zero so accounting never crashes a run.
    """
    usage = getattr(message, "usage", None)
    if usage is None:
        return TokenUsage(calls=1)
    return TokenUsage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        calls=1,
    )


class LLMClient:
    """Calls Claude and returns validated, typed results.

    Args:
        settings: Application settings. Defaults to the cached global.
        client: Pre-built Anthropic SDK client. Injecting one is how tests
            supply a fake without monkeypatching the module.
    """

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        """Initialise the adapter, deferring SDK import until first use."""
        self.settings = settings or get_settings()
        self._client = client

    # -- client construction -------------------------------------------

    @property
    def client(self) -> Any:
        """The underlying Anthropic SDK client, created on first access.

        Importing the SDK lazily keeps modules that merely *reference* the
        adapter importable in environments where the package is absent, which
        matters for the pure-logic unit tests.

        Returns:
            A configured ``anthropic.Anthropic`` instance.

        Raises:
            LLMError: If the SDK is not installed.
        """
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - environment issue
                raise LLMError(
                    "The 'anthropic' package is required. Install with: pip install -e ."
                ) from exc

            api_key = self.settings.anthropic_api_key.get_secret_value()
            # An empty key is normal: the SDK also resolves credentials from
            # ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login`
            # profile. Passing None lets that chain run.
            self._client = anthropic.Anthropic(
                api_key=api_key or None,
                timeout=float(self.settings.llm.request_timeout_seconds),
                max_retries=self.settings.llm.max_retries,
            )
        return self._client

    # -- core call ------------------------------------------------------

    def complete(
        self,
        *,
        model: str,
        system: str,
        user_content: str,
        effort: str = "medium",
        max_tokens: int | None = None,
        enable_thinking: bool = True,
        output_schema: dict[str, Any] | None = None,
        cache_system: bool = True,
    ) -> LLMResponse:
        """Make a single model call.

        Args:
            model: Model id, e.g. ``"claude-opus-5"``.
            system: System prompt. Kept byte-stable per agent so it caches.
            user_content: The user turn.
            effort: Reasoning depth - ``low``/``medium``/``high``/``xhigh``/``max``.
            max_tokens: Output cap. Defaults to the configured value. Remember
                this covers thinking *and* visible text.
            enable_thinking: Set False for trivially mechanical calls.
            output_schema: JSON schema to constrain the response shape.
            cache_system: Apply ``cache_control`` to the system prompt. Worth
                it whenever the prompt exceeds the cacheable minimum, which the
                agent prompts here comfortably do.

        Returns:
            An :class:`LLMResponse`.

        Raises:
            LLMRefusalError: Safety classifiers declined the request.
            LLMError: The call failed for any other reason.
        """
        budget = max_tokens or self.settings.llm.max_tokens

        # Stable content first so the cache prefix is identical across calls;
        # the volatile user turn goes after the breakpoint.
        system_blocks: list[dict[str, Any]] = [{"type": "text", "text": system}]
        if cache_system:
            system_blocks[0]["cache_control"] = {"type": "ephemeral"}

        output_config: dict[str, Any] = {"effort": effort}
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}

        request: dict[str, Any] = {
            "model": model,
            "max_tokens": budget,
            "system": system_blocks,
            "messages": [{"role": "user", "content": user_content}],
            "output_config": output_config,
            # Opt into server-side refusal fallbacks by default. Without this
            # a declined request simply stops with no usable output.
            "betas": [_FALLBACK_BETA],
            "fallbacks": "default",
        }

        thinking = _build_thinking(effort, enable_thinking)
        if thinking is not None:
            request["thinking"] = thinking

        # NOTE: temperature / top_p / top_k are deliberately absent. They are
        # rejected with a 400 on Claude Opus 5.

        started = time.monotonic()
        try:
            message = self.client.beta.messages.create(**request)
        except Exception as exc:  # noqa: BLE001 - re-raised as a domain error
            raise LLMError(f"Model call failed for {model}: {exc}") from exc

        elapsed_ms = int((time.monotonic() - started) * 1000)

        # Check stop_reason BEFORE touching content. On a refusal the content
        # list is empty (pre-output) or partial (mid-stream), so reading it
        # first produces a confusing IndexError instead of a clear error.
        stop_reason = getattr(message, "stop_reason", None)
        if stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(
                f"Request declined by safety classifiers (category={category}).",
                category=category,
            )

        text = _extract_text(message)
        usage = _usage_from(message)
        logger.debug(
            "llm_call model=%s effort=%s ms=%d in=%d out=%d cache_read=%d",
            model, effort, elapsed_ms,
            usage.input_tokens, usage.output_tokens, usage.cache_read_tokens,
        )
        return LLMResponse(
            text=text,
            usage=usage,
            model=getattr(message, "model", model),
            stop_reason=stop_reason,
        )

    # -- structured call -------------------------------------------------

    def structured(
        self,
        *,
        model: str,
        system: str,
        user_content: str,
        response_model: type[TModel],
        effort: str = "medium",
        max_tokens: int | None = None,
        enable_thinking: bool = True,
        max_parse_retries: int = 1,
    ) -> tuple[TModel, TokenUsage]:
        """Call the model and return a validated Pydantic object.

        The response shape is constrained at generation time via
        ``output_config.format``, then validated again client-side. Both are
        needed: the schema prevents most malformed output, and the Pydantic
        pass enforces the constraints the schema dialect cannot express (value
        ranges, enum coercion, custom validators).

        Args:
            model: Model id.
            system: System prompt.
            user_content: The user turn.
            response_model: Pydantic model the response must satisfy.
            effort: Reasoning depth.
            max_tokens: Output cap.
            enable_thinking: Whether to allow reasoning.
            max_parse_retries: Extra attempts if validation fails. One retry is
                usually enough; repeated failure means the schema or prompt is
                wrong, and burning tokens will not fix that.

        Returns:
            A ``(parsed_model, token_usage)`` tuple. Usage is summed across all
            attempts so retries are visible in cost reporting.

        Raises:
            LLMRefusalError: Safety classifiers declined the request.
            LLMError: Output failed to validate after all attempts.
        """
        schema = _schema_for(response_model)
        total_usage = TokenUsage()
        last_error: str = ""
        prompt = user_content

        for attempt in range(max_parse_retries + 1):
            response = self.complete(
                model=model,
                system=system,
                user_content=prompt,
                effort=effort,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                output_schema=schema,
            )
            total_usage = total_usage.add(response.usage)

            try:
                payload = json.loads(response.text)
            except json.JSONDecodeError as exc:
                last_error = f"response was not valid JSON: {exc}"
            else:
                try:
                    return response_model.model_validate(payload), total_usage
                except ValidationError as exc:
                    last_error = f"response did not match schema: {exc}"

            if attempt < max_parse_retries:
                logger.warning("Structured output invalid (%s); retrying.", last_error)
                # Tell the model concretely what was wrong. A bare "try again"
                # tends to reproduce the same mistake.
                prompt = (
                    f"{user_content}\n\n"
                    f"Your previous response was rejected: {last_error}\n"
                    f"Return ONLY a JSON object matching the required schema."
                )

        raise LLMError(
            f"Could not obtain valid structured output from {model} "
            f"after {max_parse_retries + 1} attempt(s): {last_error}"
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Construct an :class:`LLMClient`.

    A function rather than a module-level singleton so tests can build one with
    injected settings and a fake SDK client.

    Args:
        settings: Optional settings override.

    Returns:
        A ready-to-use client.
    """
    return LLMClient(settings=settings)
