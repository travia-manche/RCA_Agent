"""Secret and PII redaction.

This is the first thing that touches log content and it runs before anything
else - before the model sees text, before an excerpt is persisted, before a
description is embedded into the vector index.

Design decisions worth knowing:

* **Typed placeholders, not blanket masking.** ``<REDACTED:AWS_ACCESS_KEY>``
  tells the model *what kind* of thing was removed, which preserves the signal
  that matters for classification ("an AWS credential appeared here") while
  removing the value. Replacing everything with ``***`` destroys that.
* **Order matters.** Specific patterns run before general ones so that an AWS
  key is tagged as an AWS key rather than swallowed by the generic
  high-entropy-token rule.
* **Entropy backstop.** Pattern matching only catches secret formats we
  anticipated. A length-plus-entropy heuristic catches novel ones. It is tuned
  conservatively - false positives in a log excerpt cost a little context, a
  missed credential in a vector index is permanent.

Pure stdlib by design: this module is the one that must never fail to import.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Pattern


@dataclass(slots=True)
class RedactionRule:
    """One named redaction pattern.

    Attributes:
        name: Placeholder label, e.g. ``AWS_ACCESS_KEY``.
        pattern: Compiled regex. Capture group 1, when present, marks the
            portion to replace; otherwise the whole match is replaced. The
            group lets a rule match surrounding context (``password=``) while
            only redacting the value.
        description: Why the rule exists, for the audit trail.
    """

    name: str
    pattern: Pattern[str]
    description: str = ""


@dataclass(slots=True)
class RedactionReport:
    """What a redaction pass removed.

    Attributes:
        text: The redacted output.
        counts: Rule name to number of replacements.
    """

    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Total number of redactions performed.

        Returns:
            Sum across all rules.
        """
        return sum(self.counts.values())

    def summary(self) -> str:
        """One-line description suitable for an audit entry.

        Returns:
            e.g. ``"3 redactions: AWS_ACCESS_KEY=1, EMAIL=2"``, or
            ``"no redactions"``.
        """
        if not self.counts:
            return "no redactions"
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        return f"{self.total} redactions: {parts}"


# ---------------------------------------------------------------------------
# Rules, most specific first
# ---------------------------------------------------------------------------

DEFAULT_RULES: list[RedactionRule] = [
    # --- Cloud credentials -------------------------------------------------
    RedactionRule(
        "AWS_ACCESS_KEY",
        re.compile(r"\b((?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16})\b"),
        "AWS access key id",
    ),
    RedactionRule(
        "AWS_SECRET_KEY",
        re.compile(
            r"(?i)\baws_?secret_?(?:access_?)?key\s*[=:]\s*[\"']?([A-Za-z0-9/+=]{40})[\"']?"
        ),
        "AWS secret access key",
    ),
    # --- Provider API keys -------------------------------------------------
    RedactionRule(
        "ANTHROPIC_API_KEY",
        re.compile(r"\b(sk-ant-[A-Za-z0-9_\-]{20,})\b"),
        "Anthropic API key",
    ),
    RedactionRule(
        "GITHUB_TOKEN",
        re.compile(r"\b((?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,})\b"),
        "GitHub token",
    ),
    RedactionRule(
        "SLACK_TOKEN",
        re.compile(r"\b(xox[baprs]-[A-Za-z0-9\-]{10,})\b"),
        "Slack token",
    ),
    RedactionRule(
        "PRIVATE_KEY",
        re.compile(
            r"(-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"
            r"[\s\S]*?-----END (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----)"
        ),
        "PEM private key block",
    ),
    RedactionRule(
        "JWT",
        re.compile(r"\b(eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})\b"),
        "JSON Web Token",
    ),
    # --- Connection strings -------------------------------------------------
    # Redacts only the password portion, keeping host and database name -
    # those are genuinely useful for diagnosis.
    RedactionRule(
        "DB_CONNECTION_PASSWORD",
        re.compile(r"(?i)\b(?:mysql|postgres(?:ql)?|mongodb(?:\+srv)?|redis|amqp)://[^:/@\s]+:([^@\s]+)@"),
        "Password inside a database connection URL",
    ),
    # --- Generic key=value secrets -----------------------------------------
    RedactionRule(
        "GENERIC_SECRET",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|secret|token|api[_\-]?key|auth[_\-]?token|"
            r"access[_\-]?token|refresh[_\-]?token|client[_\-]?secret|private[_\-]?key)"
            r"\s*[=:]\s*[\"']?([^\s\"',;}{\]\[]{6,})[\"']?"
        ),
        "Secret-looking key=value pair",
    ),
    RedactionRule(
        "BEARER_TOKEN",
        re.compile(r"(?i)\bauthorization\s*[=:]\s*[\"']?(?:bearer|basic)\s+([A-Za-z0-9._\-+/=]{8,})"),
        "Authorization header value",
    ),
    # --- PII ----------------------------------------------------------------
    RedactionRule(
        "EMAIL",
        re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b"),
        "Email address",
    ),
    RedactionRule(
        "CREDIT_CARD",
        re.compile(r"\b((?:\d[ \-]*?){13,19})\b"),
        "Possible payment card number (Luhn-checked)",
    ),
    RedactionRule(
        "SSN",
        re.compile(r"\b(\d{3}-\d{2}-\d{4})\b"),
        "US social security number",
    ),
    RedactionRule(
        "IPV4",
        re.compile(r"\b((?:\d{1,3}\.){3}\d{1,3})\b"),
        "IPv4 address",
    ),
]

# Tokens shorter than this are never entropy-redacted: short high-entropy
# strings are usually hashes, ids or hex colours, not credentials.
_ENTROPY_MIN_LENGTH = 24
# Shannon entropy per character above which a token looks random. Base64
# secrets sit around 5.0-6.0; English words and dotted paths sit well below 4.
_ENTROPY_THRESHOLD = 4.2
_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-]{%d,}" % _ENTROPY_MIN_LENGTH)

# Matches an already-substituted placeholder. Later, more general rules must
# not re-redact what an earlier, more specific rule already handled - doing so
# would downgrade "<REDACTED:GITHUB_TOKEN>" to "<REDACTED:GENERIC_SECRET>" and
# throw away the very type information the placeholders exist to preserve.
_PLACEHOLDER_RE = re.compile(r"^<REDACTED:[A-Z_]+>$")

# Tokens matching these are never entropy-redacted. These are the shapes that
# look random but are load-bearing for debugging - redacting a stack frame or
# a git SHA makes an excerpt useless.
_ENTROPY_ALLOWLIST = re.compile(
    r"(?i)^(?:"
    r"[0-9a-f]{7,40}"                        # git SHAs / short hashes
    r"|(?:[A-Za-z_][A-Za-z0-9_]*\.){2,}[A-Za-z_][A-Za-z0-9_]*"  # dotted.class.paths
    r"|[A-Za-z_]+(?:_[A-Za-z0-9]+){2,}"      # SCREAMING_SNAKE identifiers
    r")$"
)


def _shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character.

    Args:
        value: The token to measure.

    Returns:
        Entropy in bits/char; 0.0 for an empty string. Random base64 scores
        around 5-6, English prose around 3-4.
    """
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _luhn_valid(digits: str) -> bool:
    """Check a numeric string against the Luhn algorithm.

    Long digit runs are common in logs (timestamps, ids, byte counts). Without
    this check the credit-card rule would redact most of them.

    Args:
        digits: A string that may contain separators.

    Returns:
        True if the digits form a Luhn-valid sequence of plausible card length.
    """
    cleaned = re.sub(r"[ \-]", "", digits)
    if not cleaned.isdigit() or not (13 <= len(cleaned) <= 19):
        return False
    total = 0
    parity = len(cleaned) % 2
    for index, char in enumerate(cleaned):
        digit = int(char)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _placeholder(name: str) -> str:
    """Format a redaction placeholder.

    Args:
        name: Rule name.

    Returns:
        e.g. ``"<REDACTED:EMAIL>"``.
    """
    return f"<REDACTED:{name}>"


def _apply_rule(text: str, rule: RedactionRule) -> tuple[str, int]:
    """Apply one rule to the text.

    Args:
        text: Input text.
        rule: The rule to apply.

    Returns:
        A ``(redacted_text, replacement_count)`` tuple.

    Note:
        Replacement walks matches in reverse so that earlier match offsets stay
        valid as the string is rewritten.
    """
    count = 0
    matches = list(rule.pattern.finditer(text))
    if not matches:
        return text, 0

    result = text
    for match in reversed(matches):
        # Group 1 when the rule defines one (redact the value, keep context),
        # otherwise the whole match.
        target_group = 1 if match.re.groups >= 1 else 0
        value = match.group(target_group)
        if not value:
            continue

        # Never re-redact a placeholder written by an earlier, more specific
        # rule. Rules run specific-to-general, so the first label to claim a
        # span is the most informative one and must win.
        if _PLACEHOLDER_RE.match(value.strip()):
            continue

        # Luhn-gate the card rule to avoid eating ordinary long numbers.
        if rule.name == "CREDIT_CARD" and not _luhn_valid(value):
            continue

        start, end = match.span(target_group)
        result = result[:start] + _placeholder(rule.name) + result[end:]
        count += 1

    return result, count


def _apply_entropy_backstop(text: str) -> tuple[str, int]:
    """Redact long, high-entropy tokens that no explicit rule matched.

    This is the catch-all for credential formats we did not anticipate. It is
    deliberately conservative: it only fires on tokens that are both long and
    statistically random, and the allowlist exempts the random-looking strings
    that are actually useful (git SHAs, dotted class paths).

    Args:
        text: Text that has already been through the explicit rules.

    Returns:
        A ``(redacted_text, replacement_count)`` tuple.
    """
    count = 0
    matches = list(_TOKEN_RE.finditer(text))
    if not matches:
        return text, 0

    result = text
    for match in reversed(matches):
        token = match.group(0)
        if _ENTROPY_ALLOWLIST.match(token):
            continue
        if token.startswith("<REDACTED:"):
            continue
        if _shannon_entropy(token) < _ENTROPY_THRESHOLD:
            continue
        start, end = match.span(0)
        result = result[:start] + _placeholder("HIGH_ENTROPY_TOKEN") + result[end:]
        count += 1

    return result, count


def redact(
    text: str,
    *,
    rules: list[RedactionRule] | None = None,
    entropy_backstop: bool = True,
) -> RedactionReport:
    """Remove secrets and PII from text.

    Args:
        text: Raw text, typically a log excerpt.
        rules: Override the rule set. Defaults to :data:`DEFAULT_RULES`.
        entropy_backstop: Whether to run the high-entropy heuristic after the
            explicit rules. Disable when processing content known to contain
            legitimate random-looking identifiers.

    Returns:
        A :class:`RedactionReport` with the cleaned text and per-rule counts.

    Examples:
        >>> report = redact("db error for user alice@example.com")
        >>> report.text
        'db error for user <REDACTED:EMAIL>'
        >>> report.counts
        {'EMAIL': 1}
    """
    if not text:
        return RedactionReport(text="", counts={})

    active_rules = rules if rules is not None else DEFAULT_RULES
    result = text
    counts: dict[str, int] = {}

    for rule in active_rules:
        result, hits = _apply_rule(result, rule)
        if hits:
            counts[rule.name] = counts.get(rule.name, 0) + hits

    if entropy_backstop:
        result, hits = _apply_entropy_backstop(result)
        if hits:
            counts["HIGH_ENTROPY_TOKEN"] = hits

    return RedactionReport(text=result, counts=counts)


def redact_text(text: str) -> str:
    """Convenience wrapper returning only the cleaned text.

    Args:
        text: Raw text.

    Returns:
        The redacted text.
    """
    return redact(text).text
