"""LLM access layer.

Agents depend on :class:`~aift.llm.client.LLMClient`, never on the SDK
directly, so the model backend can be swapped in one place.
"""

from aift.llm.client import (
    LLMClient,
    LLMError,
    LLMRefusalError,
    LLMResponse,
    get_llm_client,
)

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMRefusalError",
    "LLMResponse",
    "get_llm_client",
]
