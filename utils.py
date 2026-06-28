"""
utils.py
========
Logging, formatting, and configuration utilities for the Customer Support
AI Agent.

Key responsibilities
--------------------
- Load and validate environment configuration (.env file).
- Provide a CapturingHandler so that structured agent logs can be collected
  and later surfaced in the Streamlit UI (instead of just going to stdout).
- Provide pretty-print helpers for tool inputs/outputs.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment / Config
# ---------------------------------------------------------------------------

# Load .env file from the project root (if present).
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


@dataclass
class AgentConfig:
    """Centralised configuration parsed from environment variables."""

    # Which LLM provider to prefer: 'gemini' | 'openai'
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "openai").lower()
    )

    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None
    )
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-1.5-flash-latest")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    max_iterations: int = field(
        default_factory=lambda: int(os.getenv("MAX_ITERATIONS", "8"))
    )

    # 'live' | 'simulated' | '' (auto — defaults to simulated)
    _agent_mode: str = field(
        default_factory=lambda: os.getenv("AGENT_MODE", "simulated").strip().lower()
    )

    @property
    def effective_mode(self) -> str:
        """Return 'live' or 'simulated' based on config.

        Default is **simulated** (free, no API key required).
        Set ``AGENT_MODE=live`` in your .env file to use a real LLM.
        """
        # Explicit simulated — always honour it
        if self._agent_mode == "simulated":
            return "simulated"
        # Explicit live — only allow if a key is actually present
        if self._agent_mode == "live":
            if self.openai_api_key or self.gemini_api_key:
                return "live"
            # Key missing — fall back gracefully
            return "simulated"
        # Empty / unknown → simulated (safe default)
        return "simulated"

    @property
    def active_api_key(self) -> str | None:
        """Return the API key for the active provider."""
        if self.llm_provider == "gemini":
            return self.gemini_api_key or self.openai_api_key
        return self.openai_api_key or self.gemini_api_key

    @property
    def active_provider(self) -> str:
        """Return the provider that actually has a key configured.

        Priority: respects llm_provider setting, then falls back to whichever
        key is available — OpenAI first, then Gemini.
        """
        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        # Fallback: prefer OpenAI when no explicit provider is set
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        return self.llm_provider


# Singleton config instance used throughout the codebase
config = AgentConfig()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logging() -> None:
    """Configure the root logger with a human-readable format."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


class CapturingHandler(logging.Handler):
    """A logging handler that stores log records in a list.

    Used to capture agent trace logs during a run so they can be surfaced
    in the Streamlit UI via ``get_captured_logs()``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        self._records.append(record)

    def get_logs(self) -> list[logging.LogRecord]:
        """Return a copy of captured records."""
        return list(self._records)

    def clear(self) -> None:
        """Clear all captured records."""
        self._records.clear()


# Module-level capturing handler — attach to any logger you want to capture.
capturing_handler = CapturingHandler()
capturing_handler.setLevel(logging.DEBUG)


def attach_capturing_handler(logger_name: str = "") -> None:
    """Attach the capturing handler to the named logger ('' = root)."""
    target = logging.getLogger(logger_name)
    if capturing_handler not in target.handlers:
        target.addHandler(capturing_handler)


def get_captured_logs() -> list[dict[str, str]]:
    """Return all captured log records as simple dicts for easy rendering.

    Returns
    -------
    list[dict]
        Each dict has keys: ``level``, ``name``, ``message``.
    """
    return [
        {
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        for record in capturing_handler.get_logs()
    ]


def clear_captured_logs() -> None:
    """Clear the capturing handler's buffer."""
    capturing_handler.clear()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def pretty_json(obj: Any, indent: int = 2) -> str:
    """Serialise *obj* to an indented JSON string."""
    return json.dumps(obj, indent=indent, ensure_ascii=False)


def format_tool_call(tool_name: str, tool_input: str | dict) -> str:
    """Format a tool call for display in logs and UI.

    Parameters
    ----------
    tool_name:
        Name of the tool, e.g. ``"get_order"``.
    tool_input:
        The raw input passed to the tool.

    Returns
    -------
    str
        A single-line display string.
    """
    if isinstance(tool_input, dict):
        tool_input = pretty_json(tool_input)
    return f"🔧 {tool_name}({tool_input})"


def format_observation(observation: Any) -> str:
    """Format a tool observation for inclusion in the agent prompt.

    Parameters
    ----------
    observation:
        Raw tool output (dict, list, or str).

    Returns
    -------
    str
        Compact string representation.
    """
    if isinstance(observation, (dict, list)):
        return pretty_json(observation)
    return str(observation)


def extract_order_ids(text: str) -> list[str]:
    """Extract all order IDs (pattern: ORD-XXXX) from *text*.

    Parameters
    ----------
    text:
        Free-form user input or agent response.

    Returns
    -------
    list[str]
        Unique order IDs found, e.g. ``["ORD-1002"]``.
    """
    import re

    return list(dict.fromkeys(re.findall(r"\bORD-\d+\b", text, re.IGNORECASE)))


def extract_product_ids(text: str) -> list[str]:
    """Extract all product IDs (pattern: P-XXX) from *text*.

    Parameters
    ----------
    text:
        Free-form user input or agent response.

    Returns
    -------
    list[str]
        Unique product IDs found, e.g. ``["P-101"]``.
    """
    import re

    return list(dict.fromkeys(re.findall(r"\bP-\d+\b", text, re.IGNORECASE)))
