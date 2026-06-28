"""
agent.py
========
Core AI Agent implementing the ReAct (Reasoning + Acting) paradigm.

Architecture overview
---------------------
The agent works in a loop:

    1. Build a prompt that includes the tool definitions, conversation history,
       and the user's question.
    2. Ask an LLM (Gemini, OpenAI, or the built-in Simulator) for the next
       Thought/Action pair.
    3. Parse the response to extract either:
         - Action + Action Input  → call the tool, add Observation to history
         - Final Answer           → return the answer to the caller
    4. Repeat until a Final Answer is produced or MAX_ITERATIONS is reached.

Two operating modes
-------------------
live       → real LLM calls via google-genai (Gemini) or openai SDK.
simulated  → deterministic rule-based reasoning engine that mirrors the
             ReAct format exactly — zero API calls, works offline.

Public API
----------
    run_agent(question: str) -> str

    run_agent_with_trace(question: str) -> tuple[str, list[dict]]
        Returns (final_answer, trace_steps) for the Streamlit UI.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from tools import get_order, get_product, search_products
from utils import (
    attach_capturing_handler,
    clear_captured_logs,
    config,
    extract_order_ids,
    extract_product_ids,
    format_observation,
    format_tool_call,
    setup_logging,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
setup_logging()
attach_capturing_handler()  # capture all logs for Streamlit display
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class LLMQuotaError(RuntimeError):
    """Raised when the LLM API returns a quota / billing / auth error.

    Catching this separately lets the agent loop fall back to Simulated Mode
    instead of crashing the entire Streamlit app.
    """


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_ITERATIONS: int = config.max_iterations

# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
# Each entry describes a tool so it can be included in the LLM prompt and
# dispatched at runtime.  Adding a new tool = adding one entry here.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "get_order": {
        "fn": get_order,
        "description": (
            "Fetch details for a specific customer order. "
            "Input: the order ID string, e.g. 'ORD-1002'. "
            "Returns order status, tracking number, estimated delivery, and "
            "the list of products in the order. "
            "Returns an error if the order ID does not exist."
        ),
        "input_example": "ORD-1002",
    },
    "search_products": {
        "fn": search_products,
        "description": (
            "Search the product catalogue using free-text keywords. "
            "Input: a search query string, e.g. 'running shoes'. "
            "Returns a list of matching products with id, name, category, "
            "price, and stock. Returns an empty list if nothing matches."
        ),
        "input_example": "running shoes",
    },
    "get_product": {
        "fn": get_product,
        "description": (
            "Fetch full details for a specific product by its ID. "
            "Input: the product ID string, e.g. 'P-101'. "
            "Returns name, category, price, stock, and description. "
            "Returns an error if the product ID does not exist."
        ),
        "input_example": "P-101",
    },
}

TOOL_NAMES: str = ", ".join(TOOL_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are a helpful and professional AI customer support agent for an online store.

You have access to the following tools to help answer customer questions:

{chr(10).join(
    f"- {name}: {info['description']}"
    for name, info in TOOL_REGISTRY.items()
)}

IMPORTANT RULES:
1. Never fabricate, guess, or hallucinate product names, order IDs, prices, or any data.
2. Only use information returned by the tools.
3. If a tool returns an error or empty results, say so clearly and helpfully.
4. Always be polite, concise, and customer-friendly in your Final Answer.

You must respond using EXACTLY the following format on every turn until you give a Final Answer:

Thought: <your step-by-step reasoning about what to do next>
Action: <one of: {TOOL_NAMES}>
Action Input: <the exact input string to pass to the tool>

When you have enough information to answer the customer, respond with:

Final Answer: <your complete, friendly answer to the customer>

Do NOT mix Action and Final Answer in the same response.
Do NOT output anything before "Thought:" or after "Final Answer:".
""".strip()


def _build_prompt(question: str, history: list[dict[str, str]]) -> str:
    """Construct the full prompt from system instructions + scratchpad history.

    Parameters
    ----------
    question:
        The customer's original question.
    history:
        List of dicts with keys ``role`` and ``content``.  Roles used:
        ``user``, ``assistant``, ``observation``.

    Returns
    -------
    str
        The complete prompt ready to send to the LLM.
    """
    prompt_parts = [SYSTEM_PROMPT, "", f"Customer Question: {question}", ""]

    for entry in history:
        role = entry["role"]
        content = entry["content"]
        if role == "assistant":
            prompt_parts.append(content)
        elif role == "observation":
            prompt_parts.append(f"Observation: {content}")

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------


def _call_gemini(prompt: str) -> str:
    """Send *prompt* to the Gemini API and return the text response.

    The google-generativeai package is optional — the import is intentionally
    lazy so the app never crashes if the package is not installed.
    """
    try:
        import google.generativeai as genai  # type: ignore  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "google-generativeai is not installed. "
            "Run: pip install google-generativeai  OR switch to OpenAI by "
            "setting LLM_PROVIDER=openai in your .env file."
        ) from exc

    try:
        genai.configure(api_key=config.gemini_api_key)
        model = genai.GenerativeModel(config.gemini_model)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini API call failed: %s", exc)
        raise


def _call_openai(prompt: str) -> str:
    """Send *prompt* to the OpenAI API and return the text response.

    Uses the ``openai`` SDK which is listed in requirements.txt and is
    always available in this project.

    Raises
    ------
    LLMQuotaError
        When the OpenAI API returns a 429 (quota exceeded) or 401
        (invalid key) so the caller can fall back to Simulated Mode.
    """
    try:
        from openai import OpenAI, RateLimitError, AuthenticationError  # type: ignore  # noqa: PLC0415

        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model=config.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()
    except RateLimitError as exc:
        logger.warning(
            "[LLM] OpenAI quota exceeded (429). Falling back to Simulated Mode. "
            "Add billing at https://platform.openai.com/account/billing — error: %s", exc
        )
        raise LLMQuotaError(
            "OpenAI quota exceeded. The agent has automatically switched to "
            "Simulated Mode. To use Live LLM mode, add billing to your OpenAI "
            "account at https://platform.openai.com/account/billing"
        ) from exc
    except AuthenticationError as exc:
        logger.warning(
            "[LLM] OpenAI authentication failed (401). Check your API key. Error: %s", exc
        )
        raise LLMQuotaError(
            "OpenAI API key is invalid or missing. The agent has switched to "
            "Simulated Mode. Please check your OPENAI_API_KEY in the .env file."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenAI API call failed: %s", exc)
        raise


def _call_llm(prompt: str) -> str:
    """Dispatch to the configured LLM provider.

    Default provider is **OpenAI**.  Set ``LLM_PROVIDER=gemini`` in your
    `.env` file to use Gemini instead.  Falls back to the alternate provider
    automatically if the primary one fails.
    """
    provider = config.active_provider
    logger.info("[LLM] Calling provider: %s", provider)

    if provider == "openai":
        return _call_openai(prompt)
    elif provider == "gemini":
        return _call_gemini(prompt)
    else:
        # Unknown provider — try OpenAI as safe default
        logger.warning("[LLM] Unknown provider '%s', falling back to OpenAI.", provider)
        return _call_openai(prompt)


# ---------------------------------------------------------------------------
# Simulated ReAct engine (zero-dependency fallback)
# ---------------------------------------------------------------------------

class _SimulatedLLM:
    """Deterministic rule-based LLM simulator implementing the ReAct format.

    This class mirrors the reasoning loop a real LLM would follow for the
    standard query types, without any API calls.  It is intentionally
    transparent so interviewers can trace every decision.

    The simulator tracks a state machine:
      - Which tools have been called this run (to avoid re-calling).
      - The observations returned by each tool.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset state for a new question."""
        self._step: int = 0
        self._called_tools: dict[str, Any] = {}
        self._question: str = ""
        self._intent: str = ""
        self._order_id: str | None = None
        self._product_id: str | None = None
        self._price_filter: float | None = None

    def initialise(self, question: str) -> None:
        """Detect intent and extract entities from the raw question."""
        self.reset()
        self._question = question
        q_lower = question.lower()

        # Extract any explicit IDs
        order_ids = extract_order_ids(question)
        product_ids = extract_product_ids(question)
        self._order_id = order_ids[0] if order_ids else None
        self._product_id = product_ids[0] if product_ids else None

        # Extract price filter (e.g. "under ₹8000", "less than 10000")
        price_match = re.search(
            r"(?:under|below|less than|cheaper than|max|maximum)\s*(?:₹|rs\.?)?\s*(\d+(?:\.\d+)?)",
            q_lower,
        )
        if price_match:
            self._price_filter = float(price_match.group(1))

        # Determine primary intent
        if self._order_id:
            if "cheaper" in q_lower or "alternative" in q_lower or "similar" in q_lower:
                self._intent = "cheaper_alternative_from_order"
            else:
                self._intent = "order_lookup"
        elif "cheaper" in q_lower or "alternative" in q_lower:
            # No order ID given — need to ask, but may have product ID
            if self._product_id:
                self._intent = "cheaper_alternative_from_product"
            elif self._order_id:
                self._intent = "cheaper_alternative_from_order"
            else:
                self._intent = "missing_order_id"
        elif self._product_id:
            self._intent = "product_lookup"
        elif any(
            kw in q_lower
            for kw in ["search", "find", "show", "looking for", "need", "want", "buy"]
        ) or (not self._order_id and not self._product_id):
            self._intent = "product_search"
        else:
            self._intent = "product_search"

        logger.info(
            "[Simulator] Detected intent='%s', order_id=%s, product_id=%s, price_filter=%s",
            self._intent,
            self._order_id,
            self._product_id,
            self._price_filter,
        )

    def _extract_search_query(self) -> str:
        """Infer a clean search query from the question text."""
        q = self._question.lower()
        # Drop emojis & special symbols
        q = re.sub(r"[^\w\s-]", "", q)
        # Strip filler words
        noise = [
            "show me", "find", "search for", "i want", "i need",
            "looking for", "can you", "please", "i'd like", "do you have",
            "is there", "are there", "any", "a", "the",
        ]
        for n in noise:
            q = q.replace(n, " ")
        # Strip price filters
        q = re.sub(
            r"(?:under|below|less than|cheaper than|max|maximum)\s*(?:₹|rs\.?)?\s*\d+(?:\.\d+)?",
            "",
            q,
        )
        return " ".join(q.split()).strip() or "product"


    def generate(self, prompt: str) -> str:  # noqa: ARG002
        """Generate the next ReAct step based on current state.

        The ``prompt`` argument is accepted for API compatibility but the
        simulator uses its internal state instead.
        """
        self._step += 1
        intent = self._intent
        called = self._called_tools

        # ------------------------------------------------------------------ #
        #  Intent: order_lookup                                                 #
        # ------------------------------------------------------------------ #
        if intent == "order_lookup":
            if "get_order" not in called:
                return (
                    f"Thought: The customer wants to know the status of an order. "
                    f"I should call get_order with the order ID they provided.\n"
                    f"Action: get_order\n"
                    f"Action Input: {self._order_id}"
                )
            # Already have the order — formulate final answer
            obs = called["get_order"]
            if "error" in obs:
                return (
                    f"Final Answer: I'm sorry, I couldn't find any order with the ID "
                    f"**{self._order_id}**. Please double-check the order ID and try "
                    f"again, or contact our support team for further help."
                )
            status = obs.get("status", "Unknown")
            tracking = obs.get("tracking_number")
            delivery = obs.get("estimated_delivery")
            products_str = ", ".join(
                p["name"] for p in obs.get("products", [])
            )
            tracking_info = (
                f"Your tracking number is **{tracking}**. " if tracking else ""
            )
            delivery_info = (
                f"Estimated delivery: **{delivery}**. " if delivery else ""
            )
            return (
                f"Final Answer: Your order **{obs['order_id']}** "
                f"({products_str}) is currently **{status}**. "
                f"{tracking_info}{delivery_info}"
                f"If you need further assistance, feel free to ask!"
            )

        # ------------------------------------------------------------------ #
        #  Intent: product_lookup                                              #
        # ------------------------------------------------------------------ #
        if intent == "product_lookup":
            if "get_product" not in called:
                return (
                    f"Thought: The customer is asking about a specific product. "
                    f"I'll use get_product to fetch its details.\n"
                    f"Action: get_product\n"
                    f"Action Input: {self._product_id}"
                )
            obs = called["get_product"]
            if "error" in obs:
                return (
                    f"Final Answer: I'm sorry, I couldn't find a product with the ID "
                    f"**{self._product_id}**. Please verify the product ID."
                )
            return (
                f"Final Answer: Here are the details for **{obs['name']}** "
                f"(ID: {obs['product_id']}):\n"
                f"- **Price:** ₹{obs['price']:.2f}\n"
                f"- **Category:** {obs.get('category', 'N/A')}\n"
                f"- **In Stock:** {obs.get('stock', 'N/A')} units\n"
                f"- **Description:** {obs.get('description', 'N/A')}\n\n"
                f"Would you like to place an order or need any other help?"
            )

        # ------------------------------------------------------------------ #
        #  Intent: product_search                                              #
        # ------------------------------------------------------------------ #
        if intent == "product_search":
            if "search_products" not in called:
                query = self._extract_search_query()
                return (
                    f"Thought: The customer is looking for products. "
                    f"I'll search the catalogue with their query.\n"
                    f"Action: search_products\n"
                    f"Action Input: {query}"
                )
            results = called["search_products"]
            if not results:
                return (
                    f"Final Answer: I'm sorry, I couldn't find any products matching "
                    f"your request. Could you try different keywords or browse our "
                    f"full catalogue?"
                )
            # Apply price filter if specified
            filtered = results
            if self._price_filter is not None:
                filtered = [
                    p for p in results if p.get("price", 9999) <= self._price_filter
                ]
                if not filtered:
                    price_str = f"₹{self._price_filter:.0f}"
                    return (
                        f"Final Answer: I found some products matching your search, but "
                        f"unfortunately none of them are priced under {price_str}. "
                        f"Here are all available options:\n"
                        + "\n".join(
                            f"- **{p['name']}** — ₹{p['price']:.2f}"
                            for p in results
                        )
                    )
            lines = [
                f"- **{p['name']}** (ID: {p['product_id']}) — "
                f"₹{p['price']:.2f} | Stock: {p['stock']} units"
                for p in filtered
            ]
            price_note = (
                f" under ₹{self._price_filter:.0f}" if self._price_filter else ""
            )
            return (
                f"Final Answer: Here are the products I found{price_note}:\n"
                + "\n".join(lines)
                + "\n\nWould you like more details on any of these?"
            )

        # ------------------------------------------------------------------ #
        #  Intent: cheaper_alternative_from_order                              #
        # ------------------------------------------------------------------ #
        if intent == "cheaper_alternative_from_order":
            if "get_order" not in called:
                return (
                    f"Thought: The customer wants a cheaper alternative to a product "
                    f"in their order. I first need to look up the order to find out "
                    f"which product they purchased.\n"
                    f"Action: get_order\n"
                    f"Action Input: {self._order_id}"
                )

            order_obs = called["get_order"]
            if "error" in order_obs:
                return (
                    f"Final Answer: I couldn't find order **{self._order_id}**. "
                    f"Please check the order ID and try again."
                )

            products_in_order = order_obs.get("products", [])
            if not products_in_order:
                return "Final Answer: Your order doesn't appear to contain any products."

            # Use the first product in the order
            first_product = products_in_order[0]
            pid = first_product.get("product_id", "")
            self._product_id = pid

            if "get_product" not in called:
                return (
                    f"Thought: The order contains product {pid}. Now I need to get "
                    f"its full details — especially the price — so I can compare.\n"
                    f"Action: get_product\n"
                    f"Action Input: {pid}"
                )

            product_obs = called["get_product"]
            if "error" in product_obs:
                return (
                    f"Final Answer: I found your order but couldn't retrieve product "
                    f"details for {pid}. Please contact support."
                )

            original_price = product_obs.get("price", 0)
            original_name = product_obs.get("name", "your product")
            search_query = " ".join(
                w for w in original_name.split()
                if w.lower() not in ("the", "a", "an", "gen", "2nd", "pro")
            )

            if "search_products" not in called:
                return (
                    f"Thought: The original product is '{original_name}' at "
                    f"${original_price:.2f}. Now I'll search for similar products "
                    f"to find cheaper alternatives.\n"
                    f"Action: search_products\n"
                    f"Action Input: {search_query}"
                )

            search_results = called["search_products"]
            # Filter to cheaper alternatives only (excluding the same product)
            cheaper = [
                p for p in search_results
                if p.get("price", 9999) < original_price
                and p.get("product_id") != self._product_id
            ]

            if not cheaper:
                return (
                    f"Final Answer: I looked for alternatives to your **{original_name}** "
                    f"(₹{original_price:.2f}) but couldn't find any cheaper options in "
                    f"our current catalogue. Your purchase is actually one of our best "
                    f"value options in that category!"
                )

            cheaper_sorted = sorted(cheaper, key=lambda p: p["price"])
            lines = [
                f"- **{p['name']}** (ID: {p['product_id']}) — "
                f"₹{p['price']:.2f} (save ₹{original_price - p['price']:.2f})"
                for p in cheaper_sorted
            ]
            return (
                f"Final Answer: Your order includes **{original_name}** at "
                f"**₹{original_price:.2f}**. Here are some cheaper alternatives "
                f"available in our store:\n"
                + "\n".join(lines)
                + "\n\nWould you like to know more about any of these?"
            )

        # ------------------------------------------------------------------ #
        #  Intent: cheaper_alternative_from_product                            #
        # ------------------------------------------------------------------ #
        if intent == "cheaper_alternative_from_product":
            if "get_product" not in called:
                return (
                    f"Thought: The customer wants a cheaper alternative to product "
                    f"{self._product_id}. I'll fetch that product's details first.\n"
                    f"Action: get_product\n"
                    f"Action Input: {self._product_id}"
                )
            product_obs = called["get_product"]
            if "error" in product_obs:
                return (
                    f"Final Answer: I couldn't find product **{self._product_id}**. "
                    f"Please check the ID."
                )
            original_price = product_obs.get("price", 0)
            original_name = product_obs.get("name", "your product")
            if "search_products" not in called:
                return (
                    f"Thought: The product is '{original_name}' at ${original_price:.2f}. "
                    f"I'll search for similar products now.\n"
                    f"Action: search_products\n"
                    f"Action Input: {original_name}"
                )
            search_results = called["search_products"]
            cheaper = [
                p for p in search_results
                if p.get("price", 9999) < original_price
                and p.get("product_id") != self._product_id
            ]
            if not cheaper:
                return (
                    f"Final Answer: I couldn't find any products cheaper than "
                    f"**{original_name}** (₹{original_price:.2f}) in the same category."
                )
            lines = [
                f"- **{p['name']}** (ID: {p['product_id']}) — ₹{p['price']:.2f}"
                for p in sorted(cheaper, key=lambda x: x["price"])
            ]
            return (
                f"Final Answer: Cheaper alternatives to **{original_name}** "
                f"(₹{original_price:.2f}):\n" + "\n".join(lines)
            )

        # ------------------------------------------------------------------ #
        #  Intent: missing_order_id                                            #
        # ------------------------------------------------------------------ #
        if intent == "missing_order_id":
            return (
                "Final Answer: I'd love to help you find a cheaper alternative! "
                "To do that, I need your order ID (e.g. ORD-1002). "
                "Could you please share it?"
            )

        # Fallback — treat as a product search
        self._intent = "product_search"
        query = self._extract_search_query()
        return (
            f"Thought: I'm not sure exactly what the customer needs. "
            f"I'll try a product search based on their question.\n"
            f"Action: search_products\n"
            f"Action Input: {query}"
        )


# Singleton simulator instance (stateful per-question, reset each run)
_simulator = _SimulatedLLM()


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

_ACTION_RE = re.compile(
    r"Action\s*:\s*(?P<action>\w+)\s*\nAction\s+Input\s*:\s*(?P<input>.+?)(?=\n|$)",
    re.DOTALL | re.IGNORECASE,
)
_FINAL_RE = re.compile(
    r"Final\s+Answer\s*:\s*(?P<answer>.+)",
    re.DOTALL | re.IGNORECASE,
)


def _parse_llm_output(text: str) -> dict[str, str]:
    """Parse a single LLM turn into structured fields.

    Returns
    -------
    dict with one of these shapes:
        {"type": "action",       "action": ..., "input": ...}
        {"type": "final_answer", "answer": ...}
        {"type": "unknown",      "raw": ...}
    """
    # Final Answer takes priority
    final_match = _FINAL_RE.search(text)
    if final_match:
        return {"type": "final_answer", "answer": final_match.group("answer").strip()}

    action_match = _ACTION_RE.search(text)
    if action_match:
        return {
            "type": "action",
            "action": action_match.group("action").strip(),
            "input": action_match.group("input").strip(),
        }

    return {"type": "unknown", "raw": text}


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------


def _execute_tool(tool_name: str, tool_input: str) -> Any:
    """Look up and call the named tool, returning its output.

    Parameters
    ----------
    tool_name:
        One of the keys in ``TOOL_REGISTRY``.
    tool_input:
        The raw string input to pass to the tool.

    Returns
    -------
    Any
        Whatever the tool function returns (dict or list).
    """
    tool_entry = TOOL_REGISTRY.get(tool_name)
    if tool_entry is None:
        logger.error("[Agent] Unknown tool requested: '%s'", tool_name)
        return {"error": f"Tool '{tool_name}' is not available."}

    fn = tool_entry["fn"]
    logger.info("[Agent] %s", format_tool_call(tool_name, tool_input))

    try:
        result = fn(tool_input)
    except Exception as exc:  # noqa: BLE001
        logger.error("[Agent] Tool '%s' raised an exception: %s", tool_name, exc)
        result = {"error": str(exc)}

    logger.info("[Agent] Tool '%s' returned: %s", tool_name, format_observation(result)[:300])
    return result


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------


def _react_loop(
    question: str,
    mode: str,
    trace: list[dict] | None = None,
) -> str:
    """Execute the ReAct reasoning loop and return the final answer.

    Parameters
    ----------
    question:
        The customer's question.
    mode:
        ``'live'`` or ``'simulated'``.
    trace:
        If provided, each step dict is appended for later rendering.

    Returns
    -------
    str
        The agent's final customer-friendly answer.
    """
    history: list[dict[str, str]] = []
    _simulator.initialise(question)
    # Track whether we had to fall back to simulated mid-run
    _fallback_reason: str | None = None

    for iteration in range(1, MAX_ITERATIONS + 1):
        logger.info("[Agent] --- Iteration %d / %d ---", iteration, MAX_ITERATIONS)

        # Build prompt & call LLM or simulator
        prompt = _build_prompt(question, history)
        if mode == "live":
            try:
                raw_output = _call_llm(prompt)
            except LLMQuotaError as quota_err:
                # Auto-fallback: switch this run to simulated mode
                logger.warning(
                    "[Agent] Switching to Simulated Mode due to API error: %s", quota_err
                )
                _fallback_reason = str(quota_err)
                mode = "simulated"
                # Re-initialise simulator (it may not have been set up)
                _simulator.initialise(question)
                raw_output = _simulator.generate(prompt)
        else:
            raw_output = _simulator.generate(prompt)

        logger.debug("[LLM Output]\n%s", raw_output)

        # Record assistant turn in history
        history.append({"role": "assistant", "content": raw_output})

        # Parse output
        parsed = _parse_llm_output(raw_output)

        if parsed["type"] == "final_answer":
            answer = parsed["answer"]
            logger.info("[Agent] Final answer produced after %d iteration(s).", iteration)
            if trace is not None:
                trace.append(
                    {
                        "step": iteration,
                        "type": "final_answer",
                        "content": raw_output,
                        "answer": answer,
                    }
                )
            return answer

        if parsed["type"] == "action":
            tool_name = parsed["action"]
            tool_input = parsed["input"]

            logger.info(
                "[Agent] Dispatching tool: %s | Input: %s", tool_name, tool_input
            )

            # Execute tool
            observation = _execute_tool(tool_name, tool_input)
            obs_str = format_observation(observation)

            # Store in simulator state so it can reference results
            if mode == "simulated":
                _simulator._called_tools[tool_name] = observation  # noqa: SLF001

            # Add observation to history
            history.append({"role": "observation", "content": obs_str})

            if trace is not None:
                trace.append(
                    {
                        "step": iteration,
                        "type": "action",
                        "content": raw_output,
                        "tool": tool_name,
                        "tool_input": tool_input,
                        "observation": obs_str,
                    }
                )

        else:
            # Unknown output — log and try to continue
            logger.warning(
                "[Agent] Could not parse LLM output at iteration %d: %s",
                iteration,
                raw_output[:200],
            )
            if trace is not None:
                trace.append(
                    {
                        "step": iteration,
                        "type": "unknown",
                        "content": raw_output,
                    }
                )

    # Exceeded max iterations
    logger.error("[Agent] Reached MAX_ITERATIONS (%d) without a Final Answer.", MAX_ITERATIONS)
    return (
        "I'm sorry, I wasn't able to fully process your request at this time. "
        "Please try rephrasing your question or contact our support team for help."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_agent(question: str) -> str:
    """Answer a customer question using the AI agent.

    This is the primary public entry point.  It automatically chooses
    between live LLM mode and the simulated ReAct engine based on the
    environment configuration.

    Parameters
    ----------
    question:
        A natural-language customer question, e.g.
        ``"Where is my order ORD-1002?"``

    Returns
    -------
    str
        A customer-friendly response.  Never returns raw JSON or tool output.

    Examples
    --------
    >>> run_agent("Where is order ORD-1002?")
    "Your order ORD-1002 (Nike Air Zoom Running Shoes) is currently Shipped. ..."
    """
    if not question or not question.strip():
        return "Hello! How can I assist you today? Please ask me anything about your orders or our products."

    mode = config.effective_mode
    logger.info("[Agent] Starting run | mode=%s | question=%r", mode, question)
    clear_captured_logs()  # fresh log capture for each question

    answer = _react_loop(question, mode)

    logger.info("[Agent] Run complete.")
    return answer


def run_agent_with_trace(question: str) -> tuple[str, list[dict]]:
    """Like ``run_agent`` but also returns the full reasoning trace.

    Used by the Streamlit UI to display the step-by-step thought process.

    Parameters
    ----------
    question:
        The customer's question.

    Returns
    -------
    tuple[str, list[dict]]
        ``(answer, trace)`` where:
        - ``answer`` is the final customer-friendly response.
        - ``trace`` is a list of step dicts.
    """
    if not question or not question.strip():
        return (
            "Hello! How can I assist you today? Please ask me anything about your orders or our products.",
            [],
        )

    mode = config.effective_mode
    logger.info("[Agent] Starting run (with trace) | mode=%s | question=%r", mode, question)
    clear_captured_logs()

    trace: list[dict] = []
    answer = _react_loop(question, mode, trace=trace)

    logger.info("[Agent] Run complete. Trace has %d step(s).", len(trace))
    return answer, trace

