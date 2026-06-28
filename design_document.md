# Design Document — ShopBot AI Customer Support Agent

**Author:** AI Engineering Team  
**Date:** June 2026  
**Version:** 1.0

---

## 1. Executive Summary

ShopBot AI is a customer support agent for an online store. Its primary goal is to accurately answer customer questions about orders and products by autonomously reasoning about which backend tools to call, in what sequence, and how to interpret and combine their outputs — without ever fabricating information.

This document explains the key architectural decisions made during the design and implementation of this system.

---

## 2. Architectural Choices

### 2.1 Why ReAct (Reasoning + Acting)?

Three approaches were considered:

| Approach | Pros | Cons |
|----------|------|------|
| **Direct Prompting** | Simple | Cannot handle multi-step queries; must pre-inject all data |
| **Function Calling (OpenAI/Gemini native)** | Structured, reliable tool dispatch | Vendor-specific; less portable; harder to trace |
| **ReAct (chosen)** | Transparent, debuggable, portable, extensible | Slightly more prompt engineering required |

ReAct was chosen because it makes the agent's reasoning **fully observable** — every `Thought`, `Action`, and `Observation` is logged and displayed to the user. This is critical for a demo/interview context and for production debuggability.

ReAct also naturally supports **tool chaining** without special orchestration logic. The loop simply continues until the LLM decides it has enough information to produce a `Final Answer`.

### 2.2 Dual-Mode Design (Live + Simulated)

A key requirement is that the project must work offline for interviewers and evaluators who may not have an API key. To solve this, we implemented two execution paths sharing the **identical** agent loop, tool dispatcher, and response parser:

```
run_agent(question)
    │
    ├── mode == 'live'      → _call_llm(prompt) → [Gemini / OpenAI]
    └── mode == 'simulated' → _SimulatedLLM.generate(prompt)
```

Both paths produce output in the same `Thought/Action/Final Answer` format. The parser and tool executor are completely shared. This means the simulated mode is not a "fake" — it genuinely exercises the full tool chain.

---

## 3. Intent Recognition & Tool Routing

Intent detection in the simulated engine uses a lightweight rule system:

1. **Extract entities** — Scan for `ORD-XXXX` (order IDs) and `P-XXX` (product IDs) using regex.
2. **Keyword classification** — Map question keywords to intents:

| Keywords | Intent |
|----------|--------|
| order ID + "where", "status", "track" | `order_lookup` |
| "cheaper", "alternative", "similar" + order ID | `cheaper_alternative_from_order` |
| "cheaper", "alternative" + product ID (no order) | `cheaper_alternative_from_product` |
| "cheaper", "alternative" (no IDs at all) | `missing_order_id` — ask for clarification |
| product ID, "tell me about", "details" | `product_lookup` |
| everything else | `product_search` |

3. **Price filter extraction** — Regex extracts numeric thresholds from phrases like "under $80", "below 100", "less than $75".

In live LLM mode, the LLM itself performs intent recognition as part of its `Thought` generation, which is more flexible but less predictable.

---

## 4. Multi-Tool Chaining

The "cheaper alternative" workflow is the most complex tool chain. The agent must:

1. `get_order(order_id)` → find what the customer bought.
2. `get_product(product_id)` → get the price of what they bought.
3. `search_products(product_name)` → find similar items.
4. Filter results to only those priced below the original.
5. Sort by price ascending (best deals first).
6. Return a formatted comparison.

This chain is driven entirely by the ReAct loop — the agent does not have a hardcoded pipeline. Each step's `Observation` feeds into the next `Thought`, making the system genuinely adaptive.

---

## 5. Error Handling & Anti-Hallucination Guardrails

| Failure Mode | Handling |
|--------------|----------|
| Invalid order ID | `get_order` returns `{"error": "..."}`. Agent detects error key and tells customer the order was not found. |
| Invalid product ID | Same pattern as above. |
| Empty search results | Agent explicitly informs the customer no products matched. |
| No cheaper alternatives | Agent clearly states the customer's purchase is already the best value. |
| Missing order ID for "cheaper alternative" | Agent asks the customer to provide their order ID. |
| LLM timeout / API error | Exception caught; graceful fallback message returned. |
| Max iterations exceeded | Guard rail kicks in after `MAX_ITERATIONS` steps; returns a polite "unable to process" message. |

**Core principle:** The agent only speaks about data it has explicitly received from a tool. The system prompt contains hard rules:
> *"Never fabricate, guess, or hallucinate product names, order IDs, prices, or any data."*

---

## 6. Extensibility

Adding a new tool requires exactly **one change**: adding an entry to the `TOOL_REGISTRY` dict in `agent.py`:

```python
TOOL_REGISTRY["cancel_order"] = {
    "fn": cancel_order,          # import from tools.py
    "description": "Cancel an order by order ID. Input: order ID string.",
    "input_example": "ORD-1002",
}
```

The tool name is automatically included in the system prompt's tool list, and the dispatcher will route to it without any other changes. The simulated engine would need a corresponding intent handler added, but the live LLM mode gains the tool immediately.

---

## 7. Technology Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Language | Python 3.10+ | Industry standard for AI/ML; type hints; clean syntax |
| LLM (live mode) | Gemini 1.5 Flash / GPT-4o-mini | Fast, cost-effective; good instruction following |
| Web UI | Streamlit | Fastest path from agent to demo UI; ideal for ML projects |
| Logging | Python `logging` + `CapturingHandler` | Structured logs surfaced in UI without coupling to Streamlit |
| Testing | pytest | Industry standard; excellent assertion messages |
| Config | python-dotenv | Zero-dependency .env loading |

---

## 8. Conclusion

ShopBot AI demonstrates the core skills of a modern AI Engineer:

- **Agentic reasoning** via ReAct.
- **Prompt engineering** with structured output constraints.
- **Tool calling and chaining** with a clean, extensible registry.
- **Robust error handling** without hallucination.
- **Clean, modular Python** following PEP 8, with type hints and docstrings throughout.
- **Production-readiness** via dual operating modes, structured logging, and a comprehensive test suite.
