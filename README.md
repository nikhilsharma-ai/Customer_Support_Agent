# 🛍️ ShopBot AI — Customer Support AI Agent

> **An interview-quality AI agent that autonomously reasons, selects tools, chains multi-step tool calls, and returns customer-friendly responses — without ever fabricating data.**

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Architecture](#-architecture)
3. [Project Structure](#-project-structure)
4. [Installation](#-installation)
5. [Running the Project](#-running-the-project)
6. [Available Tools](#-available-tools)
7. [Sample Questions & Outputs](#-sample-questions--outputs)
8. [Running Tests](#-running-tests)
9. [Assumptions](#-assumptions)
10. [Future Improvements](#-future-improvements)

---

## 🎯 Project Overview

ShopBot AI is a **ReAct-based (Reasoning + Acting) AI customer support agent** for an online store. The agent:

- **Understands** customer intent from natural language questions.
- **Decides autonomously** which backend tools to call and in what order.
- **Chains multiple tool calls** when a single question requires several data sources.
- **Never fabricates** orders, products, tracking numbers, or prices.
- **Handles errors gracefully** — invalid orders, missing products, empty searches.
- **Returns** customer-friendly, readable responses (not raw JSON).

### Two Modes, Zero Compromise

| Mode | Description |
|------|-------------|
| **Live LLM** | Uses a real Gemini or OpenAI model for reasoning. Requires an API key in `.env`. |
| **Simulated ReAct** | Built-in deterministic rule-based reasoning engine. No API key needed. Showcases the full ReAct loop. |

---

## 🏗️ Architecture

The agent implements the **ReAct (Reasoning + Acting)** paradigm:


                    Customer Question
                           │
                           ▼
        ┌──────────────────────────────────────────────┐
        │                 Agent Loop                   │
        │                                              │
        │  ┌──────────────┐                            │
        │  │ Prompt       │                            │
        │  │ Builder      │                            │
        │  └──────┬───────┘                            │
        │         ▼                                    │
        │  ┌──────────────┐                            │
        │  │ LLM          │                            │
        │  │ (Reasoning)  │                            │
        │  └──────┬───────┘                            │
        │         ▼                                    │
        │  ┌──────────────┐                            │
        │  │ Response     │                            │
        │  │ Parser       │                            │
        │  └──────┬───────┘                            │
        │         ▼                                    │
        │  ┌────────────────────────────┐              │
        │  │ Is a Tool Action Required? │              │
        │  └──────┬──────────────┬──────┘              │
        │         │ Yes          │ No                  │
        │         ▼              ▼                     │
        │  ┌──────────────┐   Final Answer             │
        │  │ Tool         │                            │
        │  │ Dispatcher   │                            │
        │  └──────┬───────┘                            │
        │         ▼                                    │
        │  ┌────────────────────────────┐              │
        │  │ Available Tools            │              │
        │  │ • get_order()              │              │
        │  │ • search_products()        │              │
        │  │ • get_product_details()    │              │
        │  └──────┬─────────────────────┘              │
        │         ▼                                    │
        │   Tool Observation / Result                  │
        │         │                                    │
        │         └──────────► Back to LLM             │
        └──────────────────────────────────────────────┘
                           │
                           ▼
              Customer-Friendly Response


### Key Design Decisions

1. **ReAct loop** — The agent alternates between `Thought → Action → Observation` until it produces a `Final Answer`. This is transparent, debuggable, and extensible.
2. **Tool Registry** — Tools are registered in a central dictionary. Adding a new tool is one dict entry.
3. **Dual mode** — Live LLM for production; Simulated engine for demos, CI, and offline use.
4. **No hallucination guardrails** — The agent prompt explicitly prohibits inventing data. The simulated engine only returns data from actual tool outputs.

---

## 📁 Project Structure

```
customer_support_agent/
├── .env_example        ← Copy to .env and add API keys
├── requirements.txt    ← Python dependencies
├── tools.py            ← Tool implementations (get_order, search_products, get_product)
├── utils.py            ← Config, logging, formatting utilities
├── agent.py            ← Core ReAct agent loop + simulated LLM + run_agent()
├── app.py              ← Streamlit web UI
├── README.md           ← This file
├── design_document.md  ← 2-page design document
└── tests/
    ├── __init__.py
    └── test_agent.py   ← Pytest test suite (40+ tests)
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Navigate to the project directory
cd customer_support_agent

# 2. (Recommended) Create a virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment (optional — only needed for Live LLM mode)
copy .env_example .env   # Windows
# cp .env_example .env   # macOS/Linux

# Edit .env and add your API key:
# GEMINI_API_KEY=your_key_here
```

> **No API key?** The project works out-of-the-box in **Simulated Mode**. Just skip step 4.

---

## 🚀 Running the Project

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**. Features a chat interface with an expandable "Agent Thought Process" panel.

### Option 2: Python Script / REPL

```python
from agent import run_agent

# Simple order lookup
print(run_agent("Where is order ORD-1002?"))

# Multi-step: cheaper alternative
print(run_agent("Is there a cheaper alternative to the shoes in order ORD-1002?"))

# Product search with price filter
print(run_agent("Show me running shoes under $80."))
```

### Option 3: With Trace (for debugging)

```python
from agent import run_agent_with_trace

answer, trace = run_agent_with_trace("Where is order ORD-1002?")
print("Answer:", answer)
for step in trace:
    print(f"Step {step['step']} [{step['type']}]: {step.get('tool', '')}")
```

---

## 🔧 Available Tools

| Tool | Input | Returns |
|------|-------|---------|
| `get_order(order_id)` | Order ID string, e.g. `"ORD-1002"` | Order details: status, tracking, products |
| `search_products(query)` | Free-text search, e.g. `"running shoes"` | List of matching products |
| `get_product(product_id)` | Product ID string, e.g. `"P-101"` | Full product details: price, stock, description |

### Mock Data

The mock database includes:

**Orders:** ORD-1001 (Delivered) · ORD-1002 (Shipped) · ORD-1003 (Processing) · ORD-1004 (Cancelled) · ORD-1005 (Out for Delivery)

**Products:** Running shoes (P-101 to P-105) · Headphones/Earbuds (P-201 to P-203) · Fitness gear (P-301, P-302)

---

## 💬 Sample Questions & Outputs

### 1. Order Status Lookup

```
Question: Where is order ORD-1002?

Agent Thought: The customer wants order status. I'll call get_order.
Action: get_order | Input: ORD-1002

Answer: Your order ORD-1002 (Nike Air Zoom Running Shoes) is currently Shipped.
        Your tracking number is TRK-BB12345. Estimated delivery: 2026-06-30.
```

### 2. Invalid Order (Graceful Handling)

```
Question: Where is order ORD-9999?

Answer: I'm sorry, I couldn't find any order with the ID ORD-9999.
        Please double-check the order ID and try again, or contact our
        support team for further help.
```

### 3. Product Information

```
Question: Tell me about product P-101.

Answer: Here are the details for Nike Air Zoom Running Shoes (ID: P-101):
        - Price: $119.99
        - Category: Footwear
        - In Stock: 18 units
        - Description: Lightweight, responsive running shoes...
```

### 4. Product Search with Price Filter

```
Question: Show me running shoes under $80.

Answer: Here are the products I found under $80:
        - Adidas Ultraboost 22 Running Shoes (ID: P-102) — $89.99 | Stock: 34 units
        - Puma Velocity Nitro 2 Running Shoes (ID: P-103) — $74.99 | Stock: 22 units
        - Saucony Kinvara 14 Running Shoes (ID: P-105) — $64.99 | Stock: 40 units
```

### 5. Cheaper Alternative (Multi-Step Tool Chain)

```
Question: Is there a cheaper alternative to the shoes in order ORD-1002?

Step 1 → get_order("ORD-1002")        [finds Nike at $119.99]
Step 2 → get_product("P-101")         [confirms price: $119.99]
Step 3 → search_products("Nike Air Zoom Running Shoes")  [finds alternatives]
Step 4 → compare prices

Answer: Your order includes Nike Air Zoom Running Shoes at $119.99.
        Here are cheaper alternatives:
        - Saucony Kinvara 14 (ID: P-105) — $64.99 (save $55.00)
        - Puma Velocity Nitro 2 (ID: P-103) — $74.99 (save $45.00)
        - Adidas Ultraboost 22 (ID: P-102) — $89.99 (save $30.00)
        - New Balance Fresh Foam 1080 (ID: P-104) — $109.99 (save $10.00)
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run a specific test class
pytest tests/test_agent.py::TestRunAgent -v

# Run with coverage report
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term-missing
```

Expected: **40+ tests, all passing.**

---

## 📌 Assumptions

1. **Mock data is static** — In production, tools would call real APIs/databases.
2. **Single product per "cheaper alternative" query** — We compare against the first product in the order. Multi-product orders would require clarification.
3. **Keyword matching for search** — The mock search uses simple keyword matching. A real system would use vector search or a search engine.
4. **Order IDs follow the pattern `ORD-XXXX`** and product IDs follow `P-XXX`.
5. **Simulated mode is deterministic** — Same question always produces the same answer, which is ideal for testing.

---

## 🚀 Future Improvements

| Area | Improvement |
|------|-------------|
| **LLM** | Stream tokens live in the UI for real-time feedback |
| **Memory** | Add conversation memory for multi-turn conversations |
| **Search** | Replace keyword search with semantic vector search (e.g. FAISS, Pinecone) |
| **Auth** | Add customer authentication so agents can say "your order" without asking for an ID |
| **Tools** | Add `create_return_request()`, `apply_coupon()`, `check_stock_alert()` |
| **Testing** | Add integration tests against a live LLM with mocked HTTP calls |
| **Deployment** | Dockerize + deploy to Cloud Run / Heroku |
| **Monitoring** | Add LangSmith / Langfuse tracing for production observability |
