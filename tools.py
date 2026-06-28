"""
tools.py
========
Mock implementations of the three core backend tools available to the AI agent.

In a real production system these functions would call real APIs, databases, or
microservices.  For this demo they use an in-memory store that is rich enough to
exercise every agent capability (order lookup, product detail, product search).

Tool surface
------------
- get_order(order_id)        → dict | error dict
- search_products(query)     → list[dict]
- get_product(product_id)    → dict | error dict
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mock database
# ---------------------------------------------------------------------------

# ---- Products ---------------------------------------------------------------
_PRODUCTS: dict[str, dict[str, Any]] = {
    "P-101": {
        "product_id": "P-101",
        "name": "Nike Air Zoom Running Shoes",
        "category": "Footwear",
        "price": 9999.00,
        "stock": 18,
        "description": (
            "Lightweight, responsive running shoes featuring Nike's Air Zoom "
            "technology for superior cushioning and energy return. Ideal for "
            "daily training runs and race day."
        ),
        "tags": ["running", "shoes", "nike", "sport", "footwear"],
    },
    "P-102": {
        "product_id": "P-102",
        "name": "Adidas Ultraboost 22 Running Shoes",
        "category": "Footwear",
        "price": 7499.00,
        "stock": 34,
        "description": (
            "Experience incredible energy return with Adidas Boost midsole "
            "technology. The Primeknit upper wraps your foot for a snug, "
            "adaptive fit."
        ),
        "tags": ["running", "shoes", "adidas", "sport", "footwear"],
    },
    "P-103": {
        "product_id": "P-103",
        "name": "Puma Velocity Nitro 2 Running Shoes",
        "category": "Footwear",
        "price": 5999.00,
        "stock": 22,
        "description": (
            "Engineered for speed, the Velocity Nitro 2 features NITRO foam "
            "technology for a lightweight and springy ride."
        ),
        "tags": ["running", "shoes", "puma", "sport", "footwear"],
    },
    "P-104": {
        "product_id": "P-104",
        "name": "New Balance Fresh Foam 1080 v13",
        "category": "Footwear",
        "price": 11999.00,
        "stock": 15,
        "description": (
            "Maximum cushioning for long-distance running. Fresh Foam X 1080 "
            "delivers an ultra-cushioned and smooth ride for high-mileage "
            "training."
        ),
        "tags": ["running", "shoes", "new balance", "cushion", "footwear"],
    },
    "P-105": {
        "product_id": "P-105",
        "name": "Saucony Kinvara 14 Running Shoes",
        "category": "Footwear",
        "price": 4999.00,
        "stock": 40,
        "description": (
            "A fast and light trainer perfect for tempo runs and race day. "
            "PWRRUN cushioning gives a springy and smooth ride."
        ),
        "tags": ["running", "shoes", "saucony", "lightweight", "footwear"],
    },
    "P-201": {
        "product_id": "P-201",
        "name": "Sony WH-1000XM5 Wireless Headphones",
        "category": "Electronics",
        "price": 27990.00,
        "stock": 10,
        "description": (
            "Industry-leading noise cancellation with up to 30 hours of "
            "battery life and premium sound quality. "
            "Foldable design for easy portability."
        ),
        "tags": ["headphones", "wireless", "sony", "noise cancelling", "electronics"],
    },
    "P-202": {
        "product_id": "P-202",
        "name": "Anker Soundcore Life Q30 Headphones",
        "category": "Electronics",
        "price": 4499.00,
        "stock": 55,
        "description": (
            "Multi-mode hybrid active noise cancellation in transport, indoor, "
            "and outdoor modes. 40 hours of playtime on a single charge."
        ),
        "tags": ["headphones", "wireless", "anker", "noise cancelling", "electronics"],
    },
    "P-203": {
        "product_id": "P-203",
        "name": "Apple AirPods Pro (2nd Gen)",
        "category": "Electronics",
        "price": 24900.00,
        "stock": 8,
        "description": (
            "Active Noise Cancellation, Transparency mode, Personalized Spatial "
            "Audio, and up to 6 hours of listening time."
        ),
        "tags": ["earbuds", "wireless", "apple", "noise cancelling", "electronics"],
    },
    "P-301": {
        "product_id": "P-301",
        "name": "Yoga Block Set (2-Pack)",
        "category": "Fitness",
        "price": 1199.00,
        "stock": 100,
        "description": (
            "High-density foam yoga blocks designed to improve flexibility "
            "and balance. Suitable for all skill levels."
        ),
        "tags": ["yoga", "fitness", "blocks", "exercise", "sport"],
    },
    "P-302": {
        "product_id": "P-302",
        "name": "Resistance Band Set (5-Pack)",
        "category": "Fitness",
        "price": 1799.00,
        "stock": 80,
        "description": (
            "Set of five resistance bands with varying tension levels for "
            "strength training, rehabilitation, and flexibility exercises."
        ),
        "tags": ["resistance bands", "fitness", "exercise", "training", "sport"],
    },
}



# ---- Orders -----------------------------------------------------------------
_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_name": "Alice Johnson",
        "status": "Delivered",
        "tracking_number": "TRK-AA99001",
        "estimated_delivery": "2026-06-20",
        "products": [
            {"product_id": "P-201", "name": "Sony WH-1000XM5 Wireless Headphones", "qty": 1},
        ],
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_name": "Bob Smith",
        "status": "Shipped",
        "tracking_number": "TRK-BB12345",
        "estimated_delivery": "2026-06-30",
        "products": [
            {"product_id": "P-101", "name": "Nike Air Zoom Running Shoes", "qty": 1},
        ],
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_name": "Carol White",
        "status": "Processing",
        "tracking_number": None,
        "estimated_delivery": "2026-07-05",
        "products": [
            {"product_id": "P-301", "name": "Yoga Block Set (2-Pack)", "qty": 2},
            {"product_id": "P-302", "name": "Resistance Band Set (5-Pack)", "qty": 1},
        ],
    },
    "ORD-1004": {
        "order_id": "ORD-1004",
        "customer_name": "David Lee",
        "status": "Cancelled",
        "tracking_number": None,
        "estimated_delivery": None,
        "products": [
            {"product_id": "P-203", "name": "Apple AirPods Pro (2nd Gen)", "qty": 1},
        ],
    },
    "ORD-1005": {
        "order_id": "ORD-1005",
        "customer_name": "Eva Martinez",
        "status": "Out for Delivery",
        "tracking_number": "TRK-EM55678",
        "estimated_delivery": "2026-06-28",
        "products": [
            {"product_id": "P-103", "name": "Puma Velocity Nitro 2 Running Shoes", "qty": 1},
            {"product_id": "P-302", "name": "Resistance Band Set (5-Pack)", "qty": 1},
        ],
    },
}


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------


def get_order(order_id: str) -> dict[str, Any]:
    """Fetch order details by order ID.

    Parameters
    ----------
    order_id:
        The order identifier, e.g. ``"ORD-1002"``.

    Returns
    -------
    dict
        Order data on success, or an ``{"error": ...}`` dict if the order
        is not found.

    Examples
    --------
    >>> get_order("ORD-1002")
    {"order_id": "ORD-1002", "status": "Shipped", ...}

    >>> get_order("ORD-9999")
    {"error": "Order ORD-9999 not found."}
    """
    logger.info("[Tool] get_order called with order_id=%s", order_id)

    # Normalise casing / spacing
    normalised = order_id.strip().upper()
    order = _ORDERS.get(normalised)

    if order is None:
        logger.warning("[Tool] get_order: order '%s' not found", normalised)
        return {"error": f"Order {normalised} not found."}

    logger.debug("[Tool] get_order result: %s", order)
    return dict(order)  # return a copy so callers cannot mutate internal state


def search_products(query: str) -> list[dict[str, Any]]:
    """Search for products using keyword matching.

    The search is case-insensitive and matches against the product name,
    category, description, and tags.

    Parameters
    ----------
    query:
        Free-text search string, e.g. ``"running shoes"``.

    Returns
    -------
    list[dict]
        A list of matching products (may be empty).

    Examples
    --------
    >>> search_products("running shoes")
    [{"product_id": "P-101", ...}, ...]

    >>> search_products("zxqw")
    []
    """
    logger.info("[Tool] search_products called with query='%s'", query)

    if not query or not query.strip():
        logger.warning("[Tool] search_products: empty query provided")
        return []

    keywords = query.lower().split()
    results: list[dict[str, Any]] = []

    import re

    # First pass: try strict match (all keywords present as whole words or substrings)
    # To keep strict match broad but safe, we check if the keywords are substrings.
    # To prevent 'sell' matching 'Velocity', we check using word boundary for short queries,
    # or just run a clean regex boundary match for each keyword.
    for product in _PRODUCTS.values():
        searchable = " ".join([
            product.get("name", ""),
            product.get("category", ""),
            product.get("description", ""),
            " ".join(product.get("tags", [])),
        ]).lower()

        # Match as whole words
        if all(re.search(rf"\b{re.escape(kw)}\b", searchable) for kw in keywords):
            results.append({
                "product_id": product["product_id"],
                "name": product["name"],
                "category": product["category"],
                "price": product["price"],
                "stock": product["stock"],
            })

    # Second pass fallback: if strict returned nothing, try matching ANY keyword (as whole words)
    if not results:
        # Ignore very short keywords in relaxed match to avoid false positives
        valid_keywords = [kw for kw in keywords if len(kw) >= 3]
        if valid_keywords:
            logger.info("[Tool] search_products strict search returned 0 results. Trying relaxed match with keywords: %s", valid_keywords)
            for product in _PRODUCTS.values():
                searchable = " ".join([
                    product.get("name", ""),
                    product.get("category", ""),
                    product.get("description", ""),
                    " ".join(product.get("tags", [])),
                ]).lower()

                if any(re.search(rf"\b{re.escape(kw)}\b", searchable) for kw in valid_keywords):
                    results.append({
                        "product_id": product["product_id"],
                        "name": product["name"],
                        "category": product["category"],
                        "price": product["price"],
                        "stock": product["stock"],
                    })

    logger.info("[Tool] search_products found %d result(s) for query='%s'", len(results), query)
    return results


def get_product(product_id: str) -> dict[str, Any]:
    """Fetch full product details by product ID.

    Parameters
    ----------
    product_id:
        The product identifier, e.g. ``"P-101"``.

    Returns
    -------
    dict
        Full product data on success, or an ``{"error": ...}`` dict if the
        product is not found.

    Examples
    --------
    >>> get_product("P-101")
    {"product_id": "P-101", "name": "Nike Air Zoom Running Shoes", ...}

    >>> get_product("P-999")
    {"error": "Product P-999 not found."}
    """
    logger.info("[Tool] get_product called with product_id=%s", product_id)

    normalised = product_id.strip().upper()
    product = _PRODUCTS.get(normalised)

    if product is None:
        logger.warning("[Tool] get_product: product '%s' not found", normalised)
        return {"error": f"Product {normalised} not found."}

    logger.debug("[Tool] get_product result: %s", product)
    return dict(product)
