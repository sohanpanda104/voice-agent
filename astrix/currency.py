"""Live currency conversion (frankfurter.app, then open.er-api.com; free, no key)."""

from __future__ import annotations

import re
import time

import httpx
from loguru import logger

from astrix.web_search import user_agent

_NAMES = {
    "usd": "USD", "dollar": "USD", "dollars": "USD", "us dollar": "USD", "us dollars": "USD", "$": "USD", "bucks": "USD",
    "inr": "INR", "rupee": "INR", "rupees": "INR", "rs": "INR", "₹": "INR", "indian rupee": "INR", "indian rupees": "INR",
    "eur": "EUR", "euro": "EUR", "euros": "EUR", "€": "EUR",
    "gbp": "GBP", "pound sterling": "GBP", "pounds sterling": "GBP", "british pound": "GBP", "british pounds": "GBP",
    "pound": "GBP", "pounds": "GBP", "£": "GBP",
    "jpy": "JPY", "yen": "JPY", "aed": "AED", "dirham": "AED", "dirhams": "AED", "sgd": "SGD",
    "singapore dollar": "SGD", "singapore dollars": "SGD", "aud": "AUD", "australian dollar": "AUD",
    "australian dollars": "AUD", "cad": "CAD", "canadian dollar": "CAD", "canadian dollars": "CAD",
    "chf": "CHF", "swiss franc": "CHF", "swiss francs": "CHF", "cny": "CNY", "yuan": "CNY", "renminbi": "CNY",
    "thb": "THB", "baht": "THB", "npr": "NPR", "nepali rupee": "NPR", "nepali rupees": "NPR",
    "sar": "SAR", "riyal": "SAR", "riyals": "SAR",
}
_SPOKEN = {"USD": "US dollars", "INR": "rupees", "EUR": "euros", "GBP": "pounds", "JPY": "yen", "AED": "dirhams",
           "SGD": "Singapore dollars", "AUD": "Australian dollars", "CAD": "Canadian dollars", "CHF": "Swiss francs",
           "CNY": "yuan", "THB": "baht", "NPR": "Nepali rupees", "SAR": "riyals"}
_NAME_RE = "|".join(sorted((re.escape(n) for n in _NAMES), key=len, reverse=True))
_CONVERT = re.compile(
    rf"(\d[\d,]*(?:\.\d+)?)\s*(lakh|crore|k|thousand|million)?\s*({_NAME_RE})(?![a-z])\s+(?:to|in|into|as|=)\s+({_NAME_RE})(?![a-z])",
    re.I,
)
_RATE = re.compile(
    rf"\b(?:what(?:'s| is)? the\s+)?({_NAME_RE})\s+(?:to\s+({_NAME_RE})\s+)?(?:rate|exchange rate|price)\b"
    rf"|\bhow much is (?:a |one |1 )?({_NAME_RE})\s+in\s+({_NAME_RE})(?![a-z])",
    re.I,
)
_MULTIPLIERS = {"lakh": 100_000, "crore": 10_000_000, "k": 1_000, "thousand": 1_000, "million": 1_000_000}
_cache: dict[str, tuple[float, float]] = {}
_CACHE_SECONDS = 3600


def parse(text: str) -> tuple[float, str, str] | None:
    """(amount, from, to) for 'convert 100 dollars to rupees' or 'dollar rate today'."""
    t = text.replace("Rs.", "rs ").replace("rs.", "rs ")
    t = re.sub(r"([$₹€£])\s*(\d[\d,]*(?:\.\d+)?)", r"\2 \1", t)  # "$100" -> "100 $"
    t = re.sub(r"\b(rs|inr|usd|eur|gbp|aed|sgd|jpy)\s+(\d[\d,]*(?:\.\d+)?)\b", r"\2 \1", t, flags=re.I)  # "Rs 500" -> "500 rs"
    if match := _CONVERT.search(t):
        amount = float(match.group(1).replace(",", "")) * _MULTIPLIERS.get((match.group(2) or "").lower(), 1)
        src, dst = _NAMES[match.group(3).lower()], _NAMES[match.group(4).lower()]
        return (amount, src, dst) if src != dst else None
    if match := _RATE.search(t):
        names = [g for g in match.groups() if g]
        src = _NAMES[names[0].lower()]
        dst = _NAMES[names[1].lower()] if len(names) > 1 else ("INR" if src != "INR" else "USD")
        return (1.0, src, dst) if src != dst else None
    return None


async def rate(src: str, dst: str) -> float | None:
    key = f"{src}-{dst}"
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < _CACHE_SECONDS:
        return cached[1]
    async with httpx.AsyncClient(timeout=6, headers={"User-Agent": user_agent()}, follow_redirects=True) as client:
        for url, pick in (
            (f"https://api.frankfurter.app/latest?from={src}&to={dst}", lambda d: d["rates"][dst]),
            (f"https://open.er-api.com/v6/latest/{src}", lambda d: d["rates"][dst]),
        ):
            try:
                response = await client.get(url)
                response.raise_for_status()
                value = float(pick(response.json()))
                _cache[key] = (time.monotonic(), value)
                return value
            except Exception as error:
                logger.info(f"Exchange rate source failed ({url.split('/')[2]}): {type(error).__name__}")
    return None


def _money(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".") if value < 1000 else f"{value:,.0f}"


async def answer(text: str) -> str | None:
    """A CURRENCY note for the LLM, or None if this is not a currency question."""
    parsed = parse(text)
    if not parsed:
        return None
    amount, src, dst = parsed
    value = await rate(src, dst)
    if value is None:
        return "CURRENCY: live exchange rates could not be loaded (offline?). Say so briefly."
    return (
        f"CURRENCY: {_money(amount)} {_SPOKEN.get(src, src)} is {_money(amount * value)} "
        f"{_SPOKEN.get(dst, dst)} (1 {src} = {value:.4g} {dst}, live rate). State this naturally."
    )
