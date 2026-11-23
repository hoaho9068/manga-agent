"""
Price check (optional): Volume 1 ebook price from the Google Books API.

Informational only - it is NOT a verified constraint. Google Books' manga
coverage is incomplete, so "no price found" says nothing about whether a
series is for sale; rejecting picks on that basis would be wrong. The price is
shown next to each final pick, with its source.

Needs a free API key (the keyless quota is shared and often exhausted):
  1. https://console.cloud.google.com -> create a project -> enable "Books API"
  2. Credentials -> Create credentials -> API key
  3. $env:GOOGLE_BOOKS_API_KEY = "..."
The key is never written to the cache or logs.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

import titles

API_URL = "https://www.googleapis.com/books/v1/volumes"
CACHE_DIR = Path("cache") / "prices"
SOURCE = "Google Play Books"
LANGUAGE = "en"  # only English editions: the price is for the edition the user would buy
NOVEL = re.compile(r"\b(light\s+)?novel\b", re.IGNORECASE)  # prose editions of the same series
# "Vol. 1", "Volume 01", "Berserk 1", "Frieren, 1"
VOLUME_ONE = re.compile(r"(\bvol(ume)?\.?\s*0*1\b|[,\s]0*1$)", re.IGNORECASE)


class PriceError(Exception):
    pass


def _get(params):
    """Cached GET. `params` must not contain the key; it is added here."""
    key = os.environ.get("GOOGLE_BOOKS_API_KEY")
    cache_file = CACHE_DIR / (hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest() + ".json")
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        response = requests.get(API_URL, params={**params, "key": key}, timeout=15)
    except requests.RequestException:
        # The exception text contains the full URL, which includes the key.
        raise PriceError("could not reach Google Books") from None
    if response.status_code != 200:
        raise PriceError(f"Google Books HTTP {response.status_code}")
    data = response.json()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
    return data


def price_check(series_title, country="US"):
    """Returns {"status": "ok", "offer": {...}, ...} or {"status": <reason>}.
    status is one of: ok, no_key, not_found, error."""
    if not os.environ.get("GOOGLE_BOOKS_API_KEY"):
        return {"status": "no_key"}
    try:
        # langRestrict + the language check below: without them, "Solo Leveling"
        # matched the Russian edition (its title contains the English name too).
        data = _get({"q": f'intitle:"{series_title}"', "printType": "books",
                     "maxResults": 20, "country": country, "langRestrict": LANGUAGE})
    except PriceError as error:
        return {"status": "error", "message": str(error)}

    offers = []
    for item in data.get("items", []):
        info, sale = item.get("volumeInfo", {}), item.get("saleInfo", {})
        price = sale.get("retailPrice") or sale.get("listPrice")
        name = info.get("title", "") + (f": {info['subtitle']}" if info.get("subtitle") else "")
        # Keep only offers for sale whose title contains the series title.
        if sale.get("saleability") != "FOR_SALE" or not price:
            continue
        if info.get("language") != LANGUAGE:
            continue
        if NOVEL.search(name):  # "Solo Leveling, Vol. 7 (novel)" is the prose novel, not the comic
            continue
        if titles.normalize(series_title) not in titles.normalize(name):
            continue
        offers.append({"volume": name, "price": price["amount"], "currency": price["currencyCode"],
                       "publisher": info.get("publisher"), "buy_link": sale.get("buyLink"),
                       "is_volume_1": bool(VOLUME_ONE.search(info.get("title", "")))})
    if not offers:
        return {"status": "not_found"}
    # Prefer an actual Volume 1; otherwise the cheapest matching volume.
    offers.sort(key=lambda o: (not o["is_volume_1"], o["price"]))
    return {"status": "ok", "offer": offers[0], "n_offers": len(offers), "source": f"{SOURCE} ({country})"}


def describe(result):
    """One line for the console."""
    if result["status"] == "ok":
        o = result["offer"]
        label = "Vol. 1" if o["is_volume_1"] else "cheapest volume"
        return f"{label} ebook {o['price']:.2f} {o['currency']} ({o['volume']}, {result['source']})"
    return {"no_key": "price: set GOOGLE_BOOKS_API_KEY to enable",
            "not_found": f"price: not found on {SOURCE}",
            "error": f"price: {result.get('message', 'lookup failed')}"}[result["status"]]
