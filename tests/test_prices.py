"""Price check tests with a fake Google Books response (no key or network needed)."""

import prices

FAKE_RESPONSE = {"items": [
    {"volumeInfo": {"title": "Berserk Deluxe Volume 2", "publisher": "Dark Horse", "language": "en"},
     "saleInfo": {"saleability": "FOR_SALE", "retailPrice": {"amount": 34.99, "currencyCode": "USD"}}},
    {"volumeInfo": {"title": "Berserk Volume 1", "publisher": "Dark Horse", "language": "en"},
     "saleInfo": {"saleability": "FOR_SALE", "retailPrice": {"amount": 13.99, "currencyCode": "USD"}}},
    {"volumeInfo": {"title": "Berserk Volume 3", "language": "en"},     # not for sale: skipped
     "saleInfo": {"saleability": "NOT_FOR_SALE"}},
    {"volumeInfo": {"title": "The Art of War", "language": "en"},       # wrong series: skipped
     "saleInfo": {"saleability": "FOR_SALE", "retailPrice": {"amount": 1.99, "currencyCode": "USD"}}},
    {"volumeInfo": {"title": "Берсерк. Berserk. Книга 1", "language": "ru"},  # other language: skipped
     "saleInfo": {"saleability": "FOR_SALE", "retailPrice": {"amount": 9.99, "currencyCode": "USD"}}},
    {"volumeInfo": {"title": "Berserk, Vol. 1 (light novel)", "language": "en"},  # prose novel: skipped
     "saleInfo": {"saleability": "FOR_SALE", "retailPrice": {"amount": 7.99, "currencyCode": "USD"}}},
]}


def test_prefers_volume_one(monkeypatch):
    monkeypatch.setenv("GOOGLE_BOOKS_API_KEY", "test")
    monkeypatch.setattr(prices, "_get", lambda params: FAKE_RESPONSE)
    result = prices.price_check("Berserk")
    assert result["status"] == "ok" and result["n_offers"] == 2
    assert result["offer"]["volume"] == "Berserk Volume 1" and result["offer"]["price"] == 13.99


def test_no_key_and_not_found(monkeypatch):
    monkeypatch.delenv("GOOGLE_BOOKS_API_KEY", raising=False)
    assert prices.price_check("Berserk")["status"] == "no_key"
    monkeypatch.setenv("GOOGLE_BOOKS_API_KEY", "test")
    monkeypatch.setattr(prices, "_get", lambda params: {"items": []})
    assert prices.price_check("Berserk")["status"] == "not_found"


def test_volume_one_pattern():
    for title in ["Frieren, Vol. 1", "Berserk Volume 01", "Monster 1"]:
        assert prices.VOLUME_ONE.search(title), title
    for title in ["Frieren, Vol. 10", "Berserk Volume 11", "Monster 21"]:
        assert not prices.VOLUME_ONE.search(title), title
