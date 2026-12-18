import ddgs

from tools.web_search import is_news_query, news_topic, web_search


class FakeDDGS:
    calls: list = []

    def __init__(self, timeout=10):
        pass

    def news(self, query, **kwargs):
        FakeDDGS.calls.append(("news", query, kwargs.get("timelimit")))
        return [{"title": f"Headline {i}", "url": f"https://n/{i}", "body": "summary",
                 "source": "AgWire", "date": "2026-12-17T10:00:00+00:00"} for i in range(10)]

    def text(self, query, **kwargs):
        FakeDDGS.calls.append(("text", query, None))
        return [{"title": "Page", "href": "https://p", "body": "text"}]


def test_news_intent_and_topic():
    assert is_news_query("what are the top 10 news of today in agriculture")
    assert not is_news_query("how does drip irrigation work")
    assert news_topic("what are the top 10 news of today in agriculture?") == "agriculture"
    assert news_topic("latest news") == "latest news"  # nothing left -> keep original


def test_news_query_uses_news_endpoint(monkeypatch):
    FakeDDGS.calls = []
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    result = web_search("top 10 agriculture news today")
    assert FakeDDGS.calls[0] == ("news", "agriculture", "d")
    assert result["ok"] and len(result["sources"]) == 10
    assert "(AgWire, 2026-12-17)" in result["content"]


def test_general_query_uses_text_endpoint(monkeypatch):
    FakeDDGS.calls = []
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    result = web_search("drip irrigation kit reviews")
    assert [c[0] for c in FakeDDGS.calls] == ["text"]
    assert result["sources"][0]["url"] == "https://p"


def test_empty_news_falls_back_to_text(monkeypatch):
    class NoNews(FakeDDGS):
        def news(self, query, **kwargs):
            raise RuntimeError("No results found.")

    FakeDDGS.calls = []
    monkeypatch.setattr(ddgs, "DDGS", NoNews)
    result = web_search("latest tomato blight news")
    assert result["ok"] and result["sources"][0]["id"] == "W1"
