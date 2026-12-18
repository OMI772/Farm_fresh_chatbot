from services.title_service import TitleService, clean_title, fallback_title
from tests.fakes import fake_llm


def test_clean_title_strips_quotes_and_prefix():
    assert clean_title('Title: "Tomato Watering Schedule."') == "Tomato Watering Schedule"


def test_clean_title_truncates():
    assert len(clean_title("word " * 40)) <= 48


def test_fallback_title_uses_keywords():
    assert fallback_title("How do I track my order FF1001?") == "Track Order FF1001"


def test_generate_with_llm():
    service = TitleService(lambda: fake_llm("Composting Basics"))
    assert service.generate("how do I compost?", "...") == ("Composting Basics", True)


def test_generate_falls_back_when_llm_fails():
    def broken():
        raise RuntimeError("no key")

    title, generated = TitleService(broken).generate("Why are my tomato leaves yellow?")
    assert generated is False
    assert title == "Tomato Leaves Yellow"
