from langchain_core.messages import AIMessage, HumanMessage

from graph.router import RouteDecision, decide_routes, heuristic_decision, normalize


def routes_for(text: str) -> list[str]:
    return heuristic_decision([HumanMessage(content=text)]).routes


def test_heuristic_order():
    assert routes_for("Track order FF1001") == ["order_tracking"]
    assert routes_for("When will my order FF1002 be delivered?") == ["order_tracking"]


def test_heuristic_knowledge_base():
    assert routes_for("How often should I water tomato plants?") == ["knowledge_base"]


def test_heuristic_multi_intent():
    routes = routes_for("Track FF1001 and tell me about your returns policy")
    assert set(routes) == {"order_tracking", "knowledge_base"}


def test_heuristic_web_and_small_talk():
    assert "web_search" in routes_for("latest news on organic farming")
    assert routes_for("hello") == ["general"]


def test_normalize_general_alone_and_web_flag():
    d = RouteDecision(routes=["general", "web_search"], standalone_query="x")
    assert normalize(d, web_enabled=False).routes == ["general"]
    d = RouteDecision(routes=["general", "knowledge_base"], standalone_query="x")
    assert normalize(d, web_enabled=True).routes == ["knowledge_base"]


def test_normalize_order_id_format():
    d = RouteDecision(routes=["order_tracking"], standalone_query="status of ff-1003")
    assert normalize(d, web_enabled=True).order_id == "FF1003"


def test_llm_failure_falls_back_to_heuristic():
    def broken(_messages):
        raise RuntimeError("provider down")

    decision, source = decide_routes([HumanMessage(content="Track FF1001")], broken,
                                     web_enabled=True)
    assert source == "heuristic"
    assert decision.routes == ["order_tracking"]


def test_llm_decision_used_and_order_id_backfilled():
    def decider(_messages):
        return RouteDecision(routes=["order_tracking"], standalone_query="order status")

    msgs = [AIMessage(content="hi"), HumanMessage(content="where is FF1002?")]
    decision, source = decide_routes(msgs, decider, web_enabled=True)
    assert source == "llm"
    assert decision.order_id == "FF1002"
