from config.settings import get_settings
from rag.ingestion import load_documents, split_documents
from services.order_service import extract_order_id, get_order_status
from tools.orders import track_order


def test_order_service():
    assert get_order_status("ff-1001")["status"] == "OUT_FOR_DELIVERY"
    assert "error" in get_order_status("FF9999")
    assert extract_order_id("is ff1003 shipped?") == "FF1003"


def test_track_order_tool_local():
    ok = track_order("FF1002")
    assert ok["ok"] and ok["sources"][0]["id"] == "FF1002"
    assert not track_order("FF9999")["ok"]
    assert not track_order(None)["ok"]


def test_ingestion_metadata_and_stable_ids():
    docs = load_documents(get_settings().knowledge_base_dir)
    assert len(docs) == 15
    assert {d.metadata["document_id"] for d in docs} >= {"FF-001", "FF-015"}
    chunks, ids = split_documents(docs)
    assert len(ids) == len(set(ids)) == len(chunks)
    assert split_documents(docs)[1] == ids  # deterministic => idempotent upserts


def test_clean_snippet_drops_headers():
    from tools.base import clean_snippet

    text = "# Watering tomatoes\nDocument ID: FF-004\nTopic: Irrigation\n\nWater deeply."
    assert clean_snippet(text) == "Water deeply."
