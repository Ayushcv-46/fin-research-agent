import sys
from unittest.mock import patch
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.data_agent import data_agent_node


@pytest.mark.live
def test_valid_ticker():
    state = {"ticker": "AAPL"}
    result = data_agent_node(state)
    assert "error" not in result
    assert result["price_data"] is not None
    assert result["filing_text"] is not None


@pytest.mark.live
def test_invalid_ticker():
    state = {"ticker": "ZZZZZNOTREAL"}
    result = data_agent_node(state)
    assert "error" in result


@pytest.mark.live
def test_missing_fundamentals():
    state = {"ticker": "GPRO"}
    result = data_agent_node(state)
    assert "error" not in result


def test_data_agent_valid_ticker_mocked():
    meta = {
        "accession_number": "0000320193-25-000106",
        "filing_date": "2025-11-01",
        "report_date": "2025-09-27",
        "form": "10-K",
        "url": "https://sec.test/aapl.htm",
    }
    with patch("agents.data_agent.get_cached", return_value=None), \
         patch("agents.data_agent.set_cached"), \
         patch("agents.data_agent.get_price_snapshot", return_value={"price": 227.5}), \
         patch("agents.data_agent.get_fundamentals", return_value={"pe_ratio": 30}), \
         patch("agents.data_agent.get_cik", return_value="0000320193"), \
         patch("agents.data_agent.get_latest_10k_metadata", return_value=meta), \
         patch("agents.data_agent.download_filing_html", return_value="<html>raw</html>"), \
         patch("agents.data_agent.vector_store.collection_exists", return_value=False), \
         patch("agents.data_agent.clean_filing_text", return_value="cleaned filing text"):

        state = {"ticker": "AAPL"}
        result = data_agent_node(state)

        assert "error" not in result
        assert result["price_data"] == {"price": 227.5}
        assert result["filing_text"] == "cleaned filing text"
        assert result["filing_id"] == "0000320193-25-000106"


def test_data_agent_reuses_existing_index_without_downloading_html():
    meta = {
        "accession_number": "0000320193-25-000106",
        "filing_date": "2025-11-01",
        "report_date": "2025-09-27",
        "form": "10-K",
        "url": "https://sec.test/aapl.htm",
    }
    with patch("agents.data_agent.get_cached", return_value={"price": {"price": 227.5}, "fundamentals": {}, "as_of": "now"}), \
         patch("agents.data_agent.get_cik", return_value="0000320193"), \
         patch("agents.data_agent.get_latest_10k_metadata", return_value=meta), \
         patch("agents.data_agent.vector_store.collection_exists", return_value=True), \
         patch("agents.data_agent.download_filing_html") as mock_dl:

        result = data_agent_node({"ticker": "AAPL"})

    mock_dl.assert_not_called()
    assert result["filing_text"] is None
    assert result["filing_id"] == "0000320193-25-000106"
    assert result["filing_metadata"]["index_reused"] is True


def test_data_agent_accession_change_downloads_new_filing():
    new_meta = {
        "accession_number": "0000320193-26-000999",
        "filing_date": "2026-11-01",
        "report_date": "2026-09-26",
        "form": "10-K",
        "url": "https://sec.test/aapl2026.htm",
    }
    with patch("agents.data_agent.get_cached", return_value=None), \
         patch("agents.data_agent.set_cached"), \
         patch("agents.data_agent.get_price_snapshot", return_value={"price": 250.0}), \
         patch("agents.data_agent.get_fundamentals", return_value={}), \
         patch("agents.data_agent.get_cik", return_value="0000320193"), \
         patch("agents.data_agent.get_latest_10k_metadata", return_value=new_meta), \
         patch("agents.data_agent.vector_store.collection_exists", return_value=False), \
         patch("agents.data_agent.download_filing_html", return_value="<html>new</html>") as mock_dl, \
         patch("agents.data_agent.clean_filing_text", return_value="new 2026 filing"):

        result = data_agent_node({"ticker": "AAPL"})

    mock_dl.assert_called_once_with("https://sec.test/aapl2026.htm")
    assert result["filing_id"] == "0000320193-26-000999"
    assert result["filing_text"] == "new 2026 filing"
    assert result["filing_metadata"]["index_reused"] is False


def test_data_agent_market_fetch_failure():
    with patch("agents.data_agent.get_cached", return_value=None), \
         patch("agents.data_agent.get_price_snapshot", side_effect=Exception("API down")):

        state = {"ticker": "ZZZZZNOTREAL"}
        result = data_agent_node(state)

        assert "error" in result