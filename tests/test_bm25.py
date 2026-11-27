from unittest.mock import patch, MagicMock
from retrieval.bm25 import bm25_scores, reciprocal_rank_fusion
from retrieval.vector_store import _collection_name, query_filing


def test_bm25_prefers_exact_keyword_match():
    scores = bm25_scores("supply chain concentration", [
        "Revenue grew year over year.",
        "Supply chain concentration creates a risk.",
    ])
    assert scores[1] > scores[0]


def test_rrf_promotes_result_present_in_both_rankings():
    dense = [{"id": "a", "text": "semantic"}, {"id": "b", "text": "shared"}]
    lexical = [{"id": "b", "text": "shared"}, {"id": "c", "text": "keyword"}]
    fused = reciprocal_rank_fusion(dense, lexical, limit=3)
    assert fused[0]["id"] == "b"


def test_rrf_is_stable_for_single_ranked_list():
    results = reciprocal_rank_fusion([{"id": "x", "text": "x"}], limit=1)
    assert results[0]["id"] == "x"


def test_query_filing_avoids_unused_retrieval_algorithms():
    mock_col = MagicMock()
    mock_col.count.return_value = 3
    with patch("retrieval.vector_store._client") as mock_client, \
         patch("retrieval.vector_store._fetch_dense", return_value=[{"id": "d1", "text": "dense", "section": "Item 1."}]) as m_dense, \
         patch("retrieval.vector_store._fetch_bm25", return_value=[{"id": "b1", "text": "bm25", "section": "Item 1."}]) as m_bm25:
        mock_client.get_or_create_collection.return_value = mock_col

        dense_res = query_filing("AAPL", "q", search_mode="dense")
        assert len(dense_res) == 1
        m_dense.assert_called_once()
        m_bm25.assert_not_called()

        m_dense.reset_mock()
        bm25_res = query_filing("AAPL", "q", search_mode="bm25")
        assert len(bm25_res) == 1
        m_bm25.assert_called_once()
        m_dense.assert_not_called()

        m_bm25.reset_mock()
        hybrid_res = query_filing("AAPL", "q", search_mode="hybrid")
        assert len(hybrid_res) == 2
        m_dense.assert_called_once()
        m_bm25.assert_called_once()


def test_vector_store_versioned_collection_names():
    assert _collection_name("AAPL") == "ticker_aapl"
    v1 = _collection_name("AAPL", "acc-1", embedding_model="all-MiniLM-L6-v2", chunk_config="tok220_ov32_v2")
    v2 = _collection_name("AAPL", "acc-2", embedding_model="all-MiniLM-L6-v2", chunk_config="tok220_ov32_v2")
    v3 = _collection_name("AAPL", "acc-1", embedding_model="bge-small", chunk_config="tok220_ov32_v2")
    v4 = _collection_name("AAPL", "acc-1", embedding_model="all-MiniLM-L6-v2", chunk_config="tok180_ov20_v2")
    assert len({v1, v2, v3, v4}) == 4
