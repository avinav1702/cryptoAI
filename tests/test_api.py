"""Basic API tests — run with: pytest tests/ -v

These tests use mock data and do NOT require Ollama to be running.
They test the data tools, schemas, and API structure.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.tools.indicators import compute_indicators
from app.tools.market_data import _mock_market_data
from app.tools.news import _mock_news
from app.tools.onchain_data import _mock_onchain
from app.models.schemas import AnalysisRequest


client = TestClient(app)


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────

def test_health():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "orchestrator_model" in data


# ─────────────────────────────────────────────────────────────────────────────
# Mock data tools
# ─────────────────────────────────────────────────────────────────────────────

def test_mock_market_data_btc():
    data = _mock_market_data("BTC")
    assert data.symbol == "BTC"
    assert data.price_usd > 0
    assert len(data.price_history) == 30


def test_mock_market_data_unknown():
    data = _mock_market_data("FAKECOIN")
    assert data.symbol == "FAKECOIN"
    assert data.price_usd > 0


def test_mock_news():
    data = _mock_news("ETH")
    assert data.symbol == "ETH"
    assert len(data.headlines) > 0
    assert -1.0 <= data.sentiment_raw <= 1.0


def test_mock_onchain():
    data = _mock_onchain("BTC")
    assert data.symbol == "BTC"
    assert data.active_addresses_24h > 0
    assert data.network_hash_rate is not None   # BTC should have hash rate


def test_mock_onchain_eth():
    data = _mock_onchain("ETH")
    assert data.network_hash_rate is None   # ETH PoS — no hash rate


# ─────────────────────────────────────────────────────────────────────────────
# Technical indicators
# ─────────────────────────────────────────────────────────────────────────────

def test_indicators_basic():
    prices = [100.0 * (1 + 0.01 * i) for i in range(30)]
    result = compute_indicators.invoke({"price_history": prices})
    assert "rsi" in result
    assert "macd" in result
    assert "trend" in result
    assert result["trend"] in ("UPTREND", "DOWNTREND", "SIDEWAYS")
    assert 0.0 <= result["signal_strength"] <= 1.0


def test_indicators_uptrend():
    prices = [100.0 + i * 2 for i in range(50)]   # clear uptrend
    result = compute_indicators.invoke({"price_history": prices})
    assert result["trend"] == "UPTREND"


def test_indicators_downtrend():
    prices = [200.0 - i * 2 for i in range(50)]   # clear downtrend
    result = compute_indicators.invoke({"price_history": prices})
    assert result["trend"] == "DOWNTREND"


def test_indicators_too_short():
    result = compute_indicators.invoke({"price_history": [100.0]})
    assert "error" in result


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schema validation
# ─────────────────────────────────────────────────────────────────────────────

def test_request_schema_defaults():
    req = AnalysisRequest(symbol="BTC")
    assert req.symbol == "BTC"
    assert req.timeframe == "24h"
    assert req.question == ""


def test_request_schema_full():
    req = AnalysisRequest(
        symbol="eth",
        timeframe="7d",
        question="Should I buy ETH?",
    )
    assert req.symbol == "eth"
    assert req.timeframe == "7d"


# ─────────────────────────────────────────────────────────────────────────────
# API endpoints (structure only — no LLM calls)
# ─────────────────────────────────────────────────────────────────────────────

def test_list_symbols():
    resp = client.get("/api/v1/symbols")
    assert resp.status_code == 200
    assert "BTC" in resp.json()["well_supported"]


def test_list_models():
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    assert "orchestrator_model" in resp.json()
