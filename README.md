# Crypto AI Council

A production-ready **multi-agent crypto analysis system** built with LangGraph and local open-source LLMs via Ollama.

**No cloud API keys required.** Everything runs on your machine.

---

## What It Does

You ask: *"Should I buy BTC today?"*

Seven specialised AI agents debate the question and return:

```json
{
  "decision": "BUY",
  "confidence": 72,
  "bullish_factors": ["RSI oversold at 28", "Exchange outflows dominating", "..."],
  "bearish_factors": ["Overbought Bollinger Band", "Regulatory uncertainty", "..."],
  "risks": ["High volatility — 24h range 6.2%", "..."],
  "summary": "Technical and on-chain signals align bullishly...",
  "time_horizon": "24-48 hours"
}
```

---

## Architecture — Council of LLMs

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│       fetch_data_node           │  ← Market price, news, on-chain data
│  (CoinGecko / NewsAPI / Mock)   │    fetched in PARALLEL
└────────────────┬────────────────┘
                 │
    ┌────────────▼────────────┐
    │     analyze_node        │  ← All 4 agents run in PARALLEL
    │ ┌─────────────────────┐ │
    │ │ Technical Agent     │ │  RSI, MACD, Bollinger Bands, trend
    │ │ On-Chain Agent      │ │  Exchange flows, NVT, whale activity
    │ │ Sentiment Agent     │ │  News headlines, sentiment score
    │ │ Macro Agent         │ │  Market cycle, risk-on/off assessment
    │ └─────────────────────┘ │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │     risk_node           │  ← Reviews conflicts between agents
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │     critic_node         │  ← Challenges assumptions (deepseek-r1)
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │     decision_node       │  ← Weighted consensus → BUY/SELL/HOLD
    └────────────┬────────────┘
                 │
              Response
```

---

## Recommended Local Models

Download these via Ollama. Choose based on your hardware:

| Role | Model | VRAM | Download Command |
|---|---|---|---|
| Orchestrator + Analysts | `qwen2.5:14b` | ~10 GB | `ollama pull qwen2.5:14b` |
| Critic (reasoning) | `deepseek-r1:7b` | ~5 GB | `ollama pull deepseek-r1:7b` |
| Lightweight alternative | `llama3.1:8b` | ~6 GB | `ollama pull llama3.1:8b` |
| High-end (best quality) | `qwen2.5:32b` | ~22 GB | `ollama pull qwen2.5:32b` |

**Why these models?**
- `qwen2.5` — excellent structured JSON output, strong reasoning, tool calling support
- `deepseek-r1` — built-in chain-of-thought (shows its thinking), ideal for the critic role
- All models support tool calling, which the agent framework requires

---

## Quick Start (No Docker)

### 1. Install Ollama

Download from **https://ollama.com/download** and install.

### 2. Pull models

```bash
# Required: main analyst model (~10 GB)
ollama pull qwen2.5:14b

# Required: critic model with reasoning (~5 GB)
ollama pull deepseek-r1:7b
```

Verify Ollama is running:
```bash
ollama list
```

### 3. Clone / navigate to this project

```bash
cd crypto_ai
```

### 4. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment

```bash
cp .env.example .env
# Edit .env if you want to use real APIs or different models
# The defaults work with zero changes
```

### 7. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 8. Open Swagger UI

Visit **http://localhost:8000/docs** in your browser.

---

## Quick Start (Docker)

```bash
# Build and start everything (API + Ollama)
docker compose up --build

# Pull models into the Ollama container (first time only)
docker compose exec ollama ollama pull qwen2.5:14b
docker compose exec ollama ollama pull deepseek-r1:7b
```

API available at **http://localhost:8000**

---

## Example API Calls

### Using Swagger UI (easiest)
Go to http://localhost:8000/docs → click `POST /api/v1/analyze` → `Try it out`

### Using curl

```bash
# BTC analysis
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"symbol": "BTC", "timeframe": "24h", "question": "Should I buy BTC today?"}'

# ETH 7-day outlook
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"symbol": "ETH", "timeframe": "7d", "question": "Analyse ETH 7-day outlook"}'

# SOL risk assessment
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"symbol": "SOL", "timeframe": "24h", "question": "Give risk assessment for SOL"}'
```

### Using Python

```python
import httpx

response = httpx.post(
    "http://localhost:8000/api/v1/analyze",
    json={
        "symbol": "BTC",
        "timeframe": "24h",
        "question": "Should I buy BTC today?"
    }
)
result = response.json()

print(f"Decision: {result['final_decision']['decision']}")
print(f"Confidence: {result['final_decision']['confidence']}%")
print(f"Summary: {result['final_decision']['summary']}")
```

---

## Project Structure

```
crypto_ai/
├── app/
│   ├── main.py                   ← FastAPI app entry point
│   ├── api/
│   │   └── routes.py             ← API endpoints
│   ├── agents/
│   │   ├── base.py               ← Shared agent factory (run_agent function)
│   │   ├── technical.py          ← Technical Analysis Agent
│   │   ├── onchain.py            ← On-Chain Analysis Agent
│   │   ├── sentiment.py          ← Sentiment & News Agent
│   │   ├── macro.py              ← Macro Environment Agent
│   │   ├── risk.py               ← Risk Assessment Agent
│   │   ├── critic.py             ← Critic / Debate Agent (deepseek-r1)
│   │   └── decision.py           ← Final Decision Agent
│   ├── graph/
│   │   ├── state.py              ← LangGraph TypedDict state
│   │   └── workflow.py           ← LangGraph StateGraph pipeline
│   ├── models/
│   │   └── schemas.py            ← All Pydantic schemas
│   ├── tools/
│   │   ├── market_data.py        ← CoinGecko + mock price data
│   │   ├── indicators.py         ← Pure-Python technical indicators
│   │   ├── news.py               ← NewsAPI + mock headlines
│   │   └── onchain_data.py       ← Mock on-chain metrics
│   ├── services/
│   │   └── analysis.py           ← Business logic layer
│   └── config/
│       └── settings.py           ← Pydantic settings (reads .env)
├── tests/
│   └── test_api.py               ← Pytest tests (no Ollama needed)
├── .env.example                  ← Config template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Configuration

All settings are in `.env`. Key options:

| Variable | Default | Description |
|---|---|---|
| `ORCHESTRATOR_MODEL` | `qwen2.5:14b` | Model for final decision + orchestration |
| `ANALYST_MODEL` | `qwen2.5:14b` | Model for 4 analysis agents |
| `CRITIC_MODEL` | `deepseek-r1:7b` | Model for critic (use a reasoning model) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `BUY_THRESHOLD` | `0.60` | Weighted score above this → BUY |
| `SELL_THRESHOLD` | `0.40` | Weighted score below this → SELL |
| `COINGECKO_API_KEY` | *(blank)* | Optional — use real price data |
| `NEWS_API_KEY` | *(blank)* | Optional — use real news headlines |

### Swapping Models

Edit `.env`:
```bash
# Lightweight setup (6 GB VRAM)
ORCHESTRATOR_MODEL=llama3.1:8b
ANALYST_MODEL=llama3.1:8b
CRITIC_MODEL=llama3.1:8b

# High-end setup (24 GB VRAM)
ORCHESTRATOR_MODEL=qwen2.5:32b
ANALYST_MODEL=qwen2.5:14b
CRITIC_MODEL=deepseek-r1:14b
```

---

## Running Tests

```bash
pytest tests/ -v
```

Tests cover data tools, schemas, and API structure — no Ollama required.

---

## Adding Real Data APIs (Optional)

The system uses **mock data by default**. To enable real data:

1. **CoinGecko** (real prices): Get free key at https://coingecko.com/api
   ```
   COINGECKO_API_KEY=your_key_here
   ```

2. **NewsAPI** (real headlines): Get free key at https://newsapi.org
   ```
   NEWS_API_KEY=your_key_here
   ```

---

## How Scoring Works

Each agent returns:
- `bullish_score` (0.0–1.0)
- `bearish_score` (0.0–1.0)
- `confidence` (0.0–1.0)

Final weighted score:
```
weighted_score =
  technical.bull_frac  × 0.25
  + onchain.bull_frac  × 0.20
  + sentiment.bull_frac × 0.20
  + macro.bull_frac    × 0.15
  + risk.bull_frac     × 0.20

if weighted_score >= 0.60 → BUY
if weighted_score <= 0.40 → SELL
else                      → HOLD
```

The critic agent then reviews all outputs and may adjust the final confidence.

---

## Disclaimer

**This is an educational AI project — NOT financial advice.**
Never make real investment decisions based solely on AI output.
Always do your own research and consult a financial advisor.

---

## Detailed Workflow Doc

For a deep breakdown of orchestration, state flow, node inputs/outputs, and agent-by-agent behavior, see:

- [WORKFLOW_README.md](./WORKFLOW_README.md)

---

## Detailed Pipeline (Inputs, Outputs, Agents)

### End-to-End Runtime Pipeline

```text
Client
  |
  | POST /api/v1/analyze
  v
FastAPI Route (app/api/routes.py)
  |
  v
Service Layer: run_analysis() (app/services/analysis.py)
  |
  | build initial CryptoState
  v
LangGraph Workflow (app/graph/workflow.py)
  |
  +--> Node 1: fetch_data_node (parallel ingestion)
  |       - market_data
  |       - news_data
  |       - onchain_data
  |
  +--> Node 2: analyze_node (parallel 4-agent analysis)
  |       - technical_analysis
  |       - onchain_analysis
  |       - sentiment_analysis
  |       - macro_analysis
  |
  +--> Node 3: risk_node
  |       - risk_assessment
  |
  +--> Node 4: critic_node
  |       - critic_feedback
  |
  +--> Node 5: decision_node
  |       - final_decision
  v
AnalysisResponse JSON
```

### Node-Level Inputs and Outputs

| Node | Inputs | Internal Work | Outputs |
|---|---|---|---|
| `fetch_data_node` | `symbol` | Runs 3 async tasks in parallel: market, news, on-chain fetch | `market_data`, `news_data`, `onchain_data` |
| `analyze_node` | `symbol`, `timeframe`, `market_data`, `news_data`, `onchain_data` | Computes indicators, then runs 4 analyst agents in parallel | `technical_analysis`, `onchain_analysis`, `sentiment_analysis`, `macro_analysis` |
| `risk_node` | 4 analyst outputs + `market_data` + request metadata | Reconciles disagreement and volatility into risk-adjusted view | `risk_assessment` |
| `critic_node` | 4 analyst outputs + `risk_assessment` + request metadata | Adversarial critique, contradiction and weak-assumption detection | `critic_feedback` |
| `decision_node` | all prior outputs + request metadata | Deterministic weighted score + final synthesis | `final_decision` |

### Agent-Level Inputs and Outputs

| Agent | Inputs | What It Evaluates | Output |
|---|---|---|---|
| Technical Agent | `market_data` + computed indicators + request metadata | Trend, RSI, MACD, Bollinger, S/R, momentum | `AgentOutput` |
| On-Chain Agent | `onchain_data`, `market_data.price_usd`, request metadata | Exchange flow direction, active addresses, whale activity, NVT | `AgentOutput` |
| Sentiment Agent | `news_data` + request metadata | Headline quality, catalyst significance, sentiment regime | `AgentOutput` |
| Macro Agent | `market_data` + request metadata | Market cycle position, liquidity context, risk-on/risk-off inference | `AgentOutput` |
| Risk Agent | 4 analyst outputs + `market_data` + request metadata | Analyst disagreement, volatility, confidence adjustment | `AgentOutput` |
| Critic Agent | 4 analyst outputs + risk output + request metadata | Contradictions, weak assumptions, overconfidence checks | `CriticFeedback` |
| Decision Agent | all agent outputs + critic + market snapshot + request metadata | Weighted consensus + final BUY/SELL/HOLD narrative | `FinalDecision` |

### Parallel vs Sequential Execution

| Stage | Mode |
|---|---|
| `fetch_data_node` | Parallel (`asyncio.gather`) |
| `analyze_node` | Parallel (`asyncio.gather`) |
| `risk_node` -> `critic_node` -> `decision_node` | Sequential |

### Data Source Truth (Current Code)

| Data Block | Live Source | Fallback / Current Behavior |
|---|---|---|
| `market_data` | CoinGecko (if `COINGECKO_API_KEY` set) | Mock generator |
| `news_data` | NewsAPI (if `NEWS_API_KEY` set) | Mock headlines/sentiment |
| `onchain_data` | Not wired to live provider yet | Mock generator |
