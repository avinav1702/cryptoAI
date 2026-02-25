# Crypto AI Workflow and Orchestration

This document explains the runtime workflow from request ingestion to final response.
It focuses on:

1. End-to-end pipeline stages
2. Inputs and outputs of each node and agent
3. Parallel vs sequential execution
4. Data-source truth (live vs mock)

---

## 1) End-to-End Pipeline

```text
Client
  |
  | POST /api/v1/analyze
  v
FastAPI route (app/api/routes.py)
  |
  v
run_analysis() service (app/services/analysis.py)
  |
  | build initial CryptoState
  v
LangGraph compiled workflow (app/graph/workflow.py)
  |
  +--> [Node 1] fetch_data_node
  |      - fetch market data
  |      - fetch news data
  |      - fetch on-chain data
  |      (3 tasks in parallel)
  |
  +--> [Node 2] analyze_node
  |      - compute technical indicators
  |      - run technical agent
  |      - run on-chain agent
  |      - run sentiment agent
  |      - run macro agent
  |      (4 agents in parallel)
  |
  +--> [Node 3] risk_node
  |      - run risk agent (sequential)
  |
  +--> [Node 4] critic_node
  |      - run critic agent (sequential)
  |
  +--> [Node 5] decision_node
  |      - weighted score
  |      - final decision agent
  |      (sequential)
  v
AnalysisResponse -> JSON to client
```

---

## 2) Runtime State Contract

The graph shares a single state object: `CryptoState` in `app/graph/state.py`.

Main state keys:

- request inputs: `symbol`, `timeframe`, `question`
- ingestion outputs: `market_data`, `news_data`, `onchain_data`
- analysis outputs: `technical_analysis`, `onchain_analysis`, `sentiment_analysis`, `macro_analysis`
- refinement outputs: `risk_assessment`, `critic_feedback`
- final output: `final_decision`
- error channel: `error`

All keys are optional (`total=False`), so each node writes only what it owns.

---

## 3) Node-by-Node Orchestration

## Node 1: `fetch_data_node`

File: `app/graph/workflow.py`

### Inputs

- `symbol`

### Internal work

Runs 3 async tasks with `asyncio.gather`:

1. Market task
   - tries `_fetch_coingecko(symbol)` if `COINGECKO_API_KEY` is present
   - otherwise uses `_mock_market_data(symbol)`
2. News task
   - tries `_fetch_newsapi(symbol)` if `NEWS_API_KEY` is present
   - otherwise uses `_mock_news(symbol)`
3. On-chain task
   - currently `_mock_onchain(symbol)` only

### Outputs written to state

- `market_data: MarketData`
- `news_data: NewsData`
- `onchain_data: OnChainData`

### Data correctness note

- Without API keys, this is schema-correct simulated data.
- With keys, market/news may be live; on-chain is still mock in current code.

---

## Node 2: `analyze_node`

File: `app/graph/workflow.py`

### Inputs

- `symbol`, `timeframe`
- `market_data`
- `news_data`
- `onchain_data`

### Internal work

1. Computes indicators by calling `compute_indicators` from `app/tools/indicators.py`
2. Runs 4 analyst agents in parallel with `asyncio.gather`:
   - technical
   - on-chain
   - sentiment
   - macro

### Outputs written to state

- `technical_analysis: AgentOutput`
- `onchain_analysis: AgentOutput`
- `sentiment_analysis: AgentOutput`
- `macro_analysis: AgentOutput`

---

## Node 3: `risk_node`

File: `app/graph/workflow.py`

### Inputs

- `technical_analysis`
- `onchain_analysis`
- `sentiment_analysis`
- `macro_analysis`
- `market_data`
- `symbol`, `timeframe`

### Internal work

Runs risk agent that:

1. Measures agreement/disagreement across analyst bullish scores
2. Computes volatility proxy from `high_24h` vs `low_24h`
3. Produces risk-adjusted bullish/bearish/confidence output

### Outputs written to state

- `risk_assessment: AgentOutput`

---

## Node 4: `critic_node`

File: `app/graph/workflow.py`

### Inputs

- `technical_analysis`
- `onchain_analysis`
- `sentiment_analysis`
- `macro_analysis`
- `risk_assessment`
- `symbol`, `timeframe`

### Internal work

Runs adversarial critic agent that:

1. Identifies contradictions between agent conclusions
2. Flags weak assumptions
3. Adjusts confidence
4. Returns structured critique JSON

### Outputs written to state

- `critic_feedback: CriticFeedback`

---

## Node 5: `decision_node`

File: `app/graph/workflow.py`

### Inputs

- all five `AgentOutput`s: technical, on-chain, sentiment, macro, risk
- `critic_feedback`
- `market_data`
- `symbol`, `timeframe`, `question`

### Internal work

1. Computes deterministic weighted score in `app/agents/decision.py`
2. Builds algorithmic base decision from thresholds:
   - score >= `buy_threshold` -> BUY
   - score <= `sell_threshold` -> SELL
   - otherwise HOLD
3. Calls final decision LLM to synthesize executive output
4. If decision LLM fails, falls back to algorithmic decision

### Outputs written to state

- `final_decision: FinalDecision`

---

## 4) Agent-by-Agent Inputs and Behavior

Each specialist agent uses shared runner `run_agent()` from `app/agents/base.py`.
The runner:

1. Creates `ChatOllama` with JSON output expectation
2. Appends strict JSON schema instructions
3. Parses and clamps scores to valid ranges
4. Returns neutral fallback on failure (pipeline keeps running)

## Technical Analysis Agent

File: `app/agents/technical.py`

### Inputs

- `market_data` fields:
  - price, change, high, low, volume, ATH, distance from ATH
- computed indicator bundle:
  - trend, RSI, MACD, Bollinger bands, SMA20/SMA50, support/resistance, momentum signals
- `symbol`, `timeframe`

### Working logic

Prompt asks model to evaluate trend and momentum strength from indicator values and return structured bullish/bearish/confidence output.

### Output

- `AgentOutput` with `agent_name="Technical Analysis Agent"`

## On-Chain Analysis Agent

File: `app/agents/onchain.py`

### Inputs

- `onchain_data` fields:
  - active addresses, exchange inflow/outflow, large tx count, hash rate, NVT
- `market_data.price_usd`
- `symbol`, `timeframe`

### Working logic

Code precomputes:

- `net_flow_ratio = outflow / (inflow + outflow)`
- flow direction label

Prompt asks model to assess accumulation vs distribution and valuation implications.

### Output

- `AgentOutput` with `agent_name="On-Chain Analysis Agent"`

## Sentiment and News Agent

File: `app/agents/sentiment.py`

### Inputs

- `news_data`:
  - headline list
  - raw sentiment score (-1 to +1)
  - article count
- `symbol`, `timeframe`

### Working logic

Code maps raw sentiment to label (Very Bearish to Very Bullish), then prompts model to score signal quality and major catalysts.

### Output

- `AgentOutput` with `agent_name="Sentiment and News Agent"`

## Macro Environment Agent

File: `app/agents/macro.py`

### Inputs

- `market_data`:
  - price, change, market cap, volume, ATH data
- `symbol`, `timeframe`

### Working logic

Code derives:

- volume-to-market-cap ratio
- cycle-position label from ATH distance
- cap-tier label

Prompt asks model to infer risk-on/risk-off and macro posture from market structure.

### Output

- `AgentOutput` with `agent_name="Macro Environment Agent"`

## Risk Assessment Agent

File: `app/agents/risk.py`

### Inputs

- four analyst outputs: technical, on-chain, sentiment, macro
- `market_data`
- `symbol`, `timeframe`

### Working logic

Code derives:

- mean bullish score
- disagreement metric (std-dev style)
- volatility proxy from daily range

Prompt asks model to produce risk-adjusted direction and confidence.

### Output

- `AgentOutput` with `agent_name="Risk Assessment Agent"`

## Critic Agent

File: `app/agents/critic.py`

### Inputs

- technical, on-chain, sentiment, macro, risk agent outputs
- `symbol`, `timeframe`

### Working logic

Prompt asks model to challenge assumptions and overconfidence.
Parser strips optional `<think>` blocks and markdown fences before JSON parse.

### Output

- `CriticFeedback`:
  - `contradictions`
  - `weak_assumptions`
  - `adjusted_confidence`
  - `overall_critique`

## Final Decision Agent

File: `app/agents/decision.py`

### Inputs

- technical, on-chain, sentiment, macro, risk outputs
- critic feedback
- market snapshot
- original user question
- thresholds and weights from settings

### Working logic

1. Deterministic weighted-score computation
2. Base BUY/SELL/HOLD classification
3. LLM synthesis into user-facing summary and factors
4. Fallback to deterministic output on model failure

### Output

- `FinalDecision`:
  - decision
  - confidence
  - bullish factors
  - bearish factors
  - risks
  - summary
  - horizon
  - `agent_scores`
  - `weighted_score`

---

## 5) Parallelism Summary

Parallel stages:

1. `fetch_data_node`: market + news + on-chain ingestion
2. `analyze_node`: technical + on-chain + sentiment + macro agents

Sequential stages:

1. risk
2. critic
3. decision

This design reduces latency while preserving decision quality with staged refinement.

---

## 6) Output Contract Returned to Client

The API returns `AnalysisResponse` from `app/models/schemas.py`.
It includes:

1. request echo (`symbol`, `timeframe`, `question`)
2. ingestion snapshots (`market_data`, `news_data`, `onchain_data`)
3. all intermediate agent outputs
4. final recommendation (`final_decision`)
5. processing metadata (`processing_time_seconds`, `error`)

This means the system is fully inspectable: you can audit every stage, not just the final BUY/SELL/HOLD.
