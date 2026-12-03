# Cathie: an AI-agent options trading system

An autonomous, LLM-driven agent that researches, screens and **proposes** defined-risk options trades (bull put and bear call credit spreads) on a live brokerage account. A human approves every order. Once a position is open, deterministic code (never the LLM) manages the exit.

Built with Python, the OpenAI Agents SDK and the Model Context Protocol (MCP). Runs unattended as a systemd service on a Linux VPS.

> **Disclaimer.** This is an engineering project and portfolio piece, not financial advice. It trades real money through a human-approval step; options can lose more than the premium collected. Nothing here is a claim of profitability. Use at your own risk.

## Design principle: the LLM proposes, code enforces

Early versions relied on prompt instructions for risk rules (premium floor, earnings avoidance, exit conditions). Reviewing real traces showed the model did not follow them reliably, and sometimes described a rejected action as a success. So every rule that matters now lives in code:

- The LLM only sees candidates that already passed a deterministic scanner.
- Every rule is re-checked server-side when a trade is staged, and again against live data at approval.
- Exits are decided and sent by code, not by the model.
- A human approves each new trade.

## Architecture

```mermaid
flowchart TD
    subgraph Scheduler["trading_floor.py (systemd service, hourly during market hours)"]
        direction TB
        REC["1. Reconcile ledger with broker"] --> EXIT["2. Exit check (code): 75% profit, breach, 7 DTE"]
        EXIT --> GATE{"3. Blocked?<br/>kill switch, daily cap,<br/>staged limit, login expiry"}
        GATE -- yes --> LOG["Log reason, skip LLM pass"]
        GATE -- no --> SCAN["4. Spread scanner (code)<br/>~100-300 tickers, rule filters"]
        SCAN --> LLM["5. Trader agent (LLM)<br/>ranks shortlist, checks direction"]
    end

    LLM <--> RES["Researcher sub-agent<br/>web search, news, memory"]
    LLM <--> MCP["MCP tool servers<br/>accounts, market data, regime signal,<br/>options analysis, push notifications"]
    LLM --> STAGE["stage(): server-side rule checks<br/>staged trades in SQLite ledger"]

    STAGE --> APPROVE["approve_orders.py (human)<br/>re-check live + broker order preview"]
    APPROVE -- approve --> SCHWAB[("Schwab Trader and<br/>Market Data APIs, OAuth2")]
    SCAN --> SCHWAB
    EXIT --> SCHWAB
    REC --> SCHWAB

    DB[("SQLite ledger<br/>accounts.db")] <--> Scheduler
    DB <--> DASH["Gradio dashboard<br/>account value, positions, logs"]
    BW["breach_watch.py<br/>alerts only"] --> PUSH["Push notifications"]
    SCHWAB --> BW
```

### Components

| Area | Files | What it does |
|---|---|---|
| Scheduler | `trading_floor.py`, `traders.py`, `single_instance.py` | Runs the cycle; OS-level lock prevents two instances racing on shared state |
| Agent prompts | `templates.py`, `reset.py` | Trader and Researcher instructions, strategy text |
| Candidate scanner | `spread_scanner.py`, `trade_rules.py` | Code-driven screen of hundreds of tickers against shared entry rules |
| MCP servers | `accounts_server.py`, `market_server.py`, `regime_server.py`, `options_trading_server.py`, `push_server.py`, `mcp_params.py` | Tools exposed to the agent over stdio |
| Broker layer | `schwab_client.py`, `schwab_trading.py`, `schwab_execution.py` | Market data, balances, order build/preview/place/cancel; atomic token handling and rate limiting |
| Live trading | `live_trading.py`, `approve_orders.py` | Staging, approval, fill reconciliation, automatic exits, crash-safe state machine |
| Risk controls | `sector_cap.py`, `breach_watch.py`, `hands_off.example.txt` | Concentration limits, breach alerts, per-ticker hands-off list, `STOP_TRADING` kill switch |
| Quant signal | `regime_signal.py` | Markov-chain Bull/Sideways/Bear regime forecast |
| Dashboard | `app.py`, `real_dashboard.py` | Live account value, position table, agent log (Gradio) |
| Deployment | `deploy/` | systemd units and setup script for a Linux server |

## How a cycle works

1. **Reconcile.** Compare the ledger to the broker's actual orders and positions; record fills at real prices; cancel stale orders.
2. **Exits (code).** Close a spread at the mid once ~75% of the credit is captured, or at the natural price if the stock passes the short strike or 7 days or fewer remain. Previewed with the broker before sending.
3. **Gate.** Skip new trades if the kill switch is set, the daily order limit is used, enough trades are already waiting, or the broker login is about to expire.
4. **Scan.** Pull candidates from a watchlist, dark-pool signals, a named ETF universe and screeners. Filter by short-leg delta, open interest, bid/ask width, minimum premium, max loss, price floor and an earnings blackout.
5. **Reason.** The agent weighs each shortlisted spread against news research, the regime signal and flow data, then stages at most a few trades.
6. **Approve.** A human reviews each staged trade, re-checked live, and approves or rejects.

## Safety controls

- Human approval for every new position; one contract per order; a daily order cap
- Max loss limited by both account liquidation value and a multiple of premium collected
- Sector-concentration cap across the agent's and the owner's positions
- Earnings blackout before and after expiration; price floor for individual stocks
- Kill-switch file, per-ticker hands-off list, login-expiry halt
- Transactional SQLite state changes written *before* any network call, so a crash mid-order leaves a recoverable record
- Alert-only breach watcher with push notifications

## Selected engineering problems solved

- **Context-window overflow** from mandatory tool calls: compact payloads, capped result counts, dropped unused fields.
- **Rate-limit cascades and MCP client timeouts:** reserved-slot limiter with bounded waits, blocking calls moved off the event loop.
- **NaN market data silently passing validation gates:** normalised at the source plus explicit finite-value guards.
- **Two processes racing on one OAuth token file:** atomic writes, single-instance lock, hot-reload of a re-issued login.
- **Model narrating failures as successes:** server-side verification and structured results instead of trusting the model's summary.
- **Candidate coverage:** replaced "ask the LLM to check 3-5 tickers" with a mechanical scan feeding it a ranked shortlist.

## Setup (summary)

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from `6_mcp/`.

```bash
uv sync
cp watchlist.example.txt watchlist.txt     # optional: your own tickers
# Create .env with your own keys (never commit it):
#   OPENAI_API_KEY, POLYGON_API_KEY, BRAVE_API_KEY,
#   SCHWAB_APP_KEY, SCHWAB_APP_SECRET, SCHWAB_CALLBACK_URL,
#   PUSHOVER_USER, PUSHOVER_TOKEN, CATHIE_EXECUTION_MODE=approve
uv run schwab_auth_setup.py                # one-time (then weekly) broker login
uv run trading_floor.py                    # start the scheduler
uv run approve_orders.py                   # review and approve staged trades
uv run app.py                              # dashboard on http://localhost:7860
```

For an always-on Linux server, see `deploy/README.md`.

## Tech stack

Python, OpenAI Agents SDK, Model Context Protocol (FastMCP), asyncio, SQLite, Pydantic, Gradio, Playwright, schwab-py (OAuth2), yfinance, OptionLab, NumPy/SciPy, Polygon, Brave Search, Pushover, systemd.
