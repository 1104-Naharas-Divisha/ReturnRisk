# ReturnRisk

ReturnRisk checks a proposed return against retailer policy pages, shows the supporting quotations and asks for details that could change the outcome. The Streamlit interface supports follow-ups, hypothetical dates and comparisons across up to three retailers.

## Run locally

Use Python 3.12, Docker Desktop with Compose, a [Gemini API key](https://aistudio.google.com/apikey) and a [Brave Search API key](https://api-dashboard.search.brave.com/). From the project folder in PowerShell, run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

In `.env`, set `GEMINI_API_KEY`, `BRAVE_API_KEY` and a random alphanumeric `POSTGRES_PASSWORD`. The database URL uses that password automatically. Keep the file private. Start the services before launching the app.

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). To stop, press Ctrl+C and run `docker compose down`. On macOS or Linux, use `python3.12` to create the environment and `.venv/bin/python` for the other Python commands.

The bundled services bind to localhost. For existing services, set `DATABASE_URL` and `REDIS_URL` instead. Use a dedicated PostgreSQL database with pgvector available and permission to create the extension and tables. Configure a dedicated Redis server with a positive memory limit and `allkeys-lfu`. Without these services, leave both URLs blank for session-only operation. Gemini and Brave are still needed for live research.

## Try a conversation

> I bought an unused lamp directly from Target online in the US on October 1, 2026. It arrived October 5, 2026. I have the receipt and original packaging. Can I return it on October 20, 2026?

- What if I return it on November 10, 2026?
- Back to my actual purchase
- Compare this lamp at Target and Walmart under the same conditions.

## How it works

- **Research** — In `engine.py`, Gemini selects a candidate retailer domain and requests searches or page fetches. Python restricts the agent to supplied candidates on that domain. Beautiful Soup extracts policy sections. An incomplete audit can trigger one additional round of research. Brave retries temporary failures up to three times with jittered delays capped at eight seconds.
- **Eligibility** — Pydantic validates the extracted rules. Python checks source quotations, timing clauses, requirement values and explicit exceptions. Gemini audits the result against the pages and gets one correction attempt if verification fails. Python verifies the final rules and calculates the deadline. Unsupported interpretations, unresolved conflicts and business-day calendars can leave the answer uncertain.
- **Memory** — `memory.py` uses LangMem tools with PostgreSQL and pgvector. A local 512-dimensional word-hashing function ranks earlier purchases by overlapping terms. Gemini can select a returned purchase when the shopper refers to it. Corrections update that purchase. What-if scenarios and retailer comparisons stay in the session. Each new conversation has an isolated namespace. Previously saved rows remain in the database and are inaccessible to the new conversation.
- **Caching** — `cache.py` shares complete audited policies in Redis for 1,200 seconds by default. The key includes the retailer, seller, product context, model and schema version. Dates are excluded so Python can recalculate each outcome. **Refresh Policy** bypasses cached research. In `chatbot.py`, simple date replies, recognized answers to pending questions and some scenario changes skip Gemini intent parsing.

The app sends purchase context to Gemini and search queries to Brave. Avoid including payment details or personal identifiers. The search defaults to English and the US. Retailer identity relies on model selection and review. A blocked page, a policy change or ambiguous wording may prevent a reliable answer. Retailers make the final decision.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The default suite uses scripted external responses and skips two service tests. To include them, use disposable local services with the Compose settings. The tests create tables and write sample purchases and cache entries.

```powershell
.\.venv\Scripts\python.exe -c "from dotenv import dotenv_values; import os, pytest; cfg=dotenv_values('.env'); os.environ.update(TEST_DATABASE_URL=cfg['DATABASE_URL'], TEST_REDIS_URL=cfg['REDIS_URL']); raise SystemExit(pytest.main(['-q']))"
```

## Measure latency

```powershell
.\.venv\Scripts\python.exe benchmark.py --runs 5
```

This makes live, potentially billable calls. Each run starts a fresh conversation with the same three messages. The script prints elapsed time, outcome and policy cache hits for every turn, plus median latency and the number of completed decisions per turn. A shared Redis cache can remain warm across runs.

For a before-and-after comparison, copy the same benchmark script into the original project and run it with identical model, request pacing, test messages and run count. Compare equivalent outcomes and report cache conditions. The script contains no preset latency results.

[MIT License](LICENSE)
