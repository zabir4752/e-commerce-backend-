# Run from a Clean State

Before calling `POST /assistant/ask`, `POST /assistant/chat`, or `POST /products/import-from-url` (for unstructured HTML pages), export your Gemini API key in your shell (`export OPENAI_API_KEY="your-key"` or `export GEMINI_API_KEY="your-key"`, and optionally override `OPENAI_BASE_URL` and `LLM_MODEL`).

Run this single command from the repository root to reset the SQLite database, install dependencies, auto-seed from `fixtures/seed_data.json`, and start the FastAPI server:

```bash
rm -f ecommerce.db && python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/uvicorn app.main:app --app-dir code --host 127.0.0.1 --port 8000
```

Once running, interactive API docs are available at `http://127.0.0.1:8000/docs`.
