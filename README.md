# BlueBird E-Commerce Backend

## Task 0 — Foundation: Minimal E-commerce Backend

### Assumptions Made
- **No authentication / authorization:** Kept minimal per Task 0 scope (no JWT/OAuth); guest ordering and customer lookups use `email` or `customer_id` directly.
- **SQLite database:** Uses local `sqlite:///./ecommerce.db` with `SQLModel` ORM. Auto-creates tables and seeds from `fixtures/seed_data.json` on startup if `Product` and `Customer` tables are empty.
- **Product `attributes`:** Stored as a JSON-serialized string in SQLite (`"{}"` by default); API accepts either a JSON object (`dict`) or string on create/update.
- **Package layout:** Application code is placed in `code/app/` (with `pythonpath = ["code"]` in `pyproject.toml`) to avoid shadowing Python's standard-library `code` module.

### Exclusions & Incomplete Work
- No JWT/OAuth authentication, payment gateway integration, or frontend UI (explicitly excluded for Task 0).
- No AI assistant / search / scraping features yet (deferred to Tasks 1–3).

### External / Third-Party Services Used
| Provider | Purpose | Task |
| --- | --- | --- |
| None | No external services used in Task 0 | Task 0 |

### Time Spent
- **Task 0:** 45 minutes (0.75 hours)

---

## Task 1 — Basic: Product Catalog Assistant (`POST /assistant/ask`)

### Assumptions Made
- **Single-turn catalog Q&A:** `POST /assistant/ask` answers single-turn product questions grounded strictly in the SQLite `Product` table (`id`, `name`, `category`, `sku`, `price`, `stock`, `description`, `attributes`).
- **Context strategy:** For small catalogs (`<= 50` products), the full catalog JSON is supplied to the LLM so comparative/general queries (e.g., cheapest item, category listings) work accurately; for larger catalogs, keyword matching selects the top 20 relevant products.
- **Model configuration:** Uses the official `openai` Python SDK targeting Gemini's OpenAI-compatible endpoint (`OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL=gemini-2.5-flash`). API keys are read from `OPENAI_API_KEY` or `GEMINI_API_KEY` environment variables (never stored in `.env` or committed).

### Exclusions & Incomplete Work
- No multi-turn conversation history, tool/function calling, order tracking, or order placement via the assistant (deferred to Task 2).
- No vector embeddings / external search index (unnecessary for the current catalog size).

### External / Third-Party Services Used
| Provider | Purpose | Task |
| --- | --- | --- |
| Google Gemini API (`gemini-2.5-flash` via OpenAI-compatible endpoint) | Natural-language catalog Q&A (`POST /assistant/ask`) | Task 1 |

### Time Spent
- **Task 1:** 45 minutes (0.75 hours)

---

## Task 2 — Mid: Multi-Turn Tool-Calling Chat Assistant (`POST /assistant/chat`)

### Assumptions Made
- **Response schema:** `POST /assistant/chat` accepts `{ "message": str, "session_id": str | null }` and returns `{ "session_id": str, "reply": str, "tool_calls": list[str], "order_id": int | null }`.
- **SQLite session persistence:** Multi-turn conversation history is persisted in SQLite (`ChatSession` and `ChatMessage` tables) so sessions survive server restarts. Passing an unknown `session_id` returns `404 Not Found`; omitting it (or passing `null`) creates a new session.
- **Explicit confirmation before order creation:** The assistant summarizes items, quantities, unit prices, total amount, and customer info (`customer_id` or `email`, plus `name`, `phone`, `address` for new guest customers) and only creates the order after the user confirms (`confirmed=true` in `place_order`).
- **Tool execution & pricing integrity:** Uses direct OpenAI-compatible function calling (`search_products`, `check_orders`, `place_order`) without external agent frameworks. `place_order` shares the atomic transaction logic with `POST /orders`, enforcing server-side catalog pricing and stock validation.
- **Gemini OpenAI-compatibility handling:** Preserves `tool_call.id` (including empty string `""`) and provider-specific fields such as `extra_content` (`thought_signature`) across turns, and caps tool-calling iterations at `MAX_TOOL_ROUNDS = 5`.

### Exclusions & Incomplete Work
- No order cancellation, order modification, or payment processing via chat (kept minimal: product search, order lookup, and order placement).
- No user authentication/JWT; order lookup ownership checks rely on `order_id`, `customer_id`, or `email` provided in the chat.
- Tests mock the OpenAI/Gemini client (`FakeChatClient`); live end-to-end verification requires a valid `OPENAI_API_KEY` or `GEMINI_API_KEY` exported at runtime.

### External / Third-Party Services Used
| Provider | Purpose | Task |
| --- | --- | --- |
| Google Gemini API (`gemini-2.5-flash` via OpenAI-compatible endpoint) | Multi-turn tool-calling chat assistant (`POST /assistant/chat`) | Task 2 |

### Time Spent
- **Task 2:** 1 hour 15 minutes (75 minutes)

---

## Task 3 — Expert: Bulk Product Import from URL (`POST /products/import-from-url`)

### Assumptions Made
- **Request & response schema:** `POST /products/import-from-url` accepts `{ "url": str, "dry_run": bool }` (default `dry_run: false`) and returns `{ "url": str, "dry_run": bool, "extracted_count": int, "imported_count": int, "skipped_count": int, "products": list[ImportedProductPreview], "skipped": list[ProductImportSkipped], "errors": list[str] }`.
- **Two-stage extraction without heavy scraping frameworks:** Fetches pages with `httpx` (using Python's built-in `HTMLParser` instead of Playwright/Selenium/LangChain). If the target URL returns `application/json`, `application/ld+json`, or HTML containing Schema.org `Product` JSON-LD with prices, products are extracted deterministically; otherwise `<script>`, `<style>`, `<noscript>`, `<svg>`, and HTML comments are stripped and visible text (capped at `30,000` chars) is passed to Gemini (`gemini-2.5-flash` via the `openai` SDK) with strict JSON output (`{"products": [...]}`).
- **Field defaults & deterministic SKUs:** When a source listing omits `category` or `stock`, defaults to `"General"` and `10` (while `"out of stock"` / `0` maps to `0`). When `sku` is missing, generates a deterministic SKU (`IMP-<SLUG>-<SHA256_8>`) from `(final_url, name)` so `dry_run=true` previews match `dry_run=false` persistence and repeated imports stay idempotent.
- **Deduplication policy:** Products whose `sku` already exists in SQLite (or duplicates within the same source batch) are **skipped** and listed under `skipped` rather than overwriting live inventory/pricing. Items failing validation (missing `name`, `price <= 0`, `stock < 0`) are skipped and reported in `errors`.
- **Security & resource limits:** Enforces `http`/`https` schemes, blocks loopback/private/link-local/internal hosts and DNS resolutions (SSRF protection, re-checked across up to `3` redirects), caps response size at `2 MB`, caps imported batch size at `100` items, and instructs the LLM to treat webpage content strictly as untrusted data.

### Exclusions & Incomplete Work
- No JavaScript/SPA browser rendering (Playwright/Selenium excluded per architecture constraints), pagination crawling across multi-page catalogs, or scheduled re-sync jobs.
- Existing SKUs are skipped rather than updated/upserted; updating price/stock for existing products remains on `PATCH /products/{product_id}`.
- Automated tests (`tests/test_import.py`) mock outbound HTTP via `httpx.MockTransport` and the LLM client (`FakeExtractionClient`); live extraction against external websites requires runtime network access and an exported `OPENAI_API_KEY` or `GEMINI_API_KEY`.

### External / Third-Party Services Used
| Provider | Purpose | Task |
| --- | --- | --- |
| Google Gemini API (`gemini-2.5-flash` via OpenAI-compatible endpoint) | Structured product extraction from unstructured HTML/webpage text (`POST /products/import-from-url`) | Task 3 |

### Time Spent
- **Task 3:** 1 hour 15 minutes (75 minutes)
