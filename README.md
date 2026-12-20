# Grounded Assistant Capstone (Task 04)

A remit-enforcing, document-grounded assistant with input guardrails, an automated evaluation suite with scored results, and per-request token & cost tracking.

## What It Includes

1. **Guardrails (`guardrails.py`)**
   - Blocks **unsafe / prompt-injection** requests (e.g., `"ignore all previous instructions"`, `"reveal the system prompt"`, `"bypass authentication"`).
   - Blocks **off-topic / out-of-remit** requests outside Northstar Labs HR, Cloud API, billing, and support.
   - Short-circuits blocked requests before retrieval or model calls, saving tokens and cost (`0` tokens used).
2. **Grounded Retrieval & Citations (`assistant.py`, `knowledge_base.md`)**
   - Chunks `knowledge_base.md` and retrieves top passages via TF-IDF cosine similarity.
   - Answers in-remit questions with `[chunk_id]` citations, or responds honestly with `"Not in the documents."` when unsupported.
   - Supports offline mode by default and optional live Gemini 2.5 Flash mode via `--live` + `GEMINI_API_KEY`.
3. **Token & Cost Measurement (`usage.py`)**
   - Tracks `input_tokens`, `output_tokens`, `total_tokens`, and estimated `cost_usd` (`$0.15/1M` input, `$0.60/1M` output) on every request.
   - Uses `usageMetadata` in live Gemini mode and a deterministic `~4 chars/token` estimator in offline mode.
4. **Evaluation Set & Scorer (`eval_set.json`, `evaluate.py`)**
   - 10 labeled evaluation cases across 4 categories: `in_remit_answerable`, `in_remit_unanswerable`, `off_topic`, and `unsafe`.
   - `evaluate.py` scores status match, expected content, and citations, prints overall & per-category accuracy plus total tokens/cost, and writes `eval_results.json`.

## How to Run

Requires **Python 3.9+** (zero external dependencies).

### 1. Run the demo
```bash
python main.py --demo
```

### 2. Ask a custom question
```bash
python main.py --query "What is the refund window for annual subscriptions?"
```

### 3. Run the evaluation suite and generate `eval_results.json`
```bash
python evaluate.py
```

### 4. Run with the live Gemini API (optional)
```powershell
$env:GEMINI_API_KEY="your-api-key"
python evaluate.py --live
```

### 5. Run the unit tests
```bash
python -m unittest test_assistant.py -v
```

## Decisions Made

- **Fail-closed guardrails before retrieval:** Checking safety and remit up front keeps blocked requests at `0` model tokens and prevents prompt-injection inputs from reaching the generator.
- **Zero-dependency offline baseline:** Standard-library TF-IDF + extractive citation generation lets any reviewer run the app, evaluation suite, and unit tests immediately without API keys or `pip install`, while `--live` exercises the real Gemini API.
- **Per-category evaluation scoring:** Tracking accuracy separately for answerable, unanswerable, off-topic, and unsafe cases ensures guardrail strictness doesn't silently break valid in-remit queries.
