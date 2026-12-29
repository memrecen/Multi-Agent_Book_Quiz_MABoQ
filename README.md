# MABQ — Multi-Agent Book Quiz

**MABQ** (Multi-Agent Book Quiz) is a local-first, multi-agent reading comprehension assessment system for children. By default it runs fully locally with **LangGraph**, **Streamlit**, **Pydantic**, and **Ollama** (`qwen3:8b`, `NUM_CTX=6144`), with optional OpenAI-compatible cloud API presets (`config.py`, `.env.example`) for faster offline book preparation or opt-in cloud usage. It analyzes short or long books, generates evidence-backed comprehension questions, conducts an interactive quiz with adaptive follow-up hints, evaluates responses on a 0–2 scale, and produces a structured reading comprehension report.

## Features

- **Offline Book Preparation Pipeline (`prepare_book.py`)**:
  - **Analyzer (`agents/analyzer.py`)**: Detects real chapter boundaries (EN/TR headings and standalone Roman numerals), skips bodyless `Contents` headings, filters short frontmatter (`< 80` words) and merges tiny tail chunks (`< 50` words), builds rolling context with verbatim character/quote grounding, summarizes long books via hierarchical Map-Reduce with `1-item` pass-through, and saves atomic resumable checkpoints.
  - **Planner (`agents/planner.py`)**: Uses dynamic chunk sampling for long books, deterministic pre-filters, Jaccard evidence/question deduplication, strict LLM review, hybrid lazy round-trip verification (content-token fast pass + synonym judge), targeted retry rounds for missing Bloom levels, and `evidence_paragraph` window extraction.
- **Live Quiz & Evaluation Agents**:
  - **Interviewer (`agents/interviewer.py`)**: Asks questions in a child-friendly tone and offers safe, open-ended follow-up hints with non-leaking fallback prompts.
  - **Evaluator (`agents/evaluator.py`)**: Defaults to **checklist mode** with **paragraph evidence context** (`EVAL_MODE="checklist"`, `EVAL_USE_PARAGRAPH=True`), deterministic score aggregation (`0`, `1`, `2`), optional multi-vote median scoring, and deterministic short-circuiting for pure `"I don't know"` replies (while sending answers that include guesses to the LLM).
  - **Reporter (`agents/reporter.py`)**: Generates a parent/teacher-friendly narrative report backed by deterministic code-computed scores (`scoring.py`), with an offline fallback report if Ollama is unreachable.
- **Resilience Layer (`llm.py`, `graph.py`, `scoring.py`, `app.py`, `prepare_book.py`)**:
  - Typed `LLMConnectionError` and `LLMParseError(ValueError)` exceptions.
  - Automatic JSON/schema retry with elevated temperature (`LLM_JSON_RETRY_TEMPERATURE = 0.25`) and concise validation feedback (no wasted retries on connection errors).
  - Graceful fallbacks across evaluator (`eval_failed=True`), interviewer, reporter, LangGraph routing, Streamlit UI, and `prepare_book.py` CLI.
  - `scoring.summarize` excludes `eval_failed=True` items from level/overall averages so model errors never penalize a child's score.
- **Stateful Conversation Flow & UI**: LangGraph state machine (`graph.py`) and Streamlit **Book Buddy** chat interface (`app.py`).
- **Evaluation & Verification Suite (`eval/`)**: Evaluator benchmark harness (`eval/run_eval.py`), offline profile/question quality metrics (`eval/eval_pipeline.py`), and 13 LLM-free deterministic unit test suites (168 unit tests).

## Evaluator Benchmark Results (`qwen3:8b`, `votes=1`)

| Benchmark | Mode & Context | Samples | Accuracy | Cohen's κ | Quadratic Weighted κ |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline — Calibration / Dev Set (`peter_rabbit`, `test_set.csv`) | `rubric` + sentence | 44 | 0.77 | 0.60 | 0.76 |
| Legacy prompt — Calibration / Dev Set (`peter_rabbit`, `test_set.csv`, *old prompt: contained examples resembling the test set*) | `checklist` + paragraph | 44 | 0.86 | 0.77 | 0.88 |
| Current prompt (de-leaked) — Calibration / Dev Set (`peter_rabbit`, `test_set.csv`) | `checklist` + paragraph | 44 | **0.84** | **0.74** | **0.91** |
| Current prompt (de-leaked) — Calibration / Dev Set (`peter_rabbit`, `test_set.csv`) | `rubric` + paragraph | 44 | 0.80 | 0.64 | 0.81 |
| Blind Cross-Book Holdout (`alice_wonderland_faz4`, `test_set_holdout.csv`) | `checklist` + paragraph | 28 | **0.93** | **0.89** | **0.96** |
| Blind Cross-Book Holdout (`alice_wonderland_faz4`, `test_set_holdout.csv`) | `rubric` + paragraph | 28 | 0.89 | 0.82 | 0.94 |

## Project Structure

```text
MABQ/
├── .streamlit/
│   └── config.toml                # Streamlit light child-friendly theme settings
├── agents/
│   ├── analyzer.py                # Smart chunking, grounding, Map-Reduce, atomic checkpoints
│   ├── planner.py                 # Prefilter, dedup, strict review, lazy round-trip, retry
│   ├── interviewer.py             # Child-friendly questioning and safe follow-up hints
│   ├── evaluator.py               # Checklist/rubric scoring (0-2), pure dont-know short-circuit
│   └── reporter.py                # Final report generation + offline fallback report
├── assets/                        # Local mascot illustrations (owl.png, owl_thinking.png)
├── prompts/                       # 13 English prompt templates with {{placeholder}} variables
├── data/
│   ├── books/                     # Input book texts (.txt)
│   ├── profiles/                  # Generated book profiles (.json) + .checkpoints/
│   ├── questions/                 # Generated / curated question sets (.json)
│   └── sessions/                  # Saved local quiz sessions (.json, git-ignored)
├── eval/
│   ├── _test_env.py               # Shared env-isolation helpers for deterministic tests
│   ├── eval_pipeline.py           # Offline Analyzer & Planner quality metrics CLI
│   ├── run_eval.py                # Evaluator benchmark CLI (--mode, --test-set, --tag)
│   ├── test_set.csv               # Calibration / Dev Set (peter_rabbit, 44 rows)
│   ├── test_set_holdout.csv       # Blind cross-book holdout set (alice_wonderland_faz4, 28 rows)
│   ├── test_analyzer_unit.py      # Deterministic Analyzer unit tests
│   ├── test_book_upload_unit.py   # Deterministic TXT/PDF upload & preparation tests
│   ├── test_env_isolation_unit.py # Deterministic .env & subprocess isolation tests
│   ├── test_evaluator_unit.py     # Deterministic Evaluator & graph unit tests
│   ├── test_llm_hybrid_unit.py    # Deterministic hybrid Ollama/cloud LLM client tests
│   ├── test_llm_presets_unit.py   # Deterministic LLM preset resolution tests
│   ├── test_llm_speed_unit.py     # Deterministic parallel/thinking/token-cap tests
│   ├── test_planner_unit.py       # Deterministic Planner unit tests
│   ├── test_prepare_book_cli_unit.py # Deterministic prepare_book.py CLI tests
│   ├── test_resilience_unit.py    # Deterministic Resilience, scoring & holdout unit tests
│   ├── test_session_and_privacy_unit.py # Deterministic session store & privacy lock tests
│   ├── test_studio_graph_unit.py  # Deterministic LangGraph Studio wrapper tests
│   ├── test_ui_report_unit.py     # Deterministic UI theme, preview & PDF report tests
│   └── results/                   # Saved benchmark CSVs and pipeline metric JSONs
├── app.py                         # Streamlit "Book Buddy" web UI
├── book_io.py                     # TXT/PDF book text extraction and normalization
├── config.py                      # Model, presets, privacy lock, and pipeline settings
├── graph.py                       # LangGraph conversation workflow
├── langgraph.json                 # LangGraph Studio graph definition (./studio_graph.py:graph)
├── llm.py                         # Hybrid Ollama/OpenAI-compat client, retries, prompt renderer
├── pdf_report.py                  # Parent/teacher PDF report generator (fpdf2)
├── prepare_book.py                # CLI & library to analyze a book and/or generate questions
├── schemas.py                     # Pydantic data schemas
├── scoring.py                     # Deterministic score aggregation (excludes eval_failed)
├── session_store.py               # Local quiz session persistence under data/sessions/
├── studio_graph.py                # LangGraph Studio debugging entrypoint
├── ui_preview.py                  # ?preview=1 sample scenarios & saved-session previewer
├── ui_theme.py                    # Child-friendly CSS, SVG charts, mascot loader, book listing
├── verify_questions.py            # CLI to re-verify verbatim evidence (--check-only supported)
├── .env.example                   # Optional environment variable & preset template
└── requirements.txt
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- Default model pulled in Ollama:

```bash
ollama pull qwen3:8b
```

## Installation

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Prepare a Book (Profile & Questions)

Run the full offline pipeline (analyze + plan). `--slug` and `--title` are optional and derived from the book filename if omitted:

```bash
python prepare_book.py data/books/wizard_of_oz.txt
python prepare_book.py data/books/peter_rabbit.txt --title "The Tale of Peter Rabbit" --slug peter_rabbit_v2
```

Run only book analysis or only question planning from an existing profile:

```bash
python prepare_book.py data/books/alice_wonderland.txt --title "Alice's Adventures in Wonderland" --slug alice_v2 --analyze-only
python prepare_book.py --slug alice_v2 --plan-only
```

Re-verify verbatim evidence quotes without modifying the file (`--check-only`) or update verification flags in place:

```bash
python verify_questions.py peter_rabbit_faz2 --check-only
python verify_questions.py peter_rabbit_faz2
```

Evaluate offline profile and question quality metrics:

```bash
python eval/eval_pipeline.py --slug peter_rabbit_faz2
```

### 2. Run the Interactive Quiz App

```bash
streamlit run app.py
```

Select a prepared book, click **Start session**, and chat with **Book Buddy**. Completed sessions are automatically saved locally under `data/sessions/` (git-ignored) and can also be downloaded as JSON or Markdown directly from the UI. If Ollama goes offline mid-session, the app surfaces a clear warning, excludes failed evaluations from averages, and falls back to a code-computed report at the end.

#### Privacy & Local vs. Cloud Mode

- **Default (Local Ollama):** When `LLM_PROVIDER=ollama` (default) and tracing is disabled, all book text, child answers, and reports stay on your machine.
- **Cloud API & Tracing Warning:** When `LLM_PROVIDER=openai_compat` (or a cloud `LLM_PRESET` such as `ds-flash` / `nvidia1`–`nvidia3`) is active, or when LangSmith/LangChain tracing (`LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2`) is enabled, prompts and graph state—including a child's free-text answers during a live quiz—are sent to external third-party services.
- **Recommended Hybrid Setup:** Keep live quizzes local (`LLM_PRESET=` empty / `local`) with tracing disabled, and use `LLM_PREPARE_PRESET` (or `prepare_book.py --preset ...`) only for offline book preparation.
- **Safety Lock (`ALLOW_CLOUD_QUIZ`):** Defaults to `false`. `app.py` blocks starting a live quiz when a cloud provider or LangSmith/LangChain tracing is active unless you explicitly set `ALLOW_CLOUD_QUIZ=true` in your environment / `.env`.
- **LangGraph Studio Note:** `langgraph dev` (`studio_graph.py`) is a developer debugging entrypoint and **does not enforce** the `ALLOW_CLOUD_QUIZ` lock; ensure local settings and disabled tracing before testing with real child data in Studio.

### 3. Run Evaluator Benchmarks

Calibration / Dev Set (`eval/test_set.csv`):

```bash
python eval/run_eval.py --model qwen3:8b --votes 1 --slug peter_rabbit --tag regcheck
```

Blind cross-book holdout set (`eval/test_set_holdout.csv`):

```bash
python eval/run_eval.py --slug alice_wonderland_faz4 --test-set eval/test_set_holdout.csv --tag holdout_alice
```

### 4. Run Deterministic Unit Tests (No Ollama Required)

```bash
python -m unittest discover -s eval -p "test_*_unit.py"
```

### 5. Debugging with LangGraph Studio

Install the developer CLI (kept outside `requirements.txt`) and launch the local Studio server:

```bash
pip install -U "langgraph-cli[inmem]"
langgraph dev
```

In LangGraph Studio, select the `mabq` graph:
- **Start a session:** Submit `{}` (defaults to the first prepared book in `data/questions/`) or `{"book_slug": "velveteen_rabbit"}` to receive the first question in `bot_message`.
- **Continue the session:** On the same thread, submit `{"child_answer": "..."}` to step through `prepare_turn -> evaluate -> followup / next / finish`. Optional LangSmith tracing variables are documented in `.env.example`.

## Configuration

Key settings in `config.py`:

| Parameter | Default | Description |
| --- | --- | --- |
| `MODEL` | `"qwen3:8b"` | Local Ollama model name |
| `NUM_CTX` | `6144` | Context window size passed to Ollama |
| `NUM_QUESTIONS` | `9` | Target number of quiz questions (`3/2/2/2` across Bloom levels) |
| `ALLOW_CLOUD_QUIZ` | `False` | Safety lock blocking live cloud quizzes in `app.py` unless explicitly enabled |
| `SESSIONS_DIR` | `"data/sessions"` | Local directory where completed quiz sessions are saved (git-ignored) |
| `MAX_FOLLOWUPS` | `1` | Maximum follow-up hints per question |
| `EVAL_VOTES` | `1` | Evaluator runs per answer (median taken when `> 1`) |
| `OUTPUT_LANGUAGE` | `"English"` | Final narrative report language (e.g., `"Turkish"`) |
| `CHUNK_MAX_WORDS` | `550` | Target word budget per book chunk |
| `ANALYZER_MERGE_GROUP_SIZE` | `5` | Map-Reduce merge group size for long books |
| `ANALYZER_MIN_FRONTMATTER_WORDS` | `80` | Minimum words to keep pre-chapter-1 frontmatter |
| `ANALYZER_MIN_TAIL_CHUNK_WORDS` | `50` | Minimum words before merging a trailing chunk into the previous one |
| `LLM_JSON_RETRY_TEMPERATURE` | `0.25` | Minimum temperature used on JSON/schema retry attempts |
| `PLANNER_TARGET_CANDIDATES` | `28` | Target candidate pool size for medium/long books |
| `PLANNER_MAX_RETRY_ROUNDS` | `2` | Targeted retry rounds for missing Bloom levels |
| `EVAL_MODE` | `"checklist"` | Default evaluator mode (`"checklist"` or `"rubric"`) |
| `EVAL_USE_PARAGRAPH` | `True` | Use `evidence_paragraph` context (falls back to `evidence`) |
