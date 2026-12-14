# MABQ — Multi-Agent Book Quiz

**MABQ** (Multi-Agent Book Quiz) is a local, multi-agent reading comprehension assessment system for children. Powered by **LangGraph**, **Streamlit**, **Pydantic**, and local LLMs via **Ollama**, it analyzes books, generates evidence-backed comprehension questions, conducts an interactive quiz with adaptive follow-up hints, evaluates responses on a 0–2 rubric, and produces a structured reading comprehension report.

## Features

- **Offline Book Preparation Pipeline**: Extracts chapter-level and global book profiles and generates multi-level questions (`recall`, `comprehension`, `inference`, `theme_emotion`) with verbatim text evidence verification.
- **Multi-Agent Architecture**:
  - **Analyzer** (`agents/analyzer.py`): Builds a structured book profile from raw `.txt` files.
  - **Planner** (`agents/planner.py`): Generates, reviews, and selects balanced, evidence-grounded quiz questions.
  - **Interviewer** (`agents/interviewer.py`): Asks questions in a child-friendly tone and offers supportive follow-up hints when needed.
  - **Evaluator** (`agents/evaluator.py`): Scores answers (`0`, `1`, `2`) against the question rubric and evidence, with optional multi-vote median scoring.
  - **Reporter** (`agents/reporter.py`): Generates a parent/teacher-friendly summary report backed by deterministic code-computed scores (`scoring.py`).
- **Stateful Conversation Flow**: Managed via a LangGraph state machine (`graph.py`) that routes between evaluation, adaptive follow-ups, next questions, and final reporting.
- **Interactive UI**: Chat-based **Book Buddy** interface built with Streamlit (`app.py`).
- **Evaluation Harness**: Benchmark evaluator agreement against human-labeled answers (`eval/run_eval.py`) using accuracy, Cohen's kappa, quadratic weighted kappa, and confusion matrices.

## Project Structure

```text
MABQ/
├── agents/
│   ├── analyzer.py       # Book text analysis and profile generation
│   ├── planner.py        # Question generation, review, and evidence verification
│   ├── interviewer.py    # Child-friendly questioning and follow-up hints
│   ├── evaluator.py      # Rubric-based answer scoring (0-2)
│   └── reporter.py       # Final comprehension report generation
├── prompts/              # Prompt templates with {{placeholder}} variables
├── data/
│   ├── books/            # Input book texts (.txt)
│   ├── profiles/         # Generated book profiles (.json)
│   └── questions/        # Generated / curated question sets (.json)
├── eval/
│   ├── run_eval.py       # Evaluator benchmark script
│   ├── test_set.csv      # Human-labeled test answers
│   └── results/          # Evaluation output CSVs
├── app.py                # Streamlit "Book Buddy" web UI
├── config.py             # Model, context window, and quiz configuration
├── graph.py              # LangGraph conversation workflow
├── llm.py                # Local Ollama wrapper and prompt renderer
├── prepare_book.py       # CLI to analyze a book and generate questions
├── schemas.py            # Pydantic data schemas
├── scoring.py            # Deterministic score aggregation and reading signals
├── verify_questions.py   # CLI to re-verify verbatim evidence in book text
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

Generate a book profile and candidate quiz questions from a `.txt` book file:

```bash
python prepare_book.py data/books/peter_rabbit.txt --title "The Tale of Peter Rabbit" --slug peter_rabbit
```

After manually reviewing or editing `data/questions/<slug>.json`, you can re-verify that all question evidence quotes exist verbatim in the book text:

```bash
python verify_questions.py peter_rabbit
```

### 2. Run the Interactive Quiz App

Launch the Streamlit interface:

```bash
streamlit run app.py
```

Select a prepared book, click **Start session**, and chat with **Book Buddy**. At the end of the session, the app displays the narrative report along with code-computed level scores and the raw evaluation log.

### 3. Run the Evaluator Benchmark

Evaluate the `Evaluator` agent against `eval/test_set.csv`:

```bash
python eval/run_eval.py --model qwen3:8b --votes 1 --slug peter_rabbit
```

Results are printed to the console and saved under `eval/results/`.

## Configuration

Key settings can be adjusted in `config.py`:

| Parameter | Default | Description |
| --- | --- | --- |
| `MODEL` | `"qwen3:8b"` | Local Ollama model name |
| `NUM_CTX` | `6144` | Context window size passed to Ollama |
| `NUM_QUESTIONS` | `8` | Target number of quiz questions |
| `MAX_FOLLOWUPS` | `1` | Maximum follow-up hints per question |
| `EVAL_VOTES` | `1` | Number of evaluator runs per answer (median score taken) |
| `OUTPUT_LANGUAGE` | `"English"` | Language of the generated final report (e.g., `"Turkish"`) |
| `CANDIDATES_PER_CHUNK` | `5` | Number of candidate questions generated per book chunk |
