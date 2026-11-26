# crimod — IPL Dataset Q&A Agent

An offline + local-Ollama natural-language and SQL Q&A agent for `IPL Dataset.csv` (194,354 deliveries across 819 IPL matches, 2008–2021), with both a CLI (`crimod`) and a Streamlit Web UI.

## Features
- **Local Ollama Text-to-SQL**: Automatically uses the smallest installed Llama model (e.g. `llama3.2:1b` or `neolinschen/llama-coding:1b`) to convert questions into SQLite queries and summarize results, with 1-retry SQL self-correction.
- **Offline Rule-Based Fallback**: Works with zero API keys or LLMs using a deterministic Pandas/SQLite query engine.
- **Direct SQL Mode**: Prefix any question with `sql:` to run read-only `SELECT` queries against the `deliveries` table.
- **CLI & Streamlit Web UI**: Interactive terminal REPL, single-shot CLI, and a Streamlit dashboard with auto-generated charts.

## Quick Start

```bash
pip install -r requirements.txt
```

### Run CLI
```bash
python cli.py
python cli.py "Top 5 run scorers in 2016"
python cli.py --offline "Who took the most wickets overall?"
```

### Run Streamlit Web UI
```bash
streamlit run app.py
```

### Build Standalone `crimod.exe`
```bash
pyinstaller --onefile --name crimod --add-data "IPL Dataset.csv;." --noconfirm cli.py
```

### Run Tests
```bash
python -m unittest test_agent.py -v
```
