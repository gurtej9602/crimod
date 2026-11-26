# crimod — IPL Dataset Q&A Agent 🏏

An offline + local-Ollama natural-language and SQL Q&A agent for IPL cricket data (194,354 deliveries across 819 matches, 2008–2021).

## ⚡ Install in One Step

### Windows
```bat
curl -L https://raw.githubusercontent.com/gurtej9602/crimod/main/install.bat -o install.bat && install.bat
```
Or download [`install.bat`](install.bat) and double-click it.

### macOS / Linux
```bash
curl -fsSL https://raw.githubusercontent.com/gurtej9602/crimod/main/install.sh | bash
```

### Via pip
```bash
pip install "git+https://github.com/gurtej9602/crimod.git"
# Then install dependencies:
pip install pandas requests streamlit
```

---

## 📦 Download Standalone `.exe` (Windows, no Python needed)

Go to [**Releases → v1.0.0**](https://github.com/gurtej9602/crimod/releases/tag/v1.0.0) and download `crimod.exe`.

> The IPL Dataset CSV is **auto-downloaded** to `~/.crimod/` on first run if not found locally.

---

## 🚀 Usage

### CLI (interactive)
```bash
crimod
```

### CLI (single question)
```bash
crimod "Who scored the most runs in 2016?"
crimod "Top 5 bowlers by wickets overall"
crimod "Virat Kohli vs Jasprit Bumrah"
crimod "CSK vs MI head to head"
```

### CLI options
```bash
crimod --model llama3.2:1b "Best economy rate bowlers"   # specify Ollama model
crimod --offline "Most sixes in death overs"              # skip Ollama, use offline engine
crimod --csv /path/to/IPL\ Dataset.csv "..."              # custom CSV path
```

### Custom SQL
Prefix any query with `sql:` to run direct SQLite queries:
```bash
crimod "sql: SELECT striker, SUM(runs_off_bat) AS runs FROM deliveries WHERE season=2016 GROUP BY striker ORDER BY runs DESC LIMIT 5"
```

### Streamlit Web UI
```bash
# Clone the repo first:
git clone https://github.com/gurtej9602/crimod.git
cd crimod
streamlit run app.py
```

---

## 🤖 Features

| Feature | Description |
|---------|-------------|
| **Ollama Text-to-SQL** | Uses smallest local Llama model (auto-detected) to generate SQL from natural language |
| **Offline fallback** | Deterministic Pandas/SQLite engine — works with zero API keys |
| **Auto CSV download** | IPL Dataset fetched automatically on first run |
| **SQL passthrough** | Prefix with `sql:` for raw read-only SQLite queries |
| **Streamlit UI** | Chat UI with auto-generated bar charts and interactive tables |

---

## 📋 Requirements

- Python 3.9+
- `pip install pandas requests streamlit`
- [Ollama](https://ollama.com/download) *(optional, for AI-powered answers)*
  - After installing: `ollama pull llama3.2:1b`

---

## 🏗️ Build your own `.exe`

```bash
git clone https://github.com/gurtej9602/crimod.git
cd crimod
pip install pyinstaller
# Place IPL Dataset.csv in the project folder first
pyinstaller --onefile --name crimod --add-data "IPL Dataset.csv;." --noconfirm cli.py
# Output: dist/crimod.exe
```

---

## 🧪 Run Tests

```bash
python -m unittest test_agent.py -v
```

---

## 📂 Project Structure

```
crimod/
├── ipl_agent.py        # Core Q&A engine (Pandas + SQLite + Ollama Text-to-SQL)
├── ollama_client.py    # Local Ollama REST API client
├── cli.py              # CLI entry point (crimod command)
├── app.py              # Streamlit Web UI
├── test_agent.py       # 13 unit + integration tests
├── requirements.txt    # Python dependencies
├── install.bat         # Windows one-click installer
└── install.sh          # macOS/Linux one-line installer
```

---

## 📊 Dataset Columns

| Column | Description |
|--------|-------------|
| `match_id`, `season`, `start_date` | Match metadata |
| `venue`, `innings`, `over`, `ball` | Match position |
| `batting_team`, `bowling_team` | Teams |
| `striker`, `non_striker`, `bowler` | Players |
| `runs_off_bat`, `extras`, `run` | Runs |
| `wides`, `noballs`, `byes`, `legbyes` | Extras breakdown |
| `wicket_type`, `player_dismissed` | Dismissal info |
| `is_legal_ball`, `is_bowler_wicket` | Computed helpers |

---

MIT License · Built with ❤️ for cricket fans
