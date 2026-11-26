"""IPL Dataset Q&A Agent.

Loads `IPL Dataset.csv` into an indexed Pandas DataFrame and an in-memory
SQLite database (`deliveries` table) to answer natural-language cricket
questions and read-only SQL queries. Optionally uses a local Ollama LLM for
Text-to-SQL generation and answer summarization.

If the CSV is not found locally, it is automatically downloaded from the
GitHub Release asset URL.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests as _requests

from ollama_client import DEFAULT_OLLAMA_URL, OllamaClient

# When running as a PyInstaller bundle, data is in sys._MEIPASS
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "IPL Dataset.csv")

# GitHub Release asset URL for auto-download when CSV is missing
_CSV_DOWNLOAD_URL = (
    "https://github.com/gurtej9602/crimod/releases/download/v1.0.0/IPL.Dataset.csv"
)


def _ensure_csv(csv_path: str) -> str:
    """Return csv_path if it exists; otherwise download it from GitHub Releases."""
    if os.path.isfile(csv_path):
        return csv_path

    # Fallback: look next to the script / cwd
    local_candidates = [
        os.path.join(os.getcwd(), "IPL Dataset.csv"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "IPL Dataset.csv"),
    ]
    for candidate in local_candidates:
        if os.path.isfile(candidate):
            return candidate

    # Auto-download from GitHub Releases
    dest = os.path.join(os.path.expanduser("~"), ".crimod", "IPL Dataset.csv")
    if os.path.isfile(dest):
        return dest

    print(f"IPL Dataset not found locally. Downloading from GitHub Releases...")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        with _requests.get(_CSV_DOWNLOAD_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            downloaded = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r  Downloading... {pct}%", end="", flush=True)
        print(f"\n  Saved to: {dest}")
        return dest
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not find or download IPL Dataset.csv.\n"
            f"Download error: {exc}\n"
            f"Please manually place 'IPL Dataset.csv' in:\n  {os.path.dirname(dest)}\n"
            f"or the current directory, and re-run."
        ) from exc

# Dismissals credited to the bowler
BOWLER_WICKET_TYPES = frozenset(
    {"caught", "bowled", "lbw", "stumped", "caught and bowled", "hit wicket"}
)

TEAM_ALIASES: dict[str, list[str]] = {
    "csk": ["Chennai Super Kings"],
    "chennai": ["Chennai Super Kings"],
    "mi": ["Mumbai Indians"],
    "mumbai": ["Mumbai Indians"],
    "rcb": ["Royal Challengers Bangalore"],
    "bangalore": ["Royal Challengers Bangalore"],
    "bengaluru": ["Royal Challengers Bangalore"],
    "kkr": ["Kolkata Knight Riders"],
    "kolkata": ["Kolkata Knight Riders"],
    "srh": ["Sunrisers Hyderabad"],
    "hyderabad": ["Sunrisers Hyderabad", "Deccan Chargers"],
    "deccan": ["Deccan Chargers"],
    "rr": ["Rajasthan Royals"],
    "rajasthan": ["Rajasthan Royals"],
    "dc": ["Delhi Capitals", "Delhi Daredevils"],
    "dd": ["Delhi Daredevils"],
    "delhi": ["Delhi Capitals", "Delhi Daredevils"],
    "pbks": ["Kings XI Punjab", "Punjab Kings"],
    "kxip": ["Kings XI Punjab"],
    "punjab": ["Kings XI Punjab", "Punjab Kings"],
    "gl": ["Gujarat Lions"],
    "gujarat": ["Gujarat Lions"],
    "rps": ["Rising Pune Supergiant", "Rising Pune Supergiants"],
    "pune": ["Pune Warriors", "Rising Pune Supergiant", "Rising Pune Supergiants"],
    "ktk": ["Kochi Tuskers Kerala"],
    "kochi": ["Kochi Tuskers Kerala"],
}

PLAYER_ALIASES: dict[str, str] = {
    "virat": "V Kohli",
    "virat kohli": "V Kohli",
    "kohli": "V Kohli",
    "vk": "V Kohli",
    "rohit": "RG Sharma",
    "rohit sharma": "RG Sharma",
    "dhoni": "MS Dhoni",
    "ms dhoni": "MS Dhoni",
    "msd": "MS Dhoni",
    "raina": "SK Raina",
    "suresh raina": "SK Raina",
    "abd": "AB de Villiers",
    "ab de villiers": "AB de Villiers",
    "de villiers": "AB de Villiers",
    "gayle": "CH Gayle",
    "chris gayle": "CH Gayle",
    "warner": "DA Warner",
    "david warner": "DA Warner",
    "dhawan": "S Dhawan",
    "shikhar dhawan": "S Dhawan",
    "sachin": "SR Tendulkar",
    "tendulkar": "SR Tendulkar",
    "sehwag": "V Sehwag",
    "gambhir": "G Gambhir",
    "bumrah": "JJ Bumrah",
    "jasprit bumrah": "JJ Bumrah",
    "malinga": "SL Malinga",
    "lasith malinga": "SL Malinga",
    "narine": "SP Narine",
    "sunil narine": "SP Narine",
    "russell": "AD Russell",
    "andre russell": "AD Russell",
    "rashid": "Rashid Khan",
    "rashid khan": "Rashid Khan",
    "chahal": "YS Chahal",
    "yuzvendra chahal": "YS Chahal",
    "bhuvneshwar": "B Kumar",
    "bhuvi": "B Kumar",
    "ashwin": "R Ashwin",
    "ravi ashwin": "R Ashwin",
    "jadeja": "RA Jadeja",
    "ravindra jadeja": "RA Jadeja",
    "hardik": "HH Pandya",
    "hardik pandya": "HH Pandya",
    "pollard": "KA Pollard",
    "kieron pollard": "KA Pollard",
    "kl rahul": "KL Rahul",
    "rahul": "KL Rahul",
    "pant": "RR Pant",
    "rishabh pant": "RR Pant",
    "bravo": "DJ Bravo",
    "dj bravo": "DJ Bravo",
    "watson": "SR Watson",
    "shane watson": "SR Watson",
    "mccullum": "BB McCullum",
    "brendon mccullum": "BB McCullum",
    "buttler": "JC Buttler",
    "jos buttler": "JC Buttler",
    "samson": "SV Samson",
    "sanju samson": "SV Samson",
    "iyer": "SS Iyer",
    "shreyas iyer": "SS Iyer",
    "gill": "Shubman Gill",
    "shubman gill": "Shubman Gill",
    "surya": "SA Yadav",
    "suryakumar": "SA Yadav",
    "suryakumar yadav": "SA Yadav",
    "sky": "SA Yadav",
    "maxwell": "GJ Maxwell",
    "glenn maxwell": "GJ Maxwell",
    "rabada": "K Rabada",
    "kagiso rabada": "K Rabada",
    "steyn": "DW Steyn",
    "dale steyn": "DW Steyn",
    "zaheer": "Z Khan",
    "zaheer khan": "Z Khan",
    "harbhajan": "Harbhajan Singh",
    "bhajji": "Harbhajan Singh",
    "amit mishra": "A Mishra",
    "mishra": "A Mishra",
    "chawla": "PP Chawla",
    "piyush chawla": "PP Chawla",
    "uthappa": "RV Uthappa",
    "robin uthappa": "RV Uthappa",
    "karthik": "KD Karthik",
    "dinesh karthik": "KD Karthik",
    "dk": "KD Karthik",
    "rayudu": "AT Rayudu",
    "ambati rayudu": "AT Rayudu",
}

EXAMPLE_QUESTIONS: list[str] = [
    "Who scored the most runs overall?",
    "Top 10 run scorers in 2016",
    "Who took the most wickets overall?",
    "Most sixes in IPL",
    "V Kohli vs JJ Bumrah",
    "MS Dhoni batting stats",
    "JJ Bumrah bowling stats",
    "Highest team totals",
    "Top 5 highest individual scores",
    "Best economy rate bowlers (min 500 balls)",
    "Season 2019 summary",
    "M.Chinnaswamy Stadium stats",
    "Death overs top run scorers",
    "CSK vs MI head to head",
]


@dataclass
class AgentResponse:
    """Structured response returned by the IPL Q&A agent."""

    answer: str
    table: pd.DataFrame | None = None
    chart_x: str | None = None
    chart_y: str | None = None
    sql_or_logic: str = ""
    matched_entities: dict[str, Any] = field(default_factory=dict)


class IPLDatasetAgent:
    """Offline natural-language and SQL query agent for `IPL Dataset.csv`."""

    def __init__(self, csv_path: str = DEFAULT_CSV_PATH) -> None:
        csv_path = _ensure_csv(csv_path)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset not found at: {csv_path}")
        self.csv_path = csv_path
        self.df = self._load_and_clean(csv_path)
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.df.to_sql("deliveries", self.conn, index=False, if_exists="replace")

        self.seasons: list[int] = sorted(
            int(s) for s in self.df["season"].dropna().unique()
        )
        self.teams: list[str] = sorted(
            set(self.df["batting_team"].dropna().unique())
            | set(self.df["bowling_team"].dropna().unique())
        )
        self.venues: list[str] = sorted(self.df["venue"].dropna().unique())
        self.players: list[str] = sorted(
            set(self.df["striker"].dropna().unique())
            | set(self.df["bowler"].dropna().unique())
            | set(self.df["non_striker"].dropna().unique())
        )
        self._player_lookup = {p.lower(): p for p in self.players}

    @staticmethod
    def _load_and_clean(csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        for col in ("wicket_type", "player_dismissed"):
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .replace({"": None, "nan": None, "None": None})
                )
        for col in ("wides", "noballs", "byes", "legbyes"):
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)
        df["is_legal_ball"] = (df["wides"] == 0) & (df["noballs"] == 0)
        df["is_bowler_wicket"] = df["wicket_type"].isin(BOWLER_WICKET_TYPES)
        return df

    # ------------------------------------------------------------------
    # Entity extraction helpers
    # ------------------------------------------------------------------
    def _extract_seasons(self, q_lower: str) -> list[int]:
        years = [int(y) for y in re.findall(r"\b(20\d{2})\b", q_lower)]
        return [y for y in years if y in self.seasons]

    def _extract_top_n(self, q_lower: str, default: int = 10) -> int:
        m = re.search(r"\btop\s+(\d+)\b", q_lower)
        if m:
            return max(1, min(int(m.group(1)), 50))
        m2 = re.search(r"\bbest\s+(\d+)\b", q_lower)
        if m2:
            return max(1, min(int(m2.group(1)), 50))
        return default

    def _extract_min_balls(self, q_lower: str, default: int = 300) -> int:
        m = re.search(r"\bmin(?:imum)?\s+(\d+)\s+balls?\b", q_lower)
        if m:
            return max(1, int(m.group(1)))
        m2 = re.search(r"\b(\d+)\+\s+balls?\b", q_lower)
        if m2:
            return max(1, int(m2.group(1)))
        return default

    def _extract_phase(self, q_lower: str) -> tuple[str, tuple[int, int]] | None:
        if "powerplay" in q_lower or "power play" in q_lower:
            return ("Powerplay (overs 1-6)", (0, 5))
        if "middle over" in q_lower:
            return ("Middle overs (7-15)", (6, 14))
        if "death over" in q_lower or "slog over" in q_lower:
            return ("Death overs (16-20)", (15, 19))
        return None

    def _extract_teams(self, q_lower: str) -> list[str]:
        found: list[str] = []
        # Full team name matches
        for team in self.teams:
            if team.lower() in q_lower and team not in found:
                found.append(team)
        # Alias matches
        for alias, mapped_teams in TEAM_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                for t in mapped_teams:
                    if t in self.teams and t not in found:
                        found.append(t)
        return found

    def _extract_venue(self, q_lower: str) -> str | None:
        # Exact or substring match on venue name
        for venue in sorted(self.venues, key=len, reverse=True):
            v_low = venue.lower()
            if v_low in q_lower:
                return venue
        # Partial significant word match (at least 5 chars, ignoring generic words)
        ignore = {"stadium", "cricket", "ground", "international", "association", "sports"}
        for venue in self.venues:
            tokens = [
                t
                for t in re.split(r"[\s.,-]+", venue.lower())
                if len(t) >= 5 and t not in ignore
            ]
            for tok in tokens:
                if re.search(rf"\b{re.escape(tok)}\b", q_lower):
                    return venue
        return None

    def _extract_players(self, q_lower: str) -> list[str]:
        found: list[str] = []
        # 1. Exact full player name match (longest first)
        for p in sorted(self.players, key=len, reverse=True):
            if len(p) >= 4 and re.search(rf"\b{re.escape(p.lower())}\b", q_lower):
                if p not in found:
                    found.append(p)

        # 2. Alias dictionary match (longest alias first)
        for alias in sorted(PLAYER_ALIASES.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                canonical = PLAYER_ALIASES[alias]
                if canonical in self._player_lookup.values() and canonical not in found:
                    found.append(canonical)

        # 3. Last-name fallback if still fewer than 2 players
        if not found:
            words = [w for w in re.findall(r"[a-z]{4,}", q_lower)]
            stop = {
                "runs", "wickets", "sixes", "fours", "balls", "overs", "match",
                "matches", "season", "seasons", "team", "teams", "venue", "stadium",
                "most", "highest", "lowest", "best", "worst", "average", "strike",
                "rate", "economy", "batting", "bowling", "stats", "score", "scores",
                "total", "totals", "against", "versus", "between", "overall",
                "summary", "player", "players", "death", "middle", "powerplay",
                "century", "centuries", "fifty", "fifties", "head", "what", "when",
                "where", "which", "many", "list", "show", "give", "tell", "about",
            }
            candidates = [w for w in words if w not in stop]
            for w in candidates:
                matches = [
                    p
                    for p in self.players
                    if p.lower().split()[-1] == w
                ]
                if len(matches) == 1 and matches[0] not in found:
                    found.append(matches[0])
        return found

    def _apply_common_filters(
        self,
        df: pd.DataFrame,
        seasons: list[int],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
    ) -> tuple[pd.DataFrame, list[str]]:
        notes: list[str] = []
        filtered = df
        if seasons:
            filtered = filtered[filtered["season"].isin(seasons)]
            notes.append(f"Seasons: {', '.join(map(str, seasons))}")
        if venue:
            filtered = filtered[filtered["venue"] == venue]
            notes.append(f"Venue: {venue}")
        if phase:
            label, (start_over, end_over) = phase
            filtered = filtered[
                (filtered["over"] >= start_over) & (filtered["over"] <= end_over)
            ]
            notes.append(f"Phase: {label}")
        return filtered, notes

    # ------------------------------------------------------------------
    # Public query entry point
    # ------------------------------------------------------------------
    def ask(self, question: str) -> AgentResponse:
        q = question.strip()
        if not q:
            return AgentResponse(
                answer="Please enter a question about the IPL dataset.",
                sql_or_logic="Empty query",
            )

        # Direct SQL mode
        if q.lower().startswith("sql:"):
            return self._run_sql(q[4:].strip())

        q_lower = q.lower()
        seasons = self._extract_seasons(q_lower)
        top_n = self._extract_top_n(q_lower, default=10)
        teams = self._extract_teams(q_lower)
        venue = self._extract_venue(q_lower)
        phase = self._extract_phase(q_lower)
        players = self._extract_players(q_lower)

        entities = {
            "seasons": seasons,
            "teams": teams,
            "venue": venue,
            "phase": phase[0] if phase else None,
            "players": players,
            "top_n": top_n,
        }

        # 1. Dataset overview / schema
        if any(
            kw in q_lower
            for kw in ("overview", "describe dataset", "columns", "schema", "how many rows", "how many matches")
        ) and not players and not teams and not venue:
            return self._dataset_overview(seasons)

        # 2. Player vs Player head-to-head
        if len(players) >= 2 and any(
            kw in q_lower for kw in ("vs", "versus", "against", "head to head", "h2h")
        ):
            return self._batter_vs_bowler(players[0], players[1], seasons, venue, phase, entities)

        # 3. Team vs Team head-to-head
        if len(teams) >= 2 and any(
            kw in q_lower for kw in ("vs", "versus", "against", "head to head", "h2h")
        ):
            return self._team_vs_team(teams[0], teams[1], seasons, venue, entities)

        # 4. Single player stats
        if len(players) == 1 and not any(
            kw in q_lower for kw in ("most runs", "top run", "top wicket", "most wickets", "leaderboard")
        ):
            is_bowl = any(kw in q_lower for kw in ("bowl", "wicket", "economy", "overs"))
            is_bat = any(kw in q_lower for kw in ("bat", "run", "six", "four", "strike rate", "score", "50", "100"))
            if is_bowl and not is_bat:
                return self._player_bowling_stats(players[0], seasons, teams, venue, phase, entities)
            return self._player_batting_stats(players[0], seasons, teams, venue, phase, entities)

        # 5. Season summary
        if len(seasons) == 1 and any(
            kw in q_lower for kw in ("summary", "overview", "report", "season")
        ) and not any(kw in q_lower for kw in ("most", "top", "best", "highest", "lowest")):
            return self._season_summary(seasons[0], entities)

        # 6. Venue summary
        if venue and any(
            kw in q_lower for kw in ("stats", "summary", "overview", "average", "matches")
        ) and not any(kw in q_lower for kw in ("most runs", "top ", "most wickets", "sixes")):
            return self._venue_summary(venue, seasons, entities)

        # 7. Highest individual scores
        if any(
            kw in q_lower
            for kw in ("individual score", "highest score", "best score", "centuries", "hundreds")
        ):
            return self._highest_individual_scores(seasons, teams, venue, top_n, entities)

        # 8. Highest / lowest team totals
        if any(
            kw in q_lower
            for kw in ("team total", "highest total", "lowest total", "highest team", "lowest team")
        ):
            ascending = "lowest" in q_lower
            return self._team_totals(seasons, teams, venue, top_n, ascending, entities)

        # 9. Sixes / Fours leaderboard
        if any(kw in q_lower for kw in ("sixes", "6s", "six", "fours", "4s", "boundaries")):
            boundary_runs = 4 if ("four" in q_lower or "4s" in q_lower) and "six" not in q_lower else 6
            return self._boundary_leaders(boundary_runs, seasons, teams, venue, phase, top_n, entities)

        # 10. Economy rate leaderboard
        if "economy" in q_lower:
            min_balls = self._extract_min_balls(q_lower, default=300)
            return self._best_economy(seasons, teams, venue, phase, top_n, min_balls, entities)

        # 11. Strike rate leaderboard
        if "strike rate" in q_lower:
            min_balls = self._extract_min_balls(q_lower, default=300)
            return self._best_strike_rate(seasons, teams, venue, phase, top_n, min_balls, entities)

        # 12. Wickets leaderboard
        if any(kw in q_lower for kw in ("wicket", "wickets", "purple cap", "top bowler", "best bowler")):
            return self._top_wickets(seasons, teams, venue, phase, top_n, entities)

        # 13. Runs leaderboard
        if any(kw in q_lower for kw in ("run", "runs", "orange cap", "top scorer", "top batter", "top batsman", "batsman")):
            return self._top_runs(seasons, teams, venue, phase, top_n, entities)

        # 14. Team list / matches
        if "teams" in q_lower or "all team" in q_lower:
            return self._team_summary_table(seasons, entities)

        # 15. Venues list
        if "venues" in q_lower or "stadiums" in q_lower:
            return self._venue_summary_table(seasons, top_n, entities)

        # Fallback help
        return AgentResponse(
            answer=(
                "I couldn't map that question to a built-in query pattern.\n\n"
                "Try asking about:\n"
                "- **Batting**: `Who scored the most runs in 2016?`, `Most sixes in death overs`, `V Kohli batting stats`, `Top 5 highest individual scores`\n"
                "- **Bowling**: `Who took the most wickets overall?`, `Best economy rate bowlers (min 500 balls)`, `JJ Bumrah bowling stats`\n"
                "- **Matchups**: `V Kohli vs JJ Bumrah`, `CSK vs MI head to head`\n"
                "- **Teams & Venues**: `Highest team totals`, `Season 2019 summary`, `M.Chinnaswamy Stadium stats`\n"
                "- **Custom SQL**: Prefix with `sql:` e.g. `sql: SELECT striker, SUM(runs_off_bat) AS runs FROM deliveries GROUP BY striker ORDER BY runs DESC LIMIT 5`"
            ),
            sql_or_logic="No matching intent",
            matched_entities=entities,
        )

    # ------------------------------------------------------------------
    # Query implementations
    # ------------------------------------------------------------------
    def _run_sql(self, sql_query: str) -> AgentResponse:
        if not sql_query.lower().lstrip().startswith(("select", "with", "pragma")):
            return AgentResponse(
                answer="Only read-only `SELECT` / `WITH` / `PRAGMA` SQL queries are allowed.",
                sql_or_logic=sql_query,
            )
        try:
            res = pd.read_sql_query(sql_query, self.conn)
            return AgentResponse(
                answer=f"SQL query returned **{len(res):,}** row(s).",
                table=res,
                sql_or_logic=sql_query,
            )
        except Exception as exc:
            return AgentResponse(
                answer=f"SQL error: `{exc}`",
                sql_or_logic=sql_query,
            )

    def _dataset_overview(self, seasons: list[int]) -> AgentResponse:
        df = self.df[self.df["season"].isin(seasons)] if seasons else self.df
        summary = (
            f"**IPL Dataset Overview**\n"
            f"- **Deliveries (rows)**: {len(df):,}\n"
            f"- **Matches**: {df['match_id'].nunique():,}\n"
            f"- **Seasons**: {min(self.seasons)} – {max(self.seasons)} ({len(self.seasons)} seasons)\n"
            f"- **Teams**: {len(self.teams)}\n"
            f"- **Venues**: {len(self.venues)}\n"
            f"- **Players**: {len(self.players):,}\n"
            f"- **Total Runs Scored**: {int(df['run'].sum()):,}\n"
            f"- **Total Wickets**: {int(df['wicket_type'].notna().sum()):,}"
        )
        schema_df = pd.DataFrame(
            {"column": self.df.columns, "dtype": [str(t) for t in self.df.dtypes]}
        )
        return AgentResponse(
            answer=summary,
            table=schema_df,
            sql_or_logic="Dataset summary & column schema from `deliveries`",
        )

    def _top_runs(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        top_n: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Batting team: {', '.join(teams)}")

        grouped = (
            df.groupby("striker", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                runs=("runs_off_bat", "sum"),
                balls=("is_legal_ball", "sum"),
                fours=("runs_off_bat", lambda s: int((s == 4).sum())),
                sixes=("runs_off_bat", lambda s: int((s == 6).sum())),
            )
            .sort_values(["runs", "balls"], ascending=[False, True])
            .head(top_n)
        )
        grouped["strike_rate"] = (
            (grouped["runs"] / grouped["balls"].replace(0, pd.NA)) * 100
        ).round(2)
        grouped = grouped.reset_index(drop=True)

        if grouped.empty:
            return AgentResponse("No batting records found for those filters.", matched_entities=entities)

        leader = grouped.iloc[0]
        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"Top run scorer{filter_str}: **{leader['striker']}** with "
            f"**{int(leader['runs']):,} runs** in {int(leader['matches'])} matches "
            f"(SR: {leader['strike_rate']})."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="striker",
            chart_y="runs",
            sql_or_logic=f"Pandas groupby('striker') sorted by runs DESC{filter_str}",
            matched_entities=entities,
        )

    def _top_wickets(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        top_n: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["bowling_team"].isin(teams)]
            notes.append(f"Bowling team: {', '.join(teams)}")

        grouped = (
            df.groupby("bowler", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                wickets=("is_bowler_wicket", "sum"),
                legal_balls=("is_legal_ball", "sum"),
                runs_conceded=("run", "sum"),
            )
            .sort_values(["wickets", "runs_conceded"], ascending=[False, True])
            .head(top_n)
        )
        grouped["wickets"] = grouped["wickets"].astype(int)
        grouped["economy"] = (
            grouped["runs_conceded"] / (grouped["legal_balls"].replace(0, pd.NA) / 6.0)
        ).round(2)
        grouped = grouped.reset_index(drop=True)

        if grouped.empty:
            return AgentResponse("No bowling records found for those filters.", matched_entities=entities)

        leader = grouped.iloc[0]
        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"Top wicket taker{filter_str}: **{leader['bowler']}** with "
            f"**{int(leader['wickets']):,} wickets** in {int(leader['matches'])} matches "
            f"(Econ: {leader['economy']})."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="bowler",
            chart_y="wickets",
            sql_or_logic=f"Pandas groupby('bowler') counting bowler wickets {sorted(BOWLER_WICKET_TYPES)}{filter_str}",
            matched_entities=entities,
        )

    def _boundary_leaders(
        self,
        boundary_runs: int,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        top_n: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        label = "sixes" if boundary_runs == 6 else "fours"
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Batting team: {', '.join(teams)}")

        bdf = df[df["runs_off_bat"] == boundary_runs]
        grouped = (
            bdf.groupby("striker", as_index=False)
            .agg(**{label: ("runs_off_bat", "count"), "matches": ("match_id", "nunique")})
            .sort_values(label, ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        if grouped.empty:
            return AgentResponse(f"No {label} found for those filters.", matched_entities=entities)

        leader = grouped.iloc[0]
        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"Most {label}{filter_str}: **{leader['striker']}** with "
            f"**{int(leader[label]):,} {label}**."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="striker",
            chart_y=label,
            sql_or_logic=f"Filter runs_off_bat == {boundary_runs}, groupby('striker'){filter_str}",
            matched_entities=entities,
        )

    def _best_economy(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        top_n: int,
        min_balls: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["bowling_team"].isin(teams)]
            notes.append(f"Bowling team: {', '.join(teams)}")

        grouped = df.groupby("bowler", as_index=False).agg(
            matches=("match_id", "nunique"),
            legal_balls=("is_legal_ball", "sum"),
            runs_conceded=("run", "sum"),
            wickets=("is_bowler_wicket", "sum"),
        )
        grouped = grouped[grouped["legal_balls"] >= min_balls].copy()
        grouped["economy"] = (
            grouped["runs_conceded"] / (grouped["legal_balls"] / 6.0)
        ).round(2)
        grouped = grouped.sort_values("economy", ascending=True).head(top_n).reset_index(drop=True)

        if grouped.empty:
            return AgentResponse(
                f"No bowlers found with at least {min_balls} legal balls for those filters.",
                matched_entities=entities,
            )

        leader = grouped.iloc[0]
        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"Best economy rate (min {min_balls} balls){filter_str}: **{leader['bowler']}** "
            f"at **{leader['economy']}** ({int(leader['legal_balls'])} balls, {int(leader['wickets'])} wickets)."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="bowler",
            chart_y="economy",
            sql_or_logic=f"Bowler economy with legal_balls >= {min_balls}{filter_str}",
            matched_entities=entities,
        )

    def _best_strike_rate(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        top_n: int,
        min_balls: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Batting team: {', '.join(teams)}")

        grouped = df.groupby("striker", as_index=False).agg(
            matches=("match_id", "nunique"),
            runs=("runs_off_bat", "sum"),
            balls=("is_legal_ball", "sum"),
            sixes=("runs_off_bat", lambda s: int((s == 6).sum())),
        )
        grouped = grouped[grouped["balls"] >= min_balls].copy()
        grouped["strike_rate"] = ((grouped["runs"] / grouped["balls"]) * 100).round(2)
        grouped = grouped.sort_values("strike_rate", ascending=False).head(top_n).reset_index(drop=True)

        if grouped.empty:
            return AgentResponse(
                f"No batters found with at least {min_balls} balls for those filters.",
                matched_entities=entities,
            )

        leader = grouped.iloc[0]
        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"Highest strike rate (min {min_balls} balls){filter_str}: **{leader['striker']}** "
            f"at **{leader['strike_rate']}** ({int(leader['runs']):,} runs in {int(leader['balls']):,} balls)."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="striker",
            chart_y="strike_rate",
            sql_or_logic=f"Batter strike rate with balls >= {min_balls}{filter_str}",
            matched_entities=entities,
        )

    def _highest_individual_scores(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        top_n: int,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, None)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Batting team: {', '.join(teams)}")

        grouped = (
            df.groupby(["match_id", "season", "striker", "batting_team", "bowling_team", "venue"], as_index=False)
            .agg(
                runs=("runs_off_bat", "sum"),
                balls=("is_legal_ball", "sum"),
                fours=("runs_off_bat", lambda s: int((s == 4).sum())),
                sixes=("runs_off_bat", lambda s: int((s == 6).sum())),
            )
            .sort_values(["runs", "balls"], ascending=[False, True])
            .head(top_n)
            .reset_index(drop=True)
        )
        if grouped.empty:
            return AgentResponse("No innings found for those filters.", matched_entities=entities)

        top = grouped.iloc[0]
        answer = (
            f"Highest individual score: **{top['striker']}** scored **{int(top['runs'])}** "
            f"off {int(top['balls'])} balls for {top['batting_team']} vs {top['bowling_team']} ({int(top['season'])})."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="striker",
            chart_y="runs",
            sql_or_logic="Group by (match_id, striker), sum(runs_off_bat) DESC",
            matched_entities=entities,
        )

    def _team_totals(
        self,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        top_n: int,
        ascending: bool,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, None)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Batting team: {', '.join(teams)}")

        grouped = (
            df.groupby(["match_id", "season", "innings", "batting_team", "bowling_team", "venue"], as_index=False)
            .agg(
                total_runs=("run", "sum"),
                wickets=("wicket_type", lambda s: int(s.notna().sum())),
                balls=("is_legal_ball", "sum"),
            )
        )
        if ascending:
            # Exclude rain-shortened / incomplete 1st/2nd innings under 10 overs unless requested
            grouped = grouped[grouped["innings"].isin([1, 2])]
        grouped = grouped.sort_values("total_runs", ascending=ascending).head(top_n).reset_index(drop=True)
        if grouped.empty:
            return AgentResponse("No team innings found for those filters.", matched_entities=entities)

        top = grouped.iloc[0]
        kind = "Lowest" if ascending else "Highest"
        answer = (
            f"{kind} team total: **{top['batting_team']}** scored **{int(top['total_runs'])}/{int(top['wickets'])}** "
            f"vs {top['bowling_team']} in {int(top['season'])} at {top['venue']}."
        )
        return AgentResponse(
            answer=answer,
            table=grouped,
            chart_x="batting_team",
            chart_y="total_runs",
            sql_or_logic=f"Group by (match_id, innings, batting_team), order by total_runs {'ASC' if ascending else 'DESC'}",
            matched_entities=entities,
        )

    def _player_batting_stats(
        self,
        player: str,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["bowling_team"].isin(teams)]
            notes.append(f"Against: {', '.join(teams)}")

        pdf = df[df["striker"] == player]
        if pdf.empty:
            return AgentResponse(f"No batting records found for **{player}**.", matched_entities=entities)

        matches = int(pdf["match_id"].nunique())
        runs = int(pdf["runs_off_bat"].sum())
        balls = int(pdf["is_legal_ball"].sum())
        fours = int((pdf["runs_off_bat"] == 4).sum())
        sixes = int((pdf["runs_off_bat"] == 6).sum())
        outs = int((df["player_dismissed"] == player).sum())
        avg = round(runs / outs, 2) if outs > 0 else float("inf")
        sr = round((runs / balls) * 100, 2) if balls > 0 else 0.0

        per_match = pdf.groupby("match_id")["runs_off_bat"].sum()
        hs = int(per_match.max())
        fifties = int(((per_match >= 50) & (per_match < 100)).sum())
        hundreds = int((per_match >= 100).sum())

        season_df = (
            pdf.groupby("season", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                runs=("runs_off_bat", "sum"),
                balls=("is_legal_ball", "sum"),
                fours=("runs_off_bat", lambda s: int((s == 4).sum())),
                sixes=("runs_off_bat", lambda s: int((s == 6).sum())),
            )
            .sort_values("season")
        )
        season_df["strike_rate"] = ((season_df["runs"] / season_df["balls"].replace(0, pd.NA)) * 100).round(2)

        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"**{player} — Batting Summary{filter_str}**\n"
            f"- **Matches**: {matches} | **Runs**: {runs:,} | **Balls**: {balls:,}\n"
            f"- **Average**: {avg} | **Strike Rate**: {sr} | **Highest Score**: {hs}\n"
            f"- **4s / 6s**: {fours:,} / {sixes:,} | **50s / 100s**: {fifties} / {hundreds}"
        )
        return AgentResponse(
            answer=answer,
            table=season_df,
            chart_x="season",
            chart_y="runs",
            sql_or_logic=f"Batting aggregation for striker == '{player}'{filter_str}",
            matched_entities=entities,
        )

    def _player_bowling_stats(
        self,
        player: str,
        seasons: list[int],
        teams: list[str],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        if teams:
            df = df[df["batting_team"].isin(teams)]
            notes.append(f"Against: {', '.join(teams)}")

        pdf = df[df["bowler"] == player]
        if pdf.empty:
            return AgentResponse(f"No bowling records found for **{player}**.", matched_entities=entities)

        matches = int(pdf["match_id"].nunique())
        balls = int(pdf["is_legal_ball"].sum())
        overs = f"{balls // 6}.{balls % 6}"
        runs_conceded = int(pdf["run"].sum())
        wickets = int(pdf["is_bowler_wicket"].sum())
        econ = round(runs_conceded / (balls / 6.0), 2) if balls > 0 else 0.0
        avg = round(runs_conceded / wickets, 2) if wickets > 0 else None

        season_df = (
            pdf.groupby("season", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                wickets=("is_bowler_wicket", "sum"),
                legal_balls=("is_legal_ball", "sum"),
                runs_conceded=("run", "sum"),
            )
            .sort_values("season")
        )
        season_df["wickets"] = season_df["wickets"].astype(int)
        season_df["economy"] = (
            season_df["runs_conceded"] / (season_df["legal_balls"].replace(0, pd.NA) / 6.0)
        ).round(2)

        filter_str = f" ({'; '.join(notes)})" if notes else ""
        answer = (
            f"**{player} — Bowling Summary{filter_str}**\n"
            f"- **Matches**: {matches} | **Overs**: {overs} ({balls:,} balls)\n"
            f"- **Wickets**: {wickets} | **Runs Conceded**: {runs_conceded:,}\n"
            f"- **Economy**: {econ} | **Average**: {avg if avg is not None else 'N/A'}"
        )
        return AgentResponse(
            answer=answer,
            table=season_df,
            chart_x="season",
            chart_y="wickets",
            sql_or_logic=f"Bowling aggregation for bowler == '{player}'{filter_str}",
            matched_entities=entities,
        )

    def _batter_vs_bowler(
        self,
        p1: str,
        p2: str,
        seasons: list[int],
        venue: str | None,
        phase: tuple[str, tuple[int, int]] | None,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, phase)
        # Check both directions and pick the one with more deliveries (or show both)
        d1 = df[(df["striker"] == p1) & (df["bowler"] == p2)]
        d2 = df[(df["striker"] == p2) & (df["bowler"] == p1)]
        if len(d2) > len(d1):
            batter, bowler, sub = p2, p1, d2
        else:
            batter, bowler, sub = p1, p2, d1

        if sub.empty:
            return AgentResponse(
                f"No head-to-head deliveries found between **{p1}** and **{p2}**.",
                matched_entities=entities,
            )

        runs = int(sub["runs_off_bat"].sum())
        balls = int(sub["is_legal_ball"].sum())
        dismissals = int((sub["is_bowler_wicket"] & (sub["player_dismissed"] == batter)).sum())
        fours = int((sub["runs_off_bat"] == 4).sum())
        sixes = int((sub["runs_off_bat"] == 6).sum())
        dots = int(((sub["run"] == 0) & sub["is_legal_ball"]).sum())
        sr = round((runs / balls) * 100, 2) if balls > 0 else 0.0

        summary_df = pd.DataFrame(
            [
                {
                    "batter": batter,
                    "bowler": bowler,
                    "balls": balls,
                    "runs": runs,
                    "dismissals": dismissals,
                    "strike_rate": sr,
                    "fours": fours,
                    "sixes": sixes,
                    "dots": dots,
                }
            ]
        )
        answer = (
            f"**{batter} vs {bowler}**\n"
            f"- **Runs**: {runs} off {balls} balls (SR: {sr})\n"
            f"- **Dismissals**: {dismissals} | **4s / 6s**: {fours} / {sixes} | **Dot balls**: {dots}"
        )
        return AgentResponse(
            answer=answer,
            table=summary_df,
            sql_or_logic=f"Head-to-head: striker == '{batter}' AND bowler == '{bowler}'",
            matched_entities=entities,
        )

    def _team_vs_team(
        self,
        t1: str,
        t2: str,
        seasons: list[int],
        venue: str | None,
        entities: dict[str, Any],
    ) -> AgentResponse:
        df, notes = self._apply_common_filters(self.df, seasons, venue, None)
        sub = df[
            ((df["batting_team"] == t1) & (df["bowling_team"] == t2))
            | ((df["batting_team"] == t2) & (df["bowling_team"] == t1))
        ]
        if sub.empty:
            return AgentResponse(f"No matches found between **{t1}** and **{t2}**.", matched_entities=entities)

        innings_scores = (
            sub[sub["innings"].isin([1, 2])]
            .groupby(["match_id", "season", "innings", "batting_team"], as_index=False)["run"]
            .sum()
        )
        piv = innings_scores.pivot(index=["match_id", "season"], columns="innings", values="run").dropna()
        team_map = (
            innings_scores.pivot(index=["match_id", "season"], columns="innings", values="batting_team")
        )

        wins = {t1: 0, t2: 0, "Tie": 0}
        for idx, row in piv.iterrows():
            s1, s2 = row[1], row[2]
            bt1, bt2 = team_map.loc[idx, 1], team_map.loc[idx, 2]
            if s1 > s2:
                wins[bt1] = wins.get(bt1, 0) + 1
            elif s2 > s1:
                wins[bt2] = wins.get(bt2, 0) + 1
            else:
                wins["Tie"] += 1

        res_df = pd.DataFrame(
            [
                {"team": t1, "wins": wins.get(t1, 0)},
                {"team": t2, "wins": wins.get(t2, 0)},
                {"team": "Ties / Super Over", "wins": wins.get("Tie", 0)},
            ]
        )
        total_matches = int(sub["match_id"].nunique())
        answer = (
            f"**{t1} vs {t2}** ({total_matches} matches)\n"
            f"- **{t1}**: {wins.get(t1, 0)} wins\n"
            f"- **{t2}**: {wins.get(t2, 0)} wins\n"
            f"- **Ties**: {wins.get('Tie', 0)}"
        )
        return AgentResponse(
            answer=answer,
            table=res_df,
            chart_x="team",
            chart_y="wins",
            sql_or_logic=f"Innings 1 vs Innings 2 score comparison for {t1} vs {t2}",
            matched_entities=entities,
        )

    def _season_summary(self, season: int, entities: dict[str, Any]) -> AgentResponse:
        sdf = self.df[self.df["season"] == season]
        matches = int(sdf["match_id"].nunique())
        total_runs = int(sdf["run"].sum())
        total_sixes = int((sdf["runs_off_bat"] == 6).sum())
        top_bat = sdf.groupby("striker")["runs_off_bat"].sum().sort_values(ascending=False)
        top_bowl = sdf.groupby("bowler")["is_bowler_wicket"].sum().sort_values(ascending=False)

        orange = f"{top_bat.index[0]} ({int(top_bat.iloc[0])} runs)" if not top_bat.empty else "N/A"
        purple = f"{top_bowl.index[0]} ({int(top_bowl.iloc[0])} wickets)" if not top_bowl.empty else "N/A"

        top_5_bat = top_bat.head(5).reset_index()
        top_5_bat.columns = ["striker", "runs"]

        answer = (
            f"**IPL Season {season} Summary**\n"
            f"- **Matches**: {matches} | **Total Runs**: {total_runs:,} | **Sixes**: {total_sixes:,}\n"
            f"- **Top Run Scorer (Orange Cap)**: {orange}\n"
            f"- **Top Wicket Taker (Purple Cap)**: {purple}"
        )
        return AgentResponse(
            answer=answer,
            table=top_5_bat,
            chart_x="striker",
            chart_y="runs",
            sql_or_logic=f"Season {season} aggregate metrics + top 5 run scorers",
            matched_entities=entities,
        )

    def _venue_summary(
        self, venue: str, seasons: list[int], entities: dict[str, Any]
    ) -> AgentResponse:
        vdf = self.df[self.df["venue"] == venue]
        if seasons:
            vdf = vdf[vdf["season"].isin(seasons)]
        if vdf.empty:
            return AgentResponse(f"No data found for venue **{venue}**.", matched_entities=entities)

        matches = int(vdf["match_id"].nunique())
        inn1 = vdf[vdf["innings"] == 1].groupby("match_id")["run"].sum()
        inn2 = vdf[vdf["innings"] == 2].groupby("match_id")["run"].sum()
        avg_1st = round(float(inn1.mean()), 1) if not inn1.empty else 0.0
        avg_2nd = round(float(inn2.mean()), 1) if not inn2.empty else 0.0
        highest = int(vdf.groupby(["match_id", "innings"])["run"].sum().max())

        top_bat = vdf.groupby("striker", as_index=False)["runs_off_bat"].sum().sort_values("runs_off_bat", ascending=False).head(5)
        top_bat.columns = ["striker", "runs"]

        answer = (
            f"**{venue} — Venue Summary**\n"
            f"- **Matches**: {matches} | **Highest Innings Total**: {highest}\n"
            f"- **Avg 1st Innings Score**: {avg_1st} | **Avg 2nd Innings Score**: {avg_2nd}"
        )
        return AgentResponse(
            answer=answer,
            table=top_bat,
            chart_x="striker",
            chart_y="runs",
            sql_or_logic=f"Venue stats for '{venue}'",
            matched_entities=entities,
        )

    def _team_summary_table(self, seasons: list[int], entities: dict[str, Any]) -> AgentResponse:
        df = self.df[self.df["season"].isin(seasons)] if seasons else self.df
        tbl = (
            df.groupby("batting_team", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                total_runs=("run", "sum"),
                sixes=("runs_off_bat", lambda s: int((s == 6).sum())),
            )
            .sort_values("matches", ascending=False)
            .reset_index(drop=True)
        )
        return AgentResponse(
            answer=f"Found **{len(tbl)}** teams in the dataset.",
            table=tbl,
            chart_x="batting_team",
            chart_y="matches",
            sql_or_logic="Group by batting_team",
            matched_entities=entities,
        )

    def _venue_summary_table(
        self, seasons: list[int], top_n: int, entities: dict[str, Any]
    ) -> AgentResponse:
        df = self.df[self.df["season"].isin(seasons)] if seasons else self.df
        tbl = (
            df.groupby("venue", as_index=False)
            .agg(
                matches=("match_id", "nunique"),
                total_runs=("run", "sum"),
            )
            .sort_values("matches", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        return AgentResponse(
            answer=f"Top {len(tbl)} venues by matches hosted.",
            table=tbl,
            chart_x="venue",
            chart_y="matches",
            sql_or_logic="Group by venue",
            matched_entities=entities,
        )

    # ------------------------------------------------------------------
    # Ollama Text-to-SQL + Summarization
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_sql_from_llm(text: str) -> str | None:
        # Try fenced ```sql ... ``` or ``` ... ``` blocks first
        m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
        candidate = m.group(1).strip() if m else text.strip()
        # Locate first SELECT / WITH statement
        m2 = re.search(r"\b(SELECT|WITH)\b.*", candidate, flags=re.IGNORECASE | re.DOTALL)
        if not m2:
            return None
        sql = m2.group(0).strip()
        # Keep only up to the first semicolon if present
        if ";" in sql:
            sql = sql.split(";", 1)[0].strip()
        return sql

    @staticmethod
    def _infer_chart_axes(df: pd.DataFrame) -> tuple[str | None, str | None]:
        if df is None or len(df) < 2 or len(df.columns) < 2:
            return None, None
        str_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "string"]
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if str_cols and num_cols:
            return str_cols[0], num_cols[0]
        if len(num_cols) >= 2:
            return num_cols[0], num_cols[1]
        return None, None

    def _build_ollama_sql_prompt(self, question: str, entities: dict[str, Any]) -> list[dict[str, str]]:
        hints: list[str] = []
        if entities.get("players"):
            hints.append(f"Exact player names in dataset: {entities['players']}")
        if entities.get("teams"):
            hints.append(f"Exact team names in dataset: {entities['teams']}")
        if entities.get("seasons"):
            hints.append(f"Seasons mentioned: {entities['seasons']}")
        if entities.get("venue"):
            hints.append(f"Exact venue name in dataset: {entities['venue']!r}")
        hint_block = "\n".join(hints) if hints else "None"

        system_prompt = (
            "You are a SQLite expert for an IPL cricket ball-by-ball table named `deliveries`.\n"
            "Output ONLY a single valid SQLite SELECT query. Do not include explanations.\n\n"
            "Table `deliveries` columns:\n"
            "- match_id (INT), season (INT, 2008-2021), start_date (TEXT), venue (TEXT), innings (INT)\n"
            "- ball (REAL), over (INT, 0-19), batting_team (TEXT), bowling_team (TEXT)\n"
            "- striker (TEXT, batter), non_striker (TEXT), bowler (TEXT)\n"
            "- runs_off_bat (INT), extras (INT), wides (INT), noballs (INT), byes (INT), legbyes (INT)\n"
            "- run (INT, total runs on ball = runs_off_bat + extras)\n"
            "- wicket_type (TEXT or NULL), player_dismissed (TEXT or NULL)\n"
            "- is_legal_ball (INT: 1 if legal delivery, 0 if wide/noball)\n"
            "- is_bowler_wicket (INT: 1 if wicket credited to bowler, 0 otherwise)\n\n"
            "Examples:\n"
            "Q: Top 5 run scorers in 2016\n"
            "SQL: SELECT striker, SUM(runs_off_bat) AS runs, SUM(is_legal_ball) AS balls "
            "FROM deliveries WHERE season = 2016 GROUP BY striker ORDER BY runs DESC LIMIT 5\n\n"
            "Q: Who took the most wickets overall?\n"
            "SQL: SELECT bowler, SUM(is_bowler_wicket) AS wickets FROM deliveries "
            "GROUP BY bowler ORDER BY wickets DESC LIMIT 10\n\n"
            "Q: V Kohli vs JJ Bumrah\n"
            "SQL: SELECT striker, bowler, SUM(runs_off_bat) AS runs, SUM(is_legal_ball) AS balls, "
            "SUM(CASE WHEN is_bowler_wicket = 1 AND player_dismissed = 'V Kohli' THEN 1 ELSE 0 END) AS dismissals "
            "FROM deliveries WHERE striker = 'V Kohli' AND bowler = 'JJ Bumrah'\n"
        )
        user_prompt = f"Question: {question}\nEntity hints:\n{hint_block}\nSQL:"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def ask_with_ollama(
        self,
        question: str,
        model: str | None = None,
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ) -> AgentResponse:
        """Answer a question using a local Ollama model (Text-to-SQL + summary),
        falling back to the deterministic offline engine if Ollama fails."""
        q = question.strip()
        if not q:
            return AgentResponse(answer="Please enter a question about the IPL dataset.")
        if q.lower().startswith("sql:"):
            return self._run_sql(q[4:].strip())

        client = OllamaClient(base_url=ollama_url)
        chosen_model = model or client.pick_default_model()
        if not chosen_model:
            fallback = self.ask(q)
            fallback.sql_or_logic = f"[Ollama unavailable -> offline engine] {fallback.sql_or_logic}"
            return fallback

        q_lower = q.lower()
        entities = {
            "seasons": self._extract_seasons(q_lower),
            "teams": self._extract_teams(q_lower),
            "venue": self._extract_venue(q_lower),
            "players": self._extract_players(q_lower),
        }

        messages = self._build_ollama_sql_prompt(q, entities)
        sql_query: str | None = None
        result_df: pd.DataFrame | None = None
        last_error: str | None = None

        for attempt in range(2):
            try:
                raw_reply = client.chat(model=chosen_model, messages=messages, temperature=0.0)
                sql_query = self._extract_sql_from_llm(raw_reply)
                if not sql_query:
                    last_error = "Model did not return a SELECT query."
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append(
                        {"role": "user", "content": "Return ONLY a valid SQLite SELECT query."}
                    )
                    continue

                if not sql_query.lower().lstrip().startswith(("select", "with")):
                    last_error = "Only read-only SELECT queries are permitted."
                    break

                result_df = pd.read_sql_query(sql_query, self.conn)
                last_error = None
                break
            except Exception as exc:
                last_error = str(exc)
                messages.append({"role": "assistant", "content": sql_query or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": f"That SQLite query failed with error: {last_error}\nFix it and output ONLY the corrected SELECT query.",
                    }
                )

        if result_df is None or last_error is not None:
            fallback = self.ask(q)
            fallback.sql_or_logic = (
                f"[Ollama ({chosen_model}) SQL fallback: {last_error}] -> {fallback.sql_or_logic}"
            )
            return fallback

        # Summarize the SQL result using Ollama
        preview = result_df.head(15).to_string(index=False) if not result_df.empty else "(no rows)"
        try:
            summary_prompt = [
                {
                    "role": "system",
                    "content": "You are a concise cricket data analyst. Answer the user's question in 1-3 clear sentences using ONLY the provided SQL result. Do not invent numbers.",
                },
                {
                    "role": "user",
                    "content": f"Question: {q}\n\nSQL Result ({len(result_df)} rows):\n{preview}",
                },
            ]
            answer = client.chat(model=chosen_model, messages=summary_prompt, temperature=0.1)
            if not answer:
                answer = f"Query returned {len(result_df):,} row(s)."
        except Exception:
            answer = f"Query returned {len(result_df):,} row(s)."

        cx, cy = self._infer_chart_axes(result_df)
        return AgentResponse(
            answer=answer,
            table=result_df,
            chart_x=cx,
            chart_y=cy,
            sql_or_logic=f"[{chosen_model}] {sql_query}",
            matched_entities=entities,
        )
