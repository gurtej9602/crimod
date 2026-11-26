"""Tests for the offline IPL Dataset Q&A Agent."""

import subprocess
import sys
import unittest
from unittest.mock import patch

from ipl_agent import IPLDatasetAgent
from ollama_client import OllamaClient


class TestIPLDatasetAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = IPLDatasetAgent()

    def test_dataset_cleaning(self) -> None:
        # Ensure blank whitespace wicket_type values are normalized to None
        self.assertNotIn(" ", self.agent.df["wicket_type"].dropna().unique())
        self.assertEqual(self.agent.df["match_id"].nunique(), 819)

    def test_top_runs_overall_and_season(self) -> None:
        r1 = self.agent.ask("Who scored the most runs overall?")
        self.assertIsNotNone(r1.table)
        self.assertIn("V Kohli", r1.answer)

        r2 = self.agent.ask("Top 5 run scorers in 2016")
        self.assertIsNotNone(r2.table)
        self.assertEqual(len(r2.table), 5)
        self.assertIn("V Kohli", r2.answer)

    def test_top_wickets(self) -> None:
        r = self.agent.ask("Who took the most wickets overall?")
        self.assertIsNotNone(r.table)
        self.assertIn("SL Malinga", r.answer)

    def test_player_batting_and_bowling_stats(self) -> None:
        bat = self.agent.ask("MS Dhoni batting stats")
        self.assertIn("MS Dhoni", bat.answer)
        self.assertIsNotNone(bat.table)

        bowl = self.agent.ask("JJ Bumrah bowling stats")
        self.assertIn("JJ Bumrah", bowl.answer)
        self.assertIsNotNone(bowl.table)

    def test_batter_vs_bowler(self) -> None:
        r = self.agent.ask("Virat Kohli vs Jasprit Bumrah")
        self.assertIn("V Kohli vs JJ Bumrah", r.answer)
        self.assertIsNotNone(r.table)
        self.assertEqual(len(r.table), 1)

    def test_team_vs_team(self) -> None:
        r = self.agent.ask("CSK vs MI head to head")
        self.assertIn("Chennai Super Kings vs Mumbai Indians", r.answer)
        self.assertIsNotNone(r.table)

    def test_boundaries_and_phases(self) -> None:
        r_six = self.agent.ask("Most sixes in death overs")
        self.assertIsNotNone(r_six.table)
        self.assertIn("sixes", r_six.answer.lower())

    def test_highest_scores_and_team_totals(self) -> None:
        r_ind = self.agent.ask("Top 5 highest individual scores")
        self.assertEqual(len(r_ind.table), 5)
        self.assertIn("CH Gayle", r_ind.answer)

        r_team = self.agent.ask("Highest team totals")
        self.assertIsNotNone(r_team.table)
        self.assertIn("263", r_team.answer)

    def test_season_and_venue_summary(self) -> None:
        r_season = self.agent.ask("Season 2019 summary")
        self.assertIn("IPL Season 2019 Summary", r_season.answer)

        r_venue = self.agent.ask("M.Chinnaswamy Stadium stats")
        self.assertIn("M.Chinnaswamy Stadium", r_venue.answer)

    def test_sql_mode_and_read_only_guard(self) -> None:
        r_ok = self.agent.ask(
            "sql: SELECT season, COUNT(DISTINCT match_id) AS matches FROM deliveries GROUP BY season ORDER BY season"
        )
        self.assertIsNotNone(r_ok.table)
        self.assertEqual(len(r_ok.table), 14)

        r_block = self.agent.ask("sql: DROP TABLE deliveries")
        self.assertIn("Only read-only", r_block.answer)

    def test_cli_single_shot(self) -> None:
        proc = subprocess.run(
            [sys.executable, "cli.py", "--offline", "Who scored the most runs in 2016?"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("V Kohli", proc.stdout)

    def test_ollama_sql_extraction_and_mocked_flow(self) -> None:
        sql = IPLDatasetAgent._extract_sql_from_llm(
            "```sql\nSELECT striker, SUM(runs_off_bat) AS runs FROM deliveries GROUP BY striker LIMIT 3;\n```"
        )
        self.assertEqual(
            sql,
            "SELECT striker, SUM(runs_off_bat) AS runs FROM deliveries GROUP BY striker LIMIT 3",
        )

        with patch.object(OllamaClient, "pick_default_model", return_value="llama3.2:1b"), patch.object(
            OllamaClient,
            "chat",
            side_effect=[
                "SELECT striker, SUM(runs_off_bat) AS runs FROM deliveries WHERE season = 2016 GROUP BY striker ORDER BY runs DESC LIMIT 3",
                "V Kohli topped the 2016 run charts with 973 runs.",
            ],
        ):
            resp = self.agent.ask_with_ollama("Top 3 run scorers in 2016", model="llama3.2:1b")
            self.assertIn("V Kohli", resp.answer)
            self.assertEqual(len(resp.table), 3)
            self.assertIn("[llama3.2:1b]", resp.sql_or_logic)

    def test_ollama_unreachable_falls_back_gracefully(self) -> None:
        resp = self.agent.ask_with_ollama(
            "Who scored the most runs in 2016?",
            ollama_url="http://127.0.0.1:59999",
        )
        self.assertIn("V Kohli", resp.answer)
        self.assertIn("offline engine", resp.sql_or_logic)


if __name__ == "__main__":
    unittest.main()
