"""Streamlit Web UI for the IPL Dataset Q&A Agent (Ollama + Offline)."""

from __future__ import annotations

import streamlit as st

from ipl_agent import EXAMPLE_QUESTIONS, IPLDatasetAgent
from ollama_client import DEFAULT_OLLAMA_URL, OllamaClient

st.set_page_config(
    page_title="IPL Dataset Q&A Agent",
    page_icon="🏏",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading IPL Dataset (194k+ deliveries)...")
def get_agent() -> IPLDatasetAgent:
    return IPLDatasetAgent()


def render_response(msg: dict) -> None:
    st.markdown(msg["answer"])
    table = msg.get("table")
    if table is not None and not table.empty:
        st.dataframe(table, use_container_width=True)
        cx, cy = msg.get("chart_x"), msg.get("chart_y")
        if cx and cy and cx in table.columns and cy in table.columns and len(table) > 1:
            chart_df = table[[cx, cy]].copy()
            chart_df[cx] = chart_df[cx].astype(str)
            st.bar_chart(chart_df.set_index(cx)[cy])
    if msg.get("sql_or_logic"):
        with st.expander("Query logic"):
            st.code(msg["sql_or_logic"], language="sql")


def main() -> None:
    agent = get_agent()

    st.title("🏏 IPL Dataset Q&A Agent")
    st.caption(
        "Local Ollama Text-to-SQL + Offline Analytics Engine over `IPL Dataset.csv`."
    )

    with st.sidebar:
        st.header("Model Settings")
        ollama_url = st.text_input("Ollama URL", value=DEFAULT_OLLAMA_URL)
        client = OllamaClient(base_url=ollama_url)
        available_models = client.list_models()
        default_model = client.pick_default_model()

        use_ollama = st.toggle(
            "Use Ollama LLM",
            value=bool(available_models),
            help="Uses local Ollama to generate SQL and summarize answers. Falls back to offline engine if unavailable.",
        )

        selected_model = None
        if use_ollama:
            if available_models:
                default_idx = (
                    available_models.index(default_model)
                    if default_model in available_models
                    else 0
                )
                selected_model = st.selectbox(
                    "Ollama Model",
                    options=available_models,
                    index=default_idx,
                )
                st.success(f"Connected to Ollama (`{selected_model}`)")
            else:
                st.warning("Ollama not reachable at this URL — using offline engine.")
                use_ollama = False
        else:
            st.info("Running in Offline Rule-Engine mode.")

        st.divider()
        st.header("Dataset Overview")
        c1, c2 = st.columns(2)
        c1.metric("Matches", f"{agent.df['match_id'].nunique():,}")
        c2.metric("Deliveries", f"{len(agent.df):,}")
        c3, c4 = st.columns(2)
        c3.metric("Seasons", f"{min(agent.seasons)}-{max(agent.seasons)}")
        c4.metric("Players", f"{len(agent.players):,}")

        st.divider()
        st.subheader("Try an Example")
        selected_example = None
        for ex in EXAMPLE_QUESTIONS:
            if st.button(ex, use_container_width=True):
                selected_example = ex

        st.divider()
        st.markdown(
            "**Custom SQL tip:** Prefix any query with `sql:` to query the "
            "`deliveries` SQLite table directly."
        )
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "answer": (
                    "Ask me anything about IPL matches, batters, bowlers, matchups, "
                    "seasons, or venues (2008–2021). You can also click an example in the sidebar!"
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["answer"])
            else:
                render_response(msg)

    prompt = st.chat_input("Ask a question about IPL Dataset.csv (or type sql: SELECT ...)")
    query = selected_example or prompt

    if query:
        st.session_state.messages.append({"role": "user", "answer": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.spinner("Thinking..."):
            if use_ollama and selected_model:
                resp = agent.ask_with_ollama(
                    query, model=selected_model, ollama_url=ollama_url
                )
            else:
                resp = agent.ask(query)

        assistant_msg = {
            "role": "assistant",
            "answer": resp.answer,
            "table": resp.table,
            "chart_x": resp.chart_x,
            "chart_y": resp.chart_y,
            "sql_or_logic": resp.sql_or_logic,
        }
        st.session_state.messages.append(assistant_msg)
        with st.chat_message("assistant"):
            render_response(assistant_msg)


if __name__ == "__main__":
    main()
