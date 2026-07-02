from __future__ import annotations

import csv
import json
from collections import Counter
from io import StringIO
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_recruiter import RankingEngine
from ai_recruiter.data_loader import read_docx_text
from ai_recruiter.preprocessing.ontology import title_family

try:
    import altair as alt
    import pandas as pd
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Patrick+Hand&family=Poppins:wght@600;700;800&display=swap');

        :root {
            --bg: #F8F6EF;
            --card: #FFFCEB;
            --ink: #111111;
            --border: #1A1A1A;
            --primary: #FFD84D;
            --success: #98D8AA;
            --warning: #FFB347;
            --danger: #FF8A8A;
            --shadow: 0 8px 0 rgba(26, 26, 26, 0.96);
            --soft-shadow: 0 4px 0 rgba(26, 26, 26, 0.85);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(255, 216, 77, 0.22), transparent 22%),
                radial-gradient(circle at right 20%, rgba(255, 179, 71, 0.12), transparent 18%),
                linear-gradient(180deg, #FBF8F1 0%, var(--bg) 100%);
            color: var(--ink);
            font-family: "Inter", sans-serif;
        }

        .stApp [data-testid="stAppViewContainer"] {
            background: transparent;
        }

        .stApp [data-testid="stHeader"] {
            background: rgba(248, 246, 239, 0.85);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }

        h1, h2, h3, h4, .stMarkdown strong {
            color: var(--ink);
        }

        h1, h2, h3 {
            font-family: "Poppins", sans-serif !important;
            letter-spacing: -0.03em;
        }

        p, label, .stCaption, .stText, .stMarkdown, .stMetricLabel {
            font-family: "Inter", sans-serif !important;
        }

        .sketch-shell {
            position: relative;
            padding: 1.4rem 1.6rem 1.3rem;
            margin-bottom: 1.5rem;
            background: linear-gradient(180deg, #FFFDF3 0%, #FFF7CF 100%);
            border: 4px solid var(--border);
            border-radius: 20px;
            box-shadow: var(--shadow);
            transform: rotate(-0.35deg);
            overflow: hidden;
        }

        .sketch-shell::before,
        .sketch-shell::after {
            content: "";
            position: absolute;
            inset: 8px;
            border: 2px dashed rgba(26, 26, 26, 0.25);
            border-radius: 16px;
            pointer-events: none;
        }

        .sketch-shell::after {
            inset: auto 18px 10px auto;
            width: 120px;
            height: 16px;
            border: 0;
            background: rgba(255, 216, 77, 0.45);
            transform: rotate(-2deg);
            border-radius: 999px;
        }

        .sketch-kicker {
            display: inline-block;
            margin-bottom: 0.65rem;
            padding: 0.2rem 0.7rem;
            background: var(--primary);
            border: 3px solid var(--border);
            border-radius: 999px;
            font-family: "Patrick Hand", cursive !important;
            font-size: 1rem;
            letter-spacing: 0.04em;
        }

        .sketch-title {
            margin: 0;
            font-size: clamp(2rem, 4vw, 3.4rem);
            line-height: 0.98;
        }

        .sketch-subtitle {
            margin: 0.7rem 0 0;
            max-width: 780px;
            font-size: 1.02rem;
            line-height: 1.6;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFCEB 0%, #FFF7DA 100%);
            border-right: 4px solid var(--border);
        }

        section[data-testid="stSidebar"] > div {
            padding-top: 1rem;
        }

        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] label {
            font-family: "Patrick Hand", cursive !important;
        }

        [data-testid="stSidebar"] .stButton > button,
        .stButton > button {
            background: var(--card);
            color: var(--ink);
            border: 4px solid var(--border);
            border-radius: 16px;
            box-shadow: var(--soft-shadow);
            font-family: "Poppins", sans-serif !important;
            font-size: 1rem;
            font-weight: 700;
            padding: 0.75rem 1.1rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
        }

        .stButton > button[kind="primary"],
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: var(--primary);
        }

        .stButton > button:hover,
        [data-testid="stSidebar"] .stButton > button:hover {
            transform: translateY(-5px) rotate(-1deg);
            box-shadow: 0 11px 0 rgba(26, 26, 26, 0.96);
            background: #FFE57E;
        }

        .stButton > button:active {
            transform: translateY(1px);
            box-shadow: 0 3px 0 rgba(26, 26, 26, 0.96);
        }

        [data-testid="stTabs"] {
            gap: 0.8rem;
        }

        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.85rem;
            border-bottom: 0;
            flex-wrap: wrap;
        }

        [data-testid="stTabs"] [role="tab"] {
            height: auto;
            padding: 0.6rem 1rem;
            border: 3px solid var(--border);
            border-radius: 16px;
            background: var(--card);
            box-shadow: var(--soft-shadow);
            font-family: "Patrick Hand", cursive !important;
            font-size: 1.05rem;
            transition: transform 0.18s ease, background 0.18s ease;
        }

        [data-testid="stTabs"] [aria-selected="true"] {
            background: var(--primary);
            transform: translateY(-2px) rotate(-0.8deg);
        }

        [data-testid="stMetric"] {
            background: var(--card);
            border: 4px solid var(--border);
            border-radius: 18px;
            box-shadow: var(--soft-shadow);
            padding: 0.9rem 1rem;
            transform: rotate(-0.5deg);
        }

        [data-testid="stMetricValue"] {
            font-family: "Poppins", sans-serif !important;
            font-size: 2rem;
        }

        .stTextInput input,
        .stTextArea textarea,
        .stSelectbox [data-baseweb="select"] > div,
        .stNumberInput input {
            background: #FFFDF4 !important;
            border: 3px solid var(--border) !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 0 rgba(26, 26, 26, 0.88);
            font-size: 1rem !important;
        }

        [data-baseweb="slider"] > div > div {
            background: var(--primary) !important;
        }

        [data-testid="stDataFrame"] {
            border: 4px solid var(--border);
            border-radius: 20px;
            overflow: hidden;
            box-shadow: var(--shadow);
            background: var(--card);
        }

        [data-testid="stDataFrame"] [role="grid"] {
            background: var(--card);
        }

        [data-testid="stDataFrame"] div {
            font-family: "Inter", sans-serif !important;
        }

        [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"] > [data-testid="stContainer"] {
            border-radius: 18px;
        }

        [data-testid="stAlert"] {
            border: 3px solid var(--border);
            border-radius: 16px;
            box-shadow: var(--soft-shadow);
        }

        [data-testid="stAlert"][kind="info"] {
            background: #FFF9D6;
        }

        [data-testid="stAlert"][kind="success"] {
            background: #EAF8E7;
        }

        [data-testid="stSpinner"] {
            background: linear-gradient(90deg, rgba(255,216,77,0.2), rgba(255,255,255,0.65), rgba(255,216,77,0.2));
            background-size: 200% 100%;
            animation: shimmer 1.8s linear infinite;
            border-radius: 16px;
            padding: 0.4rem 0.6rem;
        }

        [data-testid="stJson"] {
            border: 3px solid var(--border);
            border-radius: 16px;
            box-shadow: var(--soft-shadow);
            overflow: hidden;
        }

        [data-testid="stMarkdownContainer"] ul {
            padding-left: 1.1rem;
        }

        .element-container:has([data-testid="stContainer"]) [data-testid="stContainer"] {
            border: 4px solid var(--border);
            border-radius: 18px;
            background: var(--card);
            box-shadow: var(--soft-shadow);
            padding: 0.2rem 0.95rem 0.95rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .element-container:has([data-testid="stContainer"]) [data-testid="stContainer"]:hover {
            transform: translateY(-4px) rotate(0.45deg);
            box-shadow: 0 10px 0 rgba(26, 26, 26, 0.96);
        }

        .element-container:has([data-testid="stContainer"]):nth-of-type(odd) [data-testid="stContainer"] {
            transform: rotate(-0.35deg);
        }

        .element-container:has([data-testid="stContainer"]):nth-of-type(even) [data-testid="stContainer"] {
            transform: rotate(0.3deg);
        }

        .js-plotly-plot, .vega-embed {
            border: 4px solid var(--border);
            border-radius: 18px;
            background: var(--card);
            box-shadow: var(--soft-shadow);
            padding: 0.35rem;
        }

        @keyframes shimmer {
            0% { background-position: 200% 0; }
            100% { background-position: -200% 0; }
        }

        @media (max-width: 900px) {
            .block-container {
                padding-top: 1.25rem;
            }

            .sketch-shell {
                padding: 1.1rem 1.1rem 1rem;
                transform: none;
            }

            [data-testid="stMetric"] {
                transform: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_engine() -> RankingEngine:
    if "engine" not in st.session_state:
        st.session_state["engine"] = RankingEngine()
    return st.session_state["engine"]


def _ai_title_share(results: list[dict[str, object]]) -> float:
    if not results:
        return 0.0
    ai_like = sum(1 for row in results if title_family(str(row.get("current_title", ""))) == "ai_engineer")
    return (ai_like / len(results)) * 100


def _load_dataset(engine: RankingEngine, dataset_path: Path, label: str) -> None:
    with st.spinner(f"Loading {label}..."):
        count = engine.load_dataset(dataset_path)
    st.session_state["dataset_label"] = label
    st.sidebar.success(f"Loaded {count} candidates from {label}")


def _ranking_csv(results: list[dict[str, object]]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["candidate_id", "rank", "score", "reasoning"])
    writer.writeheader()
    for row in results:
        writer.writerow(
            {
                "candidate_id": row["candidate_id"],
                "rank": row["rank"],
                "score": f"{float(row['fit_score']) / 100:.6f}",
                "reasoning": row["reasoning"],
            }
        )
    return buffer.getvalue()


def main() -> None:
    if st is None:  # pragma: no cover
        raise RuntimeError("Streamlit is not installed. Install requirements.txt to run the dashboard.")

    st.set_page_config(page_title="AI Recruiter", layout="wide")
    inject_theme()
    st.markdown(
        """
        <section class="sketch-shell">
            <div class="sketch-kicker">Recruiter Lab</div>
            <h1 class="sketch-title">AI Recruiter Candidate Ranking Engine</h1>
            <p class="sketch-subtitle">
                A premium sketchboard for shortlist generation, candidate exploration, and explainable recruiter decisions.
                Every workflow stays exactly the same, but the experience feels like a polished hand-drawn product review wall.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    engine = get_engine()

    default_jd = read_docx_text("India_runs_data_and_ai_challenge/job_description.docx")
    st.sidebar.header("Controls")
    top_k = st.sidebar.slider("Top K", min_value=5, max_value=100, value=20, step=5)
    pool_size = st.sidebar.slider("Retriever Pool", min_value=100, max_value=2000, value=750, step=50)
    if st.sidebar.button("Load Default Dataset", type="primary") and not engine.dataset_loaded:
        _load_dataset(engine, ROOT / "India_runs_data_and_ai_challenge/candidates.jsonl", "full challenge dataset")
    if st.sidebar.button("Load Sample Dataset"):
        _load_dataset(engine, ROOT / "India_runs_data_and_ai_challenge/sample_candidates.json", "sample dataset")
    st.sidebar.caption(
        f"Dataset loaded: {'yes' if engine.dataset_loaded else 'no'} | Candidates indexed: {len(engine.repository.candidates)}"
    )
    st.sidebar.caption(f"Active dataset: {st.session_state.get('dataset_label', 'not loaded')}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Dataset Upload", "Candidate Explorer", "Job Input", "Ranking Results", "Explainability Dashboard"]
    )

    with tab1:
        st.subheader("Dataset Upload")
        st.write("This PoC reads the bundled Redrob dataset by default. API upload endpoints can swap in new corpora.")
        st.metric("Indexed candidates", len(engine.repository.candidates))
        uploaded = st.file_uploader(
            "Upload local dataset",
            type=["json", "jsonl", "csv", "parquet", "db", "sqlite"],
            help="Supports the same formats as the core loader.",
        )
        if uploaded is not None and st.button("Load Uploaded Dataset"):
            suffix = Path(uploaded.name).suffix or ".json"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_path = Path(tmp.name)
            _load_dataset(engine, temp_path, uploaded.name)

    with tab2:
        st.subheader("Candidate Explorer")
        lookup = st.text_input("Candidate ID", value="CAND_0000001")
        candidate = engine.get_candidate(lookup)
        if candidate:
            st.json(candidate)
        else:
            st.info("Candidate not loaded yet.")

    with tab3:
        st.subheader("Job Input")
        jd = st.text_area("Job Description", value=default_jd, height=360)
        action_cols = st.columns([1, 1, 1.4])
        run_clicked = action_cols[0].button("Run Ranking", type="primary")
        clear_clicked = action_cols[1].button("Clear Ranking Results")
        if clear_clicked:
            st.session_state.pop("ranking_result", None)
        if run_clicked:
            if not engine.dataset_loaded:
                _load_dataset(engine, ROOT / "India_runs_data_and_ai_challenge/candidates.jsonl", "full challenge dataset")
            try:
                with st.spinner("Running ranking engine..."):
                    st.session_state["ranking_result"] = engine.rank_candidates(jd, top_k=top_k, candidate_pool_size=pool_size)
            except Exception as exc:
                st.error(f"Ranking failed: {exc}")

    ranking = st.session_state.get("ranking_result")
    with tab4:
        st.subheader("Ranking Results")
        if ranking:
            summary_cols = st.columns(4)
            summary_cols[0].metric("Candidates Considered", ranking["total_candidates_considered"])
            summary_cols[1].metric("Top Score", ranking["results"][0]["fit_score"])
            summary_cols[2].metric("Median Top-20", round(pd.Series([row["fit_score"] for row in ranking["results"][:20]]).median(), 2))
            summary_cols[3].metric("AI-Title Share", f"{_ai_title_share(ranking['results']):.0f}%")

            export_cols = st.columns([1.1, 1.1, 2.2])
            export_cols[0].download_button(
                "Download Ranking CSV",
                data=_ranking_csv(ranking["results"]),
                file_name="ranking_results.csv",
                mime="text/csv",
            )
            export_cols[1].download_button(
                "Download Ranking JSON",
                data=json.dumps(ranking, indent=2, default=str),
                file_name="ranking_results.json",
                mime="application/json",
            )
            title_filter = export_cols[2].text_input("Filter titles in shortlist", value="")

            filtered_results = [
                row for row in ranking["results"] if title_filter.lower() in str(row["current_title"]).lower()
            ]

            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "rank": row["rank"],
                            "candidate_id": row["candidate_id"],
                            "title": row["current_title"],
                            "fit_score": row["fit_score"],
                            "semantic": row["breakdown"]["semantic"],
                            "behavior": row["breakdown"]["behavior"],
                            "availability": row["breakdown"]["availability"],
                        }
                        for row in filtered_results
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            for row in filtered_results:
                with st.container(border=True):
                    st.markdown(f"### #{row['rank']} {row['candidate_id']} — {row['current_title']}")
                    st.write(f"Fit score: **{row['fit_score']}**")
                    st.write(row["reasoning"])
                    st.write("Strengths:", ", ".join(row["strengths"]) or "None")
                    st.write("Risks:", ", ".join(row["risks"]) or "None")
        else:
            st.info("Run ranking from the Job Input tab to see shortlist results.")

    with tab5:
        st.subheader("Explainability Dashboard")
        if ranking:
            score_frame = pd.DataFrame(
                [
                    {"candidate_id": row["candidate_id"], "rank": row["rank"], **row["breakdown"]}
                    for row in ranking["results"][:20]
                ]
            )
            melted = score_frame.melt(id_vars=["candidate_id", "rank"], var_name="signal", value_name="score")
            st.altair_chart(
                alt.Chart(melted)
                .mark_line(point=True)
                .encode(
                    x=alt.X("signal:N", sort=None),
                    y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 100])),
                    color="candidate_id:N",
                    tooltip=["candidate_id", "rank", "signal", "score"],
                )
                .properties(height=320),
                width="stretch",
            )

            family_counts = Counter(title_family(row["current_title"] or "") for row in ranking["results"])
            family_frame = pd.DataFrame(
                [{"title_family": family, "count": count} for family, count in family_counts.items()]
            )
            st.altair_chart(
                alt.Chart(family_frame)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(x="title_family:N", y="count:Q", tooltip=["title_family", "count"])
                .properties(height=260),
                width="stretch",
            )

            selected = st.selectbox("Candidate", [row["candidate_id"] for row in ranking["results"]])
            row = next(item for item in ranking["results"] if item["candidate_id"] == selected)
            st.json(row["breakdown"])
            st.write("Strengths:", row["strengths"])
            st.write("Risks:", row["risks"])
        else:
            st.info("No explainability data yet.")


if __name__ == "__main__":
    main()
