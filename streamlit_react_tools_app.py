import os
import re
import streamlit as st
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool

from database_tools import text_to_sql, init_database, get_database_info

# ---------------- Page config ----------------
st.set_page_config(page_title="Sales Data Assistant", page_icon="🧠", layout="wide")
st.title("💬 Sales Data Assistant")
st.caption("Ask questions about sales data. I’ll write SQL, execute it, and return clean results.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🧠 Sales Data Assistant")
    st.caption("Natural language in → SQL out → Results.")

    # API & tools
    with st.expander("🔐 API Settings", expanded=True):
        google_api_key = st.text_input("Google AI API Key", type="password")

    with st.expander("🛠️ Tools", expanded=True):
        reset_button = st.button("🔄 Clear History", help="Clear all messages and state")
        init_db_button = st.button("🧪 Initialize Database", help="Create and populate sample data (2020–2025)")

    st.markdown("---")

    with st.expander("📊 Key Business Functions", expanded=True):
        st.markdown("""
**1️⃣ Sales Trend Analysis**  
Analyze revenue patterns by month or year (e.g., monthly revenue, YoY totals).

**2️⃣ Product Performance Tracking**  
Identify top products/categories and underperformers by quantity or revenue; consider discount impact.

**3️⃣ Customer Insights**  
Segment customers by location/segment, frequent buyers, average order value.

**4️⃣ Order & Inventory Monitoring (SQL-level)**  
Track orders and quantity sold as signals for stock movement (no real-time stock table unless provided).

**5️⃣ Sales Operations Review**  
Filter and slice sales by city, segment, product, or time period to support operations.
""")

    with st.expander("💡 Example Prompts"):
        st.markdown("""
- `Top 5 products by quantity`
- `Monthly revenue for 2025`
- `Average discount by product category`
- `List customers in Jakarta`
- `Total orders and revenue by segment`
""")

# Stop if no key
if not google_api_key:
    st.info("Add your Google AI API key in the sidebar to start chatting.", icon="🗝️")
    st.stop()

# init DB if requested
if init_db_button:
    with st.spinner("Initializing database..."):
        msg = init_database()
        st.success(msg)

# ---------------- Tools ----------------
@tool
def execute_sql(sql_query: str):
    """
    Execute a SQL query against the sales database and return a lightweight preview.
    The full dataframe is stored in session for display in the assistant bubble.
    """
    df = text_to_sql(sql_query)
    st.session_state["_last_df"] = df.copy()
    st.session_state["_last_sql"] = sql_query

    # Preview formatting for readability (only affects the markdown preview)
    preview = df.head(10).copy()
    for col in preview.select_dtypes(include="number").columns:
        preview[col] = preview[col].map(lambda x: f"{x:,.0f}")

    return (
        f"Executed SQL:\n```sql\n{sql_query}\n```\n\n"
        f"Preview (first {len(preview)} rows):\n\n{preview.to_markdown(index=False)}"
    )

@tool
def get_schema_info():
    """Return database schema information and a few sample rows per table."""
    return get_database_info()

# ---------------- Agent bootstrapping ----------------
STRICT_PROMPT = (
    "You are a sales analytics assistant.\n"
    "Always use tools in this order:\n"
    "  (1) Call get_schema_info ONCE to inspect tables.\n"
    "  (2) Write a valid SQLite SQL based on the user's question.\n"
    "  (3) Call execute_sql with that SQL. Do NOT skip this step.\n"
    "Call get_schema_info AT MOST ONCE per user request; if you already called it in this turn, do not call it again.\n"
    "Never fabricate tables or results and never answer from memory.\n"
    "Only explain AFTER execute_sql returns. Keep explanations concise.\n"
    "Do not produce charts or visualization specs. Return results suitable for a text/table view only.\n"
)

if ("agent" not in st.session_state) or (st.session_state.get("_last_key") != google_api_key):
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=google_api_key,
            temperature=0.2,
        )
        st.session_state.agent = create_react_agent(
            model=llm,
            tools=[get_schema_info, execute_sql],
            prompt=STRICT_PROMPT,
        )
        st.session_state._last_key = google_api_key
        st.session_state.pop("messages", None)
        st.session_state.pop("_last_df", None)
        st.session_state.pop("_last_sql", None)
    except Exception as e:
        st.error(f"Invalid API Key or configuration error: {e}")
        st.stop()

# ---------------- Session state ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if reset_button:
    st.session_state.pop("agent", None)
    st.session_state.pop("messages", None)
    st.session_state.pop("_last_df", None)
    st.session_state.pop("_last_sql", None)
    st.rerun()

# ---------------- Render past messages ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- Helper: extract SQL blocks (fallback) ----------------
def _extract_sql_blocks(text: str) -> list[str]:
    """Grab ```sql ...``` blocks, or the first SELECT ...; if present."""
    if not isinstance(text, str):
        return []
    blocks = re.findall(r"```sql\s*(.*?)\s*```", text, flags=re.S | re.I)
    if blocks:
        return [b.strip() for b in blocks if b.strip()]
    m = re.search(r"(?is)\bselect\b.*?;", text)
    return [m.group(0).strip()] if m else []

# ---------------- Chat input ----------------
prompt = st.chat_input("Ask a question (e.g., 'Top 5 products by sales', 'Monthly revenue for 2025') …")

if prompt:
    # tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # selalu inisialisasi answer agar tidak NameError
    answer = ""

    # bangun riwayat percakapan untuk agent
    history = []
    for m in st.session_state.messages:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        else:
            history.append(AIMessage(content=m["content"]))

    # panggil agent
    try:
        with st.spinner("Thinking…"):
            resp = st.session_state.agent.invoke(
                {"messages": history},
                config={"recursion_limit": 60}
            )
        if "messages" in resp and resp["messages"]:
            answer = resp["messages"][-1].content
        else:
            answer = "I'm sorry, I couldn't generate a response."
    except Exception as e:
        answer = f"An error occurred: {e}"

    # -------- Fallback: jika tool tidak terpanggil tetapi jawaban berisi SQL, jalankan SQL itu --------
    if st.session_state.get("_last_df") is None and isinstance(answer, str):
        sql_blocks = _extract_sql_blocks(answer)
        if sql_blocks:
            fallback_sql = sql_blocks[0]
            try:
                df_fb = text_to_sql(fallback_sql)
                st.session_state["_last_df"] = df_fb
                st.session_state["_last_sql"] = fallback_sql
                answer += "\n\n_(Auto‑ran SQL parsed from the answer.)_"
            except Exception as e:
                answer += f"\n\n_(Failed running parsed SQL: {e})_"

    # ---------------- Assistant response (no 'table' wording in titles) ----------------
    with st.chat_message("assistant"):
        last_sql = st.session_state.get("_last_sql")
        last_df: pd.DataFrame | None = st.session_state.get("_last_df")

        # jawaban teks
        st.markdown(answer)

        # tampilkan SQL bila ada
        if last_sql:
            with st.expander("🔧 SQL used (click to view)"):
                st.code(last_sql, language="sql")

        # tampilkan hasil
        if isinstance(last_df, pd.DataFrame):
            st.divider()
            st.markdown("### 📋 Results")

            df_display = last_df.copy()
            for col in df_display.select_dtypes(include="number").columns:
                if df_display[col].abs().max() >= 10000:
                    df_display[col] = df_display[col].map(lambda x: f"{x:,.0f}")

            st.dataframe(df_display, use_container_width=True)

    # tambahkan balasan ke riwayat percakapan
    st.session_state.messages.append({"role": "assistant", "content": answer})
