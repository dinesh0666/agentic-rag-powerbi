"""
PowerBI Agentic RAG — Streamlit Chat UI

Run: streamlit run app.py
"""

import os
import uuid

import concurrent.futures
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PowerBI Agentic RAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Agent factory — keyed per connection so switching re-creates it ──────────

@st.cache_resource(show_spinner="Connecting to Power BI & indexing schema...")
def get_agent(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    username: str,
    password: str,
    workspace_id: str,
    dataset_id: str,
    llm_provider: str,
    llm_model: str,
    llm_api_key: str,
    ollama_url: str,
):
    from src.agents import PowerBIAgenticRAG
    from src.config import ConfigManager
    from src.connectors import PowerBIConnector
    from src.storage import ChatHistoryManager

    config_manager = ConfigManager()
    pbi_connector = PowerBIConnector(
        tenant_id=tenant_id or None,
        client_id=client_id or None,
        client_secret=client_secret or None,
        workspace_id=workspace_id or None,
        dataset_id=dataset_id or None,
        username=username or None,
        password=password or None,
    )
    chat_history = ChatHistoryManager()
    agent = PowerBIAgenticRAG(
        config_manager=config_manager,
        pbi_connector=pbi_connector,
        llm_provider=llm_provider or None,
        llm_model=llm_model or None,
        llm_api_key=llm_api_key or None,
        ollama_url=ollama_url or None,
        chat_history=chat_history,
    )
    return agent, chat_history


def _get_active_agent():
    """Return the agent built from current session connection params."""
    c = st.session_state.get("conn", {})
    return get_agent(
        tenant_id=c.get("tenant_id", ""),
        client_id=c.get("client_id", ""),
        client_secret=c.get("client_secret", ""),
        username=c.get("username", ""),
        password=c.get("password", ""),
        workspace_id=c.get("workspace_id", ""),
        dataset_id=c.get("dataset_id", ""),
        llm_provider=c.get("llm_provider", ""),
        llm_model=c.get("llm_model", ""),
        llm_api_key=c.get("llm_api_key", ""),
        ollama_url=c.get("ollama_url", ""),
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 PowerBI Agentic RAG")
    st.markdown("Natural language → DAX → insights")
    st.divider()

    # ── Connection settings (pre-fill from env, editable in UI) ────────
    with st.expander("🔗 Connection settings", expanded="conn" not in st.session_state):
        with st.form("connection_form"):
            st.markdown("**Power BI credentials**")
            tenant_id   = st.text_input("Tenant ID",     value=os.getenv("AZURE_TENANT_ID", ""),          type="default")
            client_id   = st.text_input("Client ID",     value=os.getenv("AZURE_CLIENT_ID", ""),           type="default")
            st.markdown("_Service principal — leave password blank if using SP_")
            client_secret = st.text_input("Client Secret", value=os.getenv("AZURE_CLIENT_SECRET", ""),    type="password")
            username    = st.text_input("Username (ROPC)", value=os.getenv("POWERBI_USERNAME", ""),        type="default")
            password    = st.text_input("Password (ROPC)", value=os.getenv("POWERBI_PASSWORD", ""),        type="password")
            st.markdown("**Dataset**")
            workspace_id = st.text_input("Workspace ID",  value=os.getenv("POWERBI_WORKSPACE_ID", ""))
            dataset_id   = st.text_input("Dataset ID",    value=os.getenv("POWERBI_DATASET_ID", ""))
            st.markdown("**LLM**")
            llm_provider = st.selectbox("Provider", ["gemini", "openrouter", "ollama"],
                                        index=["gemini","openrouter","ollama"].index(
                                            os.getenv("LLM_PROVIDER","gemini")
                                            if os.getenv("LLM_PROVIDER","gemini") in ["gemini","openrouter","ollama"]
                                            else "gemini"))
            llm_model    = st.text_input("Model",   value=os.getenv("LLM_MODEL", ""))
            llm_api_key  = st.text_input("API Key", value=os.getenv("GEMINI_API_KEY") or os.getenv("OPENROUTER_API_KEY", ""),
                                         type="password")
            ollama_url   = st.text_input("Ollama URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

            if st.form_submit_button("🔌 Connect", use_container_width=True, type="primary"):
                st.session_state.conn = dict(
                    tenant_id=tenant_id, client_id=client_id,
                    client_secret=client_secret, username=username, password=password,
                    workspace_id=workspace_id, dataset_id=dataset_id,
                    llm_provider=llm_provider, llm_model=llm_model,
                    llm_api_key=llm_api_key, ollama_url=ollama_url,
                )
                # Clear cached agent so it rebuilds with new params
                get_agent.clear()
                # Reset chat state for new dataset
                st.session_state.messages = []
                st.session_state.last_df = None
                st.session_state.pop("example_questions", None)
                st.session_state.pop("dataset_name", None)
                st.session_state.pop("_eq_future", None)
                st.rerun()

    # Require connection before proceeding
    if "conn" not in st.session_state:
        # Pre-populate from env if all required vars present
        if os.getenv("AZURE_TENANT_ID") and os.getenv("AZURE_CLIENT_ID") and os.getenv("POWERBI_DATASET_ID"):
            st.session_state.conn = dict(
                tenant_id=os.getenv("AZURE_TENANT_ID", ""),
                client_id=os.getenv("AZURE_CLIENT_ID", ""),
                client_secret=os.getenv("AZURE_CLIENT_SECRET", ""),
                username=os.getenv("POWERBI_USERNAME", ""),
                password=os.getenv("POWERBI_PASSWORD", ""),
                workspace_id=os.getenv("POWERBI_WORKSPACE_ID", ""),
                dataset_id=os.getenv("POWERBI_DATASET_ID", ""),
                llm_provider=os.getenv("LLM_PROVIDER", "gemini"),
                llm_model=os.getenv("LLM_MODEL", ""),
                llm_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("OPENROUTER_API_KEY", ""),
                ollama_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            )
        else:
            st.info("Fill in connection settings above and click Connect.")
            st.stop()

    # ── Schema status ──────────────────────────────────────────
    st.subheader("Schema Status")
    try:
        agent, chat_history = _get_active_agent()
        summary = agent.schema_store.summary()
        warm_up_err = getattr(agent, "warm_up_error", None)
        if warm_up_err:
            st.error(f"Schema indexing failed:\n{warm_up_err}")
            st.info("Common causes:\n"
                    "• ROPC: enable 'Allow public client flows' in Azure AD app → Authentication\n"
                    "• SP: add the service principal to the Power BI workspace")
        elif summary['total_chunks'] == 0:
            st.warning("⚠️ 0 chunks indexed — schema not loaded yet")
        else:
            st.success(
                f"✅ {summary['total_chunks']} chunks indexed\n\n"
                f"Tables: {summary['by_type'].get('table_summary', 0)}  "
                f"| Columns: {summary['by_type'].get('column', 0)}  "
                f"| Measures: {summary['by_type'].get('measure', 0)}"
            )
        last_refresh = summary.get("last_dataset_refresh") or "—"
        st.caption(f"Last dataset refresh: {last_refresh}")
    except Exception as init_err:
        st.error(f"Initialisation failed:\n{init_err}")
        st.info("Check connection settings above.")

    if st.button("🔄 Refresh Schema", use_container_width=True):
        try:
            agent, _ = _get_active_agent()
            agent.schema_store.index_from_connector(agent.pbi_connector, force=True)
            agent.warm_up_error = None
            # Clear cached questions so they regenerate against new schema
            st.session_state.pop("example_questions", None)
            st.session_state.pop("dataset_name", None)
            import pathlib, json, os
            dataset_id = getattr(agent.pbi_connector, "dataset_id", "default")
            cache_file = pathlib.Path(os.getenv("CHROMA_PATH", "./data/chroma")) / "meta" / f"example_questions_{dataset_id}.json"
            cache_file.unlink(missing_ok=True)
            st.success("Schema re-indexed successfully!")
            st.rerun()
        except Exception as re_err:
            st.error(f"Refresh failed: {re_err}")

    st.divider()

    c = st.session_state.conn
    llm_badge = f"{c.get('llm_provider','').capitalize()}"
    if c.get('llm_model'):
        llm_badge += f" / {c['llm_model']}"
    st.caption(f"LLM: **{llm_badge}**")

    st.divider()

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_df = None
        # Keep example_questions — they come from schema, not chat history
        st.rerun()


# ── Main chat area ───────────────────────────────────────────────────────────

st.title("📊 PowerBI Agentic RAG Chat")

# Initialise session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "last_df" not in st.session_state:
    st.session_state.last_df = None
if "is_streaming" not in st.session_state:
    st.session_state.is_streaming = False

# ── Welcome screen (only when chat is empty) ──────────────────────────────
if not st.session_state.messages:
    conn = st.session_state.get("conn", {})
    if "dataset_name" not in st.session_state:
        try:
            _a, _ = _get_active_agent()
            info = _a.pbi_connector.get_dataset_info()
            st.session_state.dataset_name = info.get("name") or conn.get("dataset_id") or "your dataset"
        except Exception:
            st.session_state.dataset_name = conn.get("dataset_id") or "your dataset"
    dataset_label = st.session_state.dataset_name

    with st.chat_message("assistant"):
        st.markdown(
            f"👋 **Hi! I'm your Power BI data assistant.**\n\n"
            f"I'm connected to dataset `{dataset_label}`. "
            f"Ask me anything in plain English — I'll translate it into DAX, "
            f"fetch the results, and visualise them for you.\n\n"
            f"Pick a question below or type your own:"
        )

    # Load example questions — instant from disk cache after first run.
    # Only call the LLM (async) when no cache file exists yet.
    if "example_questions" not in st.session_state:
        import json as _json, pathlib as _pathlib
        _conn = st.session_state.get("conn", {})
        _dataset_id = _conn.get("dataset_id") or "default"
        _cache_file = _pathlib.Path(os.getenv("CHROMA_PATH", "./data/chroma")) / "meta" / f"example_questions_{_dataset_id}.json"

        if _cache_file.exists():
            # Fast path — read from disk, no LLM call needed
            try:
                st.session_state.example_questions = _json.loads(_cache_file.read_text())
            except Exception:
                st.session_state.example_questions = []
        else:
            # Slow path — submit async, poll with rerun
            if "_eq_future" not in st.session_state:
                try:
                    agent, _ = _get_active_agent()
                    _pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    st.session_state["_eq_future"] = _pool.submit(
                        agent.generate_example_questions, 5
                    )
                except Exception:
                    st.session_state.example_questions = []

            fut = st.session_state.get("_eq_future")
            if fut is not None:
                if fut.done():
                    try:
                        st.session_state.example_questions = fut.result()
                    except Exception:
                        st.session_state.example_questions = []
                    st.session_state.pop("_eq_future", None)
                else:
                    st.caption("⏳ Loading suggested questions…")
                    time.sleep(1)
                    st.rerun()

    for ex in st.session_state.get("example_questions", []):
        if st.button(f"💬  {ex}", use_container_width=True, key=f"welcome_{ex[:50]}"):
            st.session_state.pending_question = ex
            st.rerun()

    if not st.session_state.get("example_questions"):
        st.caption("Type a question in the box below to get started.")

# Render chat history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("dax_query"):
            with st.expander("⚡ DAX Query", expanded=False):
                st.code(msg["dax_query"], language="dax")
        if msg.get("data") is not None and not msg["data"].empty:
            with st.expander(f"📊 Data ({len(msg['data'])} rows)", expanded=False):
                st.dataframe(msg["data"], use_container_width=True)
        if msg.get("figure"):
            st.plotly_chart(msg["figure"], use_container_width=True, key=f"hist_chart_{i}")
        if msg.get("token_usage"):
            tu = msg["token_usage"]
            if tu.get("model") != "local-reuse":
                cost_str = f" · **${tu['cost_usd']:.5f}**" if tu.get("cost_usd") is not None else ""
                st.caption(
                    f"🪙 {tu['total_tokens']:,} tokens "
                    f"(↑{tu['input_tokens']:,} in / ↓{tu['output_tokens']:,} out){cost_str} · {tu.get('model','')}"
                )

# Chat input — disabled while a response is streaming to prevent out-of-order messages
typed_prompt = st.chat_input(
    "Ask anything about your Power BI data...",
    disabled=st.session_state.is_streaming,
)

# Sidebar button takes priority; typed input used otherwise
# Also block pending_question while streaming to avoid mid-stream injection
prompt = None
if not st.session_state.is_streaming:
    if st.session_state.pending_question:
        prompt = st.session_state.pending_question
        st.session_state.pending_question = None
    elif typed_prompt:
        prompt = typed_prompt

if prompt:
    # Mark streaming as active so chat input is disabled for this rerun
    st.session_state.is_streaming = True

    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream agent response
    with st.chat_message("assistant"):
        # Single slot — re-rendered on every step; collapses automatically on done
        thinking_slot = st.empty()
        thinking_steps: list[str] = []

        dax_placeholder = st.empty()       # shows DAX as soon as it's ready
        text_placeholder = st.empty()      # streams narrative text
        chart_placeholder = st.empty()     # chart after text

        captured_dax = None
        captured_df = None
        captured_figure = None
        captured_token_usage = None
        captured_meta_error = None
        full_answer = ""

        def _render_thinking(expanded: bool, label: str = "🧠 Thinking…") -> None:
            with thinking_slot.expander(label, expanded=expanded):
                st.markdown("\n\n".join(thinking_steps) if thinking_steps else "*Starting…*")

        token_counter = 0   # for live "generating" indicator

        try:
            agent, _ = _get_active_agent()
            for chunk in agent.stream_response(prompt, previous_df=st.session_state.last_df):
                ctype = chunk.get("type")

                if ctype == "status":
                    thinking_steps.append(f"*{chunk['content']}*")
                    _render_thinking(expanded=True)

                elif ctype == "thinking_token":
                    # Throttle rerenders — update every 20 tokens
                    token_counter += 1
                    if token_counter % 20 == 1:
                        label = f"🧠 Thinking… ({token_counter} tokens)"
                        _render_thinking(expanded=True, label=label)

                elif ctype == "thinking":
                    token_counter = 0  # reset counter when a real step arrives
                    thinking_steps.append(chunk["content"])
                    _render_thinking(expanded=True)

                elif ctype == "dax_executing":
                    # Show a spinner in the DAX area while Power BI runs the query
                    dax_placeholder.info("⏳ Executing DAX query on Power BI...")

                elif ctype == "dax_ready":
                    captured_dax = chunk["dax_query"]
                    dax_placeholder.code(captured_dax, language="dax")

                elif ctype == "metadata":
                    captured_dax = chunk.get("dax_query") or captured_dax
                    captured_df = chunk.get("data")
                    captured_figure = chunk.get("visualization")
                    captured_meta_error = chunk.get("error")
                    # Collapse the thinking panel — single slot, no duplicate
                    _render_thinking(expanded=False, label="🧠 Thinking steps")
                    dax_placeholder.empty()

                elif ctype == "text":
                    full_answer += chunk["content"]
                    text_placeholder.markdown(full_answer + "▌")

                elif ctype == "token_usage":
                    captured_token_usage = chunk
                    text_placeholder.markdown(full_answer)
                    # Hide token line for local data reuse (no Power BI call)
                    if chunk.get("model") != "local-reuse":
                        cost_str = (
                            f" · **${chunk['cost_usd']:.5f}**"
                            if chunk.get("cost_usd") is not None else ""
                        )
                        st.caption(
                            f"🪙 {chunk['total_tokens']:,} tokens "
                            f"(↑{chunk['input_tokens']:,} in / ↓{chunk['output_tokens']:,} out)"
                            f"{cost_str} · {chunk.get('model','')}"
                        )

                elif ctype == "error":
                    st.error(chunk["content"])

            # Hide the thinking panel entirely — answer is already visible
            thinking_slot.empty()

            # Render chart after text
            if captured_figure is not None:
                chart_placeholder.plotly_chart(
                    captured_figure,
                    use_container_width=True,
                    key=f"chart_{uuid.uuid4().hex}",
                )

            # Show error only when we ended up with no data at all
            if captured_meta_error and (captured_df is None or captured_df.empty):
                st.warning(f"⚠️ {captured_meta_error}")

            # Show DAX expander after streaming finishes
            if captured_dax:
                with st.expander("⚡ DAX Query", expanded=False):
                    st.code(captured_dax, language="dax")

            if captured_df is not None and not captured_df.empty:
                with st.expander(f"📊 Data ({len(captured_df)} rows)", expanded=False):
                    st.dataframe(captured_df, use_container_width=True)

        except Exception as e:
            st.error(f"Agent error: {e}")
            full_answer = f"Error: {e}"

    # Remember the last DataFrame for follow-up re-visualisation
    if captured_df is not None and not captured_df.empty:
        st.session_state.last_df = captured_df

    # Store assistant message with metadata
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_answer,
            "dax_query": captured_dax,
            "data": captured_df,
            "figure": captured_figure,
            "token_usage": captured_token_usage,
        }
    )
    # Streaming complete — re-enable chat input
    st.session_state.is_streaming = False
