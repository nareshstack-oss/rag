"""
streamlit_app.py  (fixed timeouts + better error handling)
"""

import streamlit as st
import requests

API_BASE       = "http://localhost:8000"
UPLOAD_TIMEOUT = 300   # 5 minutes  — embedding can be slow on first run
QUERY_TIMEOUT  = 60    # 1 minute   — gpt-4o-mini is fast

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")
st.title("📄 RAG Document Q&A")
st.caption("Powered by LangGraph · GPT-4o-mini · ChromaDB")

# ── Sidebar — upload ──────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Documents")
    st.write("Supported: PDF, DOCX, TXT")

    uploaded_files = st.file_uploader(
        label="Choose files",
        accept_multiple_files=True,
        type=["pdf", "docx", "txt"],
    )

    if st.button("🚀 Ingest Documents", type="primary", disabled=not uploaded_files):
        with st.spinner("Ingesting... this may take 1-2 minutes on first run..."):
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type))
                for f in uploaded_files
            ]
            try:
                resp = requests.post(
                    f"{API_BASE}/upload",
                    files=files_payload,
                    timeout=UPLOAD_TIMEOUT
                )
                if resp.status_code == 200:
                    data = resp.json()["details"]
                    st.success(
                        f"✅ Ingested **{data['files_ingested']}** file(s), "
                        f"**{data['total_chunks']}** chunks stored."
                    )
                else:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except Exception:
                        detail = resp.text or f"HTTP {resp.status_code}"
                    st.error(f"Upload failed: {detail}")
            except requests.exceptions.Timeout:
                st.error("⏱️ Upload timed out. Try a smaller file or check your OpenAI API key.")
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot reach the API. Make sure `python -m app.api` is running.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
1. 📤 Upload your document
2. 🔍 Chunks are embedded & stored
3. ❓ Ask any question
4. 🤖 LangGraph retrieves & generates answer
    """)

# ── Chat interface ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources used"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['file']}** (page {src['page']})\n\n> {src['snippet']}")

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/query",
                    json={"question": prompt},
                    timeout=QUERY_TIMEOUT
                )
                if resp.status_code == 200:
                    data    = resp.json()
                    answer  = data["answer"]
                    sources = data["sources"]
                    retries = data["retry_count"]

                    st.markdown(answer)

                    if retries > 0:
                        st.info(f"ℹ️ Query rewritten {retries} time(s) to improve retrieval.")

                    if sources:
                        with st.expander("📚 Sources used"):
                            for src in sources:
                                st.markdown(
                                    f"**{src['file']}** (page {src['page']})\n\n"
                                    f"> {src['snippet']}"
                                )

                    st.session_state.messages.append({
                        "role":    "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                else:
                    try:
                        err = resp.json().get("detail", resp.text)
                    except Exception:
                        err = resp.text or f"HTTP {resp.status_code}"
                    st.error(f"Error: {err}")

            except requests.exceptions.Timeout:
                st.error("⏱️ Query timed out. Try a simpler question.")
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot reach the API. Make sure `python -m app.api` is running.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")