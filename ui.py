import uuid

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Smart Study Assistant", page_icon="📚", layout="wide")

# ---------- Session state ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []


def error_text(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except Exception:
        return resp.text


# ---------- Sidebar ----------
with st.sidebar:
    st.title("📚 Study Assistant")

    # Backend health
    try:
        h = requests.get(f"{API_URL}/health", timeout=4).json()
        if h.get("status") == "ok":
            st.success(f"Backend OK • {h['indexed_chunks']} chunks indexed")
        else:
            st.warning(h.get("error", "Backend degraded"))
    except Exception:
        st.error("Backend is not running. Start it with:\n\n`python -m uvicorn app.main:app --port 8000`")

    st.divider()
    st.subheader("Upload lecture files")
    uploads = st.file_uploader(
        "PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Index files", disabled=not uploads, use_container_width=True):
        payload = [("files", (f.name, f.getvalue())) for f in uploads]
        with st.spinner("Reading, chunking and embedding..."):
            try:
                r = requests.post(f"{API_URL}/upload", files=payload, timeout=900)
                if r.status_code == 200:
                    for item in r.json()["results"]:
                        if item["status"] == "indexed":
                            st.success(f"✅ {item['file']}: {item['pages']} pages, {item['chunks']} chunks")
                        else:
                            st.error(f"❌ {item['file']}: {item.get('error')}")
                else:
                    st.error(error_text(r))
            except Exception as e:
                st.error(f"Upload failed: {e}")

    try:
        files = requests.get(f"{API_URL}/files", timeout=4).json().get("files", [])
        if files:
            st.caption("Indexed files")
            for name in files:
                st.write(f"• {name}")
    except Exception:
        pass

    st.divider()
    show_trace = st.toggle("Show agent trace", value=True)
    if st.button("🗑️ New chat", use_container_width=True):
        try:
            requests.delete(f"{API_URL}/session/{st.session_state.session_id}", timeout=4)
        except Exception:
            pass
        st.session_state.messages = []
        st.session_state.session_id = uuid.uuid4().hex[:8]
        st.rerun()
    st.caption(f"Session: {st.session_state.session_id}")

# ---------- Main chat ----------
st.header("Ask about your lectures")
st.caption("Try: a question • “make me a quiz about …” • “summarize …”")


def render_extras(msg: dict):
    if msg.get("sources"):
        st.caption("📎 Sources: " + " • ".join(msg["sources"]))
    if show_trace and msg.get("trace"):
        with st.expander(f"🧠 Agent trace (route: {msg.get('route')})"):
            for step in msg["trace"]:
                st.write("→ " + step)


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_extras(m)

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(
                    f"{API_URL}/chat",
                    json={"session_id": st.session_state.session_id, "question": question},
                    timeout=600,
                )
                if r.status_code == 200:
                    data = r.json()
                    msg = {
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": data.get("sources", []),
                        "route": data.get("route"),
                        "trace": data.get("trace", []),
                    }
                else:
                    msg = {"role": "assistant", "content": f"⚠️ Error {r.status_code}: {error_text(r)}"}
            except requests.exceptions.ConnectionError:
                msg = {"role": "assistant", "content": "⚠️ Cannot reach the backend. Is the FastAPI server running?"}
            except requests.exceptions.Timeout:
                msg = {"role": "assistant", "content": "⚠️ The model took too long to respond. Try again."}
        st.markdown(msg["content"])
        render_extras(msg)
    st.session_state.messages.append(msg)
