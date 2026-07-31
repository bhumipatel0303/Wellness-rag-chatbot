"""
app.py
------
A polished Streamlit chat UI for the  Wellness Assistant RAG demo.

Run with:
    streamlit run app.py
"""

import streamlit as st
from rag_chatbot import answer_question, load_index

st.set_page_config(
    page_title=" Wellness Assistant",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------- Custom styling ----------
st.markdown(
    """
    <style>
    /* Force readable text color everywhere, regardless of system dark mode */
    .stApp, .stApp p, .stApp li, .stApp span, .stMarkdown,
    div[data-testid="stChatMessage"] * {
        color: #2F3E35 !important;
    }

    /* Overall page background */
    .stApp {
        background: linear-gradient(180deg, #F3F7F1 0%, #FFFFFF 55%);
    }

    /* Hide default Streamlit chrome for a cleaner look */
    #MainMenu, footer {visibility: hidden;}

    /* Header block */
    .wellness-header {
        text-align: center;
        padding: 1.4rem 1rem 0.6rem 1rem;
    }
    .wellness-header h1 {
        font-size: 2.1rem;
        margin-bottom: 0.2rem;
        color: #2F4F3F;
    }
    .wellness-header p {
        color: #5B6B5F;
        font-size: 0.98rem;
        margin-top: 0;
    }

    /* Chat bubble tweaks */
    div[data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 0.4rem 0.2rem;
        margin-bottom: 0.4rem;
    }

    /* Disclaimer banner */
    .disclaimer-banner {
        background-color: #EAF3E8;
        border-left: 4px solid #7FAE8C;
        padding: 0.7rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #3E5A46;
        margin: 0.8rem 0 1.2rem 0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FBFDF9;
    }
    section[data-testid="stSidebar"] h2 {
        color: #2F4F3F;
    }

    /* Sample question buttons */
    .stButton button {
        width: 100%;
        border-radius: 10px;
        border: 1px solid #CFE1D3;
        background-color: #FFFFFF;
        color: #2F4F3F;
        text-align: left;
        padding: 0.5rem 0.8rem;
        margin-bottom: 0.4rem;
        font-size: 0.88rem;
    }
    .stButton button:hover {
        background-color: #EAF3E8;
        border-color: #7FAE8C;
        color: #2F4F3F;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown(
    """
    <div class="wellness-header">
        <h1>🌿 Wellness Assistant</h1>
        <p>Grounded answers on stress, sleep, mindfulness &amp; work-life balance</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-banner">
        💬 This is an educational demo. It shares general wellness information only —
        it is not therapy, diagnosis, or a substitute for professional care.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🌱 Try asking")
    sample_questions = [
        "How can I fall asleep faster?",
        "Give me a quick stress-relief technique",
        "What's a simple mindfulness exercise?",
        "How do I know if I'm burning out?",
        "How can I manage anxiety before an exam?",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sample_{q}"):
            st.session_state.pending_query = q

    st.markdown("---")
    st.markdown("## 📚 Knowledge base")
    st.caption(
        "Answers are grounded in curated articles on stress management, sleep hygiene, "
        "mindfulness, work-life balance, and anxiety coping — retrieved with a RAG "
        "pipeline (FAISS + sentence-transformers) and generated with Gemini."
    )

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------- Load index (cached) ----------


@st.cache_resource
def get_index():
    return load_index()


index, metadata = get_index()

# ---------- Chat state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# ---------- Render chat history ----------
for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "🌿"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📖 Sources: {', '.join(msg['sources'])}")

# ---------- Handle input (typed or sample-button) ----------
typed_query = st.chat_input("Ask about stress, sleep, mindfulness, or work-life balance...")
query = typed_query or st.session_state.pending_query
st.session_state.pending_query = None

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🌿"):
        with st.spinner("Reflecting on that..."):
            answer, sources = answer_question(query, index, metadata)
            st.markdown(answer)
            if sources:
                st.caption(f"📖 Sources: {', '.join(sources)}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )