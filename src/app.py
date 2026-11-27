
import streamlit as st
from pathlib import Path

from gemini_answer import generate_answer
from document_loader import load_pdf, create_chunks
from embedder import create_embeddings
from vector_store import save_vector_store, vector_store_exists


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="IntelliDocs | AI PDF Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_FOLDER = BASE_DIR / "data" / "sample_pdfs"
PDF_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# PROFESSIONAL NEUTRAL DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #f8f8f6;
    color: #292d2a;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #efefeb;
    border-right: 1px solid #deded7;
}

[data-testid="stSidebar"] * {
    color: #30352f !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #252a25 !important;
}

.hero {
    background: #eeeee8;
    border: 1px solid #e0e0d8;
    padding: 27px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #292e29;
    font-size: 34px;
}

.hero p {
    color: #6b7069;
    font-size: 15px;
}

.info-card {
    background: #ffffff;
    border: 1px solid #e4e4dd;
    border-radius: 13px;
    padding: 19px;
    min-height: 105px;
}

.info-card h3 {
    color: #73796f;
    font-size: 13px;
}

.info-card p {
    color: #30372f;
    font-size: 22px;
    font-weight: 650;
}

.section-title {
    color: #343a32;
    font-size: 21px;
    font-weight: 650;
    margin-top: 25px;
}

.stButton > button {
    background: #ffffff;
    color: #30372f;
    border: 1px solid #deded6;
    border-radius: 9px;
    padding: 9px 15px;
    font-weight: 500;
}

.stButton > button:hover {
    background: #e9ede6;
    color: #263b2b;
    border-color: #aeb9a9;
}

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e9e9e3;
    border-radius: 13px;
    padding: 13px;
    margin-bottom: 12px;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #30352f !important;
    line-height: 1.7;
}

[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1px solid #d9dcd4 !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    color: #292e29 !important;
    background: #ffffff !important;
    -webkit-text-fill-color: #292e29 !important;
    caret-color: #526b50 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #858b81 !important;
    -webkit-text-fill-color: #858b81 !important;
}

[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px solid #deded6;
    border-radius: 12px;
    padding: 10px;
}

[data-testid="stFileUploader"] section {
    background: #ffffff;
}

[data-testid="stFileUploader"] button {
    background: #f0f1eb !important;
    color: #343a32 !important;
    border: 1px solid #d9dcd2 !important;
}

.stSelectbox div[data-baseweb="select"] {
    background: #ffffff;
}

.stTextInput input {
    background: #ffffff;
    color: #292e29;
}

.footer {
    text-align: center;
    color: #858980;
    font-size: 12px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "messages": [],
    "question_count": 0,
    "answer_count": 0,
    "response_style": "Friendly",
    "response_length": "Detailed",
    "top_k": 5,
    "indexed_files": {},
    "index_initialized": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def clear_chat():

    st.session_state.messages = []
    st.session_state.question_count = 0
    st.session_state.answer_count = 0


def show_hero(title, description):

    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def get_pdf_files():

    return sorted(PDF_FOLDER.glob("*.pdf"))


def process_all_pdfs():

    pdf_files = get_pdf_files()
    all_chunks = []

    if not pdf_files:
        st.warning("No PDF documents available.")
        return False

    try:

        with st.spinner("Extracting and indexing PDF documents..."):

            for pdf in pdf_files:

                pages = load_pdf(str(pdf))
                chunks = create_chunks(pages)

                all_chunks.extend(chunks)

            if not all_chunks:

                st.error("No readable PDF text was found.")
                return False

            embeddings, model = create_embeddings(all_chunks)

            save_vector_store(
                all_chunks,
                embeddings,
                model
            )

        st.session_state.indexed_files = {
            pdf.name: pdf.stat().st_size
            for pdf in pdf_files
        }

        st.session_state.index_initialized = True

        st.success(
            f"Successfully indexed {len(pdf_files)} PDFs "
            f"and {len(all_chunks)} chunks."
        )

        return True

    except Exception as e:

        st.error(f"PDF processing failed: {e}")
        return False


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 📚 IntelliDocs")
    st.caption("AI-Powered Document Intelligence")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose a page",
        [
            "💬 AI Chat Assistant",
            "📄 Document Knowledge",
            "⚙️ Settings",
            "📊 Session Statistics"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Quick Statistics")

    st.metric("Questions Asked", st.session_state.question_count)

    st.metric("Chat Messages", len(st.session_state.messages))

    st.metric("PDF Documents", len(get_pdf_files()))

    st.divider()

    if st.button("🆕 New Chat", use_container_width=True):
        clear_chat()
        st.rerun()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        clear_chat()
        st.rerun()

    st.divider()

    st.markdown("### Document Library")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        changed = False

        for uploaded_file in uploaded_files:

            file_path = PDF_FOLDER / Path(uploaded_file.name).name

            file_bytes = uploaded_file.getvalue()

            if (
                not file_path.exists()
                or file_path.read_bytes() != file_bytes
            ):

                file_path.write_bytes(file_bytes)
                changed = True

        if changed:
            process_all_pdfs()
            st.rerun()

    pdf_files = get_pdf_files()

    if pdf_files:

        for pdf in pdf_files:

            col1, col2 = st.columns([5, 1])

            with col1:
                st.caption("📄 " + pdf.name)

            with col2:

                if st.button("✕", key=f"delete_{pdf.name}"):

                    pdf.unlink()

                    if get_pdf_files():
                        process_all_pdfs()
                    else:
                        index_path = BASE_DIR / "data" / "vector_store.pkl"

                        if index_path.exists():
                            index_path.unlink()

                        st.session_state.indexed_files = {}

                    st.rerun()

    else:

        st.caption("No PDFs uploaded yet.")

    if st.button("↻ Rebuild PDF Index", use_container_width=True):

        process_all_pdfs()
        st.rerun()

    # Ensure existing website PDFs are indexed
    if (
        get_pdf_files()
        and not vector_store_exists()
        and not st.session_state.index_initialized
    ):
        process_all_pdfs()
        st.rerun()

    st.divider()

    st.markdown("### AI Preferences")

    st.selectbox(
        "Response Style",
        ["Friendly", "Professional", "Simple"],
        key="response_style"
    )

    st.selectbox(
        "Response Length",
        ["Short", "Medium", "Detailed"],
        key="response_length"
    )

    st.slider(
        "PDF chunks to retrieve",
        min_value=1,
        max_value=10,
        key="top_k"
    )

    st.divider()

    st.caption("Powered by Google Gemini")


# ==========================================
# PAGE 1: AI CHAT
# ==========================================

if page == "💬 AI Chat Assistant":

    show_hero(
        "✨ IntelliDocs",
        "Your intelligent document assistant. Ask questions "
        "and discover insights from your uploaded PDFs."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="info-card">
            <h3>AI ENGINE</h3>
            <p>Gemini</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <h3>QUESTIONS ASKED</h3>
            <p>{st.session_state.question_count}</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="info-card">
            <h3>PDF DOCUMENTS</h3>
            <p>{len(get_pdf_files())}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">💡 Try asking IntelliDocs</div>',
        unsafe_allow_html=True
    )

    suggestions = [
        "Summarize my uploaded PDF.",
        "Explain the main concepts.",
        "What are the important definitions?"
    ]

    cols = st.columns(3)

    for i, suggestion in enumerate(suggestions):

        with cols[i]:

            if st.button(
                suggestion,
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                st.session_state.pending_question = suggestion
                st.rerun()

    st.markdown(
        '<div class="section-title">💬 Your Conversation</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.messages:

        st.info(
            "Hello! 👋 I'm IntelliDocs. Upload your PDF "
            "and ask me anything about its contents."
        )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Message IntelliDocs...")

    if st.session_state.get("pending_question"):

        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:

        if not vector_store_exists():

            st.warning(
                "Please upload a PDF and wait for indexing."
            )

        else:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching your documents..."):

                    try:

                        answer = generate_answer(
                            question=question,
                            conversation_history=(
                                st.session_state.messages[:-1]
                            ),
                            response_style=st.session_state.response_style,
                            response_length=st.session_state.response_length,
                            top_k=st.session_state.top_k
                        )

                        st.markdown(answer)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                        st.session_state.question_count += 1
                        st.session_state.answer_count += 1

                    except Exception as e:

                        st.error(f"Error: {e}")

            st.rerun()

    st.markdown(
        '<div class="footer">IntelliDocs | Document Intelligence</div>',
        unsafe_allow_html=True
    )


# ==========================================
# PAGE 2: DOCUMENT KNOWLEDGE
# ==========================================

elif page == "📄 Document Knowledge":

    show_hero(
        "📄 Document Knowledge",
        "Manage your PDF documents and knowledge library."
    )

    st.markdown("### Your PDF Library")

    pdf_files = get_pdf_files()

    if not pdf_files:

        st.info("Upload PDFs using the sidebar.")

    else:

        st.write(f"Total documents: **{len(pdf_files)}**")

        for pdf in pdf_files:

            col1, col2 = st.columns([5, 2])

            with col1:
                st.markdown(f"📄 **{pdf.name}**")

            with col2:
                st.caption(
                    f"{pdf.stat().st_size / (1024 * 1024):.2f} MB"
                )

    st.divider()

    if st.button("Process / Rebuild all documents"):

        process_all_pdfs()


# ==========================================
# PAGE 3: SETTINGS
# ==========================================

elif page == "⚙️ Settings":

    show_hero(
        "⚙️ Settings",
        "Customize your IntelliDocs assistant."
    )

    st.markdown("### AI Preferences")

    st.selectbox(
        "Response Style",
        ["Friendly", "Professional", "Simple"],
        key="response_style"
    )

    st.selectbox(
        "Response Length",
        ["Short", "Medium", "Detailed"],
        key="response_length"
    )

    st.slider(
        "Number of PDF chunks",
        1, 10,
        key="top_k"
    )

    st.divider()

    st.markdown("### Conversation Management")

    if st.button("Clear Conversation"):

        clear_chat()
        st.success("Conversation cleared.")
        st.rerun()


# ==========================================
# PAGE 4: STATISTICS
# ==========================================

elif page == "📊 Session Statistics":

    show_hero(
        "📊 Session Statistics",
        "Your IntelliDocs activity."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Questions Asked",
            st.session_state.question_count
        )

        st.metric(
            "Assistant Answers",
            st.session_state.answer_count
        )

    with col2:

        st.metric(
            "PDF Documents",
            len(get_pdf_files())
        )

        st.metric(
            "Chat Messages",
            len(st.session_state.messages)
        )

    st.divider()

    st.markdown("### Uploaded Documents")

    for pdf in get_pdf_files():
        st.write("📄", pdf.name)

    st.markdown("### Recent Activity")

    for message in st.session_state.messages[-6:]:

        if message["role"] == "user":
            st.write("👤 **You:**", message["content"])
        else:
            st.write("🤖 **IntelliDocs:**", message["content"])
