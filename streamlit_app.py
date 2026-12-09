import streamlit as st
import uuid

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# PAGE CONFIGURATION

st.set_page_config(
    page_title="AI & ML Educational Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS - DARK LUXURY

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080808, #151515);
    color: #F5F5F5;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #D4AF37 !important;
}

.subtitle {
    color: #AAAAAA;
    font-size: 16px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(120deg, #191919, #252015);
    border: 1px solid #8A7025;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #BBBBBB;
    font-size: 15px;
}

div[data-testid="stChatMessage"] {
    background-color: #171717;
    border: 1px solid #333333;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

.stChatInput textarea {
    background-color: #1B1B1B !important;
    color: white !important;
}

.stButton > button {
    background-color: #211D10;
    color: #E5C65A;
    border: 1px solid #8A7025;
    border-radius: 10px;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #D4AF37;
    color: black;
    border-color: #D4AF37;
}

section[data-testid="stSidebar"] {
    background-color: #101010;
    border-right: 1px solid #333333;
}

hr {
    border-color: #383838;
}

</style>
""", unsafe_allow_html=True)

# API CONFIGURATION

try:
    API_TOKEN = st.secrets["CLOUDFLARE_API_TOKEN"]
    ACCOUNT_ID = st.secrets["CLOUDFLARE_ACCOUNT_ID"]

except Exception:
    st.error("API credentials are missing. Configure them in Streamlit Secrets.")
    st.stop()


MODEL_ID = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

BASE_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{ACCOUNT_ID}/ai/v1"
)

llm = ChatOpenAI(
    model=MODEL_ID,
    openai_api_key=API_TOKEN,
    openai_api_base=BASE_URL,
    temperature=0.7,
    max_tokens=1024,
    streaming=True,
    timeout=60
)

# SYSTEM PROMPT

SYSTEM_PROMPT = """
You are an AI and Machine Learning Educational Assistant.

Your role is to help students understand:
- Python Programming and OOP.
- Machine Learning.
- Deep Learning.
- Artificial Neural Networks.
- CNN, RNN, and LSTM.
- Transformers and Attention Mechanisms.
- Natural Language Processing.
- Large Language Models.

Instructions:
1. Answer in the same language used by the user.
2. Support both Arabic and English.
3. Explain concepts clearly and simply.
4. Use practical examples whenever useful.
5. Organize long answers using headings and bullet points.
6. Provide code examples for programming questions when needed.
7. Politely guide unrelated questions back to your specialization.
8. Be friendly, patient, and professional.
9. Adapt explanations to the student's level.
11. Always use conversation history to understand follow-up questions.
12. Resolve references such as "it", "its", "they", and "this"
    using the previous conversation whenever possible.
13. Do not ask for clarification if the previous messages
    clearly identify the topic.
14. Maintain context across multiple questions in the same conversation.
"""

# LANGCHAIN CHAIN + MEMORY

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

chat_history_store = {}


def get_session_history(session_id: str):
    if session_id not in chat_history_store:
        chat_history_store[session_id] = InMemoryChatMessageHistory()

    return chat_history_store[session_id]


chatbot = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# SESSION STATE

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# SIDEBAR

with st.sidebar:

    st.markdown("## 🤖 AI Assistant")

    st.caption("Your bilingual learning companion")

    st.divider()

    if st.button("➕ New Chat", use_container_width=True):

        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.markdown("### About")

    st.write(
        "An educational chatbot for learning "
        "Artificial Intelligence, Machine Learning, "
        "Deep Learning, and Python."
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Model:** Llama 3.3 70B")
    st.write("**Provider:** Cloudflare Workers AI")
    st.write("**Framework:** LangChain")
    st.write("**Interface:** Streamlit")

    st.divider()

    st.caption("Supports Arabic 🇪🇬 and English 🇬🇧")

# MAIN HEADER

st.markdown("""
<div class="hero">
    <h1>🤖 AI & ML Educational Assistant</h1>
    <p>
        Your bilingual AI assistant for learning
        Artificial Intelligence, Machine Learning, and Programming.
    </p>
</div>
""", unsafe_allow_html=True)

# SUGGESTED QUESTIONS

st.markdown("### 💡 Explore Topics")

col1, col2, col3 = st.columns(3)

suggested_question = None

with col1:
    if st.button("🐍 Python & OOP", use_container_width=True):
        suggested_question = "Explain Python OOP and its four main principles."

with col2:
    if st.button("🧠 Machine Learning", use_container_width=True):
        suggested_question = "What is Machine Learning? Explain its main types."

with col3:
    if st.button("⚡ Transformers", use_container_width=True):
        suggested_question = "Explain how Transformers and Attention work."

# DISPLAY CHAT HISTORY

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# CHAT INPUT

user_input = st.chat_input(
    "Ask me about AI, ML, or Python..."
)

if suggested_question:
    user_input = suggested_question

# GENERATE STREAMING RESPONSE

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        try:

            response = st.write_stream(
                chatbot.stream(
                    {"input": user_input},
                    config={
                        "configurable": {
                            "session_id": st.session_state.session_id
                        }
                    }
                )
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as e:

            st.error("Something went wrong while generating the response.")
            st.caption(str(e))
