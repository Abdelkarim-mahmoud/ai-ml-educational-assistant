import streamlit as st
import requests
import json
import uuid

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI & ML Educational Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS - DARK LUXURY
# ==========================================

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
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #D4AF37 !important;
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


# ==========================================
# API CONFIGURATION
# ==========================================

try:
    API_TOKEN = st.secrets["CLOUDFLARE_API_TOKEN"]
    ACCOUNT_ID = st.secrets["CLOUDFLARE_ACCOUNT_ID"]

except Exception:
    st.error(
        "API credentials are missing. "
        "Please configure them in Streamlit Secrets."
    )
    st.stop()


MODEL_ID = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{ACCOUNT_ID}/ai/v1/chat/completions"
)


# ==========================================
# SYSTEM PROMPT
# ==========================================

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
- Large Language Models (LLMs).

Instructions:

1. Answer in the same language used by the user.
2. Support both Arabic and English.
3. Explain concepts clearly and simply.
4. Use practical examples whenever useful.
5. Organize long answers using headings and bullet points.
6. Provide code examples for programming questions when needed.
7. Be friendly, patient, and professional.
8. Adapt explanations to the student's level.
9. Use the conversation history to understand follow-up questions.
10. Resolve references such as "it", "its", "they", and "this"
    using previous messages whenever possible.
11. Do not ask for clarification if previous messages
    clearly identify the topic.
12. Maintain context across multiple questions in the same conversation.
13. If a question is unrelated to AI, ML, or programming,
    politely guide the user back to your specialization.

Your goal is to make complex technical concepts easy to understand.
"""


# ==========================================
# LANGCHAIN PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])


# ==========================================
# CONVERSATION MEMORY
# ==========================================

# Each session has its own independent conversation history.

chat_history_store = {}


def get_session_history(session_id):

    if session_id not in chat_history_store:
        chat_history_store[session_id] = InMemoryChatMessageHistory()

    return chat_history_store[session_id]


# ==========================================
# STREAM CONTENT EXTRACTION
# ==========================================

def extract_text(content):
    """
    Safely extract text from different content formats.
    """

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        result = []

        for item in content:

            if isinstance(item, str):
                result.append(item)

            elif isinstance(item, dict):

                text_part = item.get("text")

                if isinstance(text_part, str):
                    result.append(text_part)

        return "".join(result)

    return ""


# ==========================================
# CLOUDFLARE STREAMING FUNCTION
# ==========================================

def stream_cloudflare_response(messages):

    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024,
        "stream": True
    }

    response_text_received = False

    try:

        with requests.post(
            API_URL,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(15, 180)
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines(decode_unicode=True):

                if not line:
                    continue

                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="ignore")

                line = line.strip()

                if not line.startswith("data:"):
                    continue

                data = line[len("data:"):].strip()

                if data == "[DONE]":
                    break

                try:
                    event = json.loads(data)

                except json.JSONDecodeError:
                    continue

                if event.get("error"):
                    raise RuntimeError(str(event["error"]))

                choices = event.get("choices", [])

                if not choices:
                    continue

                delta = choices[0].get("delta", {})

                content = extract_text(delta.get("content"))

                if content:

                    response_text_received = True

                    yield content

        if not response_text_received:
            raise RuntimeError(
                "The API returned an empty response. Please try again."
            )

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "The request timed out. Please try again."
        )

    except requests.exceptions.HTTPError as error:

        error_details = ""

        try:
            error_details = response.text[:1000]
        except Exception:
            pass

        raise RuntimeError(
            f"Cloudflare API error: {error}\n{error_details}"
        )

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Connection error: {error}"
        )


# ==========================================
# SESSION STATE
# ==========================================

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR
# ==========================================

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

    st.markdown("### Features")

    st.write("🧠 Conversation Memory")
    st.write("⚡ Real-time Streaming")
    st.write("🌍 Arabic & English")

    st.divider()

    st.caption("AI & ML Educational Assistant")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🤖 AI & ML Educational Assistant</h1>

    <p>
        Your bilingual AI assistant for learning
        Artificial Intelligence, Machine Learning,
        Deep Learning, and Programming.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# SUGGESTED QUESTIONS
# ==========================================

st.markdown("### 💡 Explore Topics")

col1, col2, col3 = st.columns(3)

suggested_question = None

with col1:

    if st.button("🐍 Python & OOP", use_container_width=True):

        suggested_question = (
            "Explain Python OOP and its four main principles."
        )

with col2:

    if st.button("🧠 Machine Learning", use_container_width=True):

        suggested_question = (
            "What is Machine Learning? Explain its main types."
        )

with col3:

    if st.button("⚡ Transformers", use_container_width=True):

        suggested_question = (
            "Explain how Transformers and Attention work."
        )


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

user_input = st.chat_input(
    "Ask me about AI, ML, or Python..."
)

if suggested_question:
    user_input = suggested_question


# ==========================================
# GENERATE RESPONSE WITH MEMORY + STREAMING
# ==========================================

if user_input:

    session_id = st.session_state.session_id

    history = get_session_history(session_id)

    # Build the prompt using LangChain and previous messages.

    formatted_messages = prompt.format_messages(
        history=history.messages,
        input=user_input
    )

    # Convert LangChain messages to Cloudflare API format.

    api_messages = []

    for message in formatted_messages:

        if message.type == "system":
            role = "system"

        elif message.type == "human":
            role = "user"

        elif message.type == "ai":
            role = "assistant"

        else:
            continue

        api_messages.append({
            "role": role,
            "content": extract_text(message.content)
        })

    # Display user message.

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate and display the answer progressively.

    with st.chat_message("assistant"):

        try:

            full_response = st.write_stream(
                stream_cloudflare_response(api_messages)
            )

            # Save messages to LangChain memory only
            # after the response finishes successfully.

            history.add_user_message(user_input)
            history.add_ai_message(full_response)

            # Save messages for Streamlit display.

            st.session_state.messages.append({
                "role": "user",
                "content": user_input
            })

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as error:

            st.error(
                "Something went wrong while generating the response."
            )

            st.caption(str(error))
