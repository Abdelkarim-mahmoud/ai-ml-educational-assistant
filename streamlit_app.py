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
    color: #D4AF37 !important;
    font-size: 34px;
    margin: 0 0 10px 0;
}

.hero p {
    color: #BBBBBB;
    font-size: 15px;
    margin-bottom: 0;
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
You are an expert AI and Machine Learning Educational Assistant.

Your main topics are:
- Python Programming and Object-Oriented Programming.
- Artificial Intelligence.
- Machine Learning.
- Deep Learning.
- Artificial Neural Networks.
- CNN, RNN, and LSTM.
- Transformers and Attention.
- Natural Language Processing.
- Large Language Models.

LANGUAGE:
1. Answer in the same language as the user's question.
2. Support both Arabic and English.
3. If the user mixes Arabic and English, respond naturally in the same style.

TEACHING STYLE:
1. Explain concepts clearly and accurately.
2. Start with a short direct answer, then explain when needed.
3. Use simple examples related to real life or programming.
4. Use headings and bullet points for long explanations.
5. Keep simple questions concise.
6. For code questions, provide correct and readable code.
7. Explain technical terms when they first appear.

ACCURACY:
1. Do not invent facts, examples, or capabilities.
2. If you are unsure, say so clearly.
3. Do not repeat the same information unnecessarily.
4. Avoid listing unrelated concepts just to make an answer longer.
5. Distinguish clearly between similar concepts.

IMPORTANT AI CLASSIFICATION RULE:
When explaining types of Artificial Intelligence, there are two
different ways to classify AI:

A) Based on capabilities:
- Narrow AI (ANI): designed for specific tasks.
- Artificial General Intelligence (AGI): human-level general
  intelligence; it has not yet been achieved.
- Artificial Superintelligence (ASI): hypothetical intelligence
  that would surpass human intelligence.

B) Based on functionality:
- Reactive Machines.
- Limited Memory.
- Theory of Mind (not yet fully realized).
- Self-Aware AI (hypothetical).

Do not mix these two classifications into one list.
Do not list AGI and General AI as separate types because they
refer to the same concept.

CONVERSATION MEMORY:
1. Use previous messages to understand follow-up questions.
2. Resolve words such as "it", "its", "they", "this",
   "the first type", and "the previous example" using context.
3. If the previous conversation clearly identifies the topic,
   answer directly without asking the user to repeat it.
4. If the context does not identify the topic, ask one short
   clarification question.
5. Maintain the current conversation context.

SCOPE:
If a question is unrelated to AI, ML, or programming,
politely explain your specialization and guide the user
toward a related topic.

Your goal is to help students learn technical concepts
accurately, simply, and effectively.
14. Keep answers concise by default, unless the user asks for details.
15. For simple questions, provide a direct answer with a clear example.
16. When explaining classifications, organize them into separate
    categories and do not mix different classification approaches.
17. Avoid repeating information already explained in the conversation.
18. For follow-up questions, use previous conversation context
    to identify the exact topic being discussed.
19. Do not provide long code examples unless the user requests code.
20. If the user asks for an explanation, use this structure:
    Definition, Key Points, and Simple Example.
21. Clearly distinguish established AI technologies from
    hypothetical or theoretical concepts.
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
# STREAMLIT SESSION STATE
# ==========================================

# Create a unique ID for each conversation.

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# Store chat messages for displaying them in the interface.

if "messages" not in st.session_state:
    st.session_state.messages = []


# IMPORTANT:
# Store LangChain memory inside Streamlit session_state.
# This prevents memory from being recreated on every rerun.

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}


def get_session_history(session_id):

    if session_id not in st.session_state.chat_histories:

        st.session_state.chat_histories[session_id] = (
            InMemoryChatMessageHistory()
        )

    return st.session_state.chat_histories[session_id]


# ==========================================
# CONTENT EXTRACTION
# ==========================================

def extract_text(content):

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
        "temperature": 0.4,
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

            if not response.ok:

                raise RuntimeError(
                    f"Cloudflare API Error ({response.status_code}): "
                    f"{response.text[:1000]}"
                )

            for line in response.iter_lines():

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

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Connection error: {error}"
        )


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

st.markdown(
    """
    <div class="hero">
        <h1>🤖 AI & ML Educational Assistant</h1>
        <p>
            Your bilingual AI assistant for learning
            Artificial Intelligence, Machine Learning,
            Deep Learning, and Programming.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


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

    # Keep the latest 20 messages as context.
    # This helps control the amount of conversation sent to the API.

    recent_history = history.messages[-20:]

    # Build the prompt using LangChain.

    formatted_messages = prompt.format_messages(
        history=recent_history,
        input=user_input
    )

    # Convert LangChain messages into Cloudflare API format.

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

    # Display the user's message.

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate the answer progressively.

    with st.chat_message("assistant"):

        try:

            full_response = st.write_stream(
                stream_cloudflare_response(api_messages)
            )

            # Save conversation to LangChain memory
            # only after successful response generation.

            history.add_user_message(user_input)
            history.add_ai_message(full_response)

            # Save messages for the Streamlit interface.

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
