import streamlit as st

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
# Page Configuration

st.set_page_config(
    page_title="AI & ML Educational Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI & ML Educational Assistant")
st.caption("Your bilingual AI assistant for learning AI, ML, and Programming.")

# System Prompt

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
3. Explain concepts in a clear, simple, educational way.
4. Use practical examples whenever useful.
5. Organize long answers using headings and bullet points.
6. For programming questions, provide code examples when needed.
7. If the user asks something unrelated to AI, ML, or programming,
   politely explain your specialization.
8. Be friendly, patient, and professional.
9. Adapt explanations to the student's level.

Your goal is to make complex technical concepts easy to understand.
"""
# Cloudflare API Configuration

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

BASE_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{ACCOUNT_ID}/ai/v1"
)
# Initialize Llama Model

@st.cache_resource
def load_model():

    return ChatOpenAI(
        model=MODEL_ID,
        openai_api_key=API_TOKEN,
        openai_api_base=BASE_URL,
        temperature=0.7,
        max_tokens=1024,
        streaming=True,
        timeout=60
    )

llm = load_model()

# LangChain Prompt Template

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Conversation Memory

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display Previous Messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input & Streaming Response

user_input = st.chat_input("Ask me about AI, ML, or Python...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Prepare conversation prompt
    formatted_messages = prompt.format_messages(
        history=st.session_state.chat_history,
        input=user_input
    )

    # Generate streaming response
    with st.chat_message("assistant"):

        response_placeholder = st.empty()
        full_response = ""

        try:
            for chunk in llm.stream(formatted_messages):

                if chunk.content:
                    full_response += chunk.content
                    response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

            # Save conversation in memory
            st.session_state.chat_history.append(
                HumanMessage(content=user_input)
            )

            st.session_state.chat_history.append(
                AIMessage(content=full_response)
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
