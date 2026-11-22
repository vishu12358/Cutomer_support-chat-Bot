import streamlit as st

from chatbot import SupportBot

st.set_page_config(
    page_title="Customer Support Bot",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def load_bot():
    return SupportBot()


try:
    bot = load_bot()
except FileNotFoundError as error:
    st.error(str(error))
    st.code("python train.py")
    st.stop()

st.title("💬 Customer Support Bot")
st.caption("A conversational NLP project using machine learning.")

with st.sidebar:
    st.header("Demo information")
    st.write(
        "Ask about order tracking, cancellations, returns, "
        "refunds, payments, or account access."
    )

    st.write("**Demo order IDs**")
    st.code("ORD1001\nORD1002\nORD1003")

    st.info(
        "Order records and store policies are fictional. "
        "This demo does not modify orders or contact live agents."
    )

    show_details = st.checkbox("Show model details")

    if st.button("Start a new conversation"):
        st.session_state.messages = []
        st.session_state.conversation = {}
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation" not in st.session_state:
    st.session_state.conversation = {}

if not st.session_state.messages:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                "Hello! How can I help you today? "
                "Try asking: 'Where is my order?'"
            ),
        }
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if show_details and "intent" in message:
            st.caption(
                f"Intent: {message['intent']} | "
                f"Model score: {message['confidence']:.2f}"
            )

if prompt := st.chat_input("Type your support question..."):
    with st.chat_message("user"):
        st.write(prompt)

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    response, intent, confidence = bot.reply(
        prompt,
        st.session_state.conversation,
    )

    with st.chat_message("assistant"):
        st.write(response)

        if show_details:
            st.caption(
                f"Intent: {intent} | Model score: {confidence:.2f}"
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "intent": intent,
            "confidence": confidence,
        }
    )