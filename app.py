import streamlit as st

from agent import create_study_agent


st.set_page_config(page_title="Study & Research Assistant", page_icon="📚")
st.title("Study & Research Assistant")
st.caption("Explore a technical topic or paste code and an error to debug it.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

with st.sidebar:
    st.header("Study session")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.session_state.agent_messages = []
        st.rerun()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if "study_agent" not in st.session_state:
    try:
        st.session_state.study_agent = create_study_agent()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

topic = st.chat_input("Ask a study question or paste code and an error to debug...")
if topic:
    st.session_state.chat_history.append({"role": "user", "content": topic})
    st.session_state.agent_messages.append(("user", topic))

    with st.chat_message("user"):
        st.markdown(topic)

    with st.chat_message("assistant"):
        with st.spinner("Researching your topic..."):
            result = st.session_state.study_agent.invoke(
                {"messages": st.session_state.agent_messages}
            )
        st.session_state.agent_messages = result["messages"]
        answer = st.session_state.agent_messages[-1].text
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )
        st.markdown(answer)
