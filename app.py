import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_json_chat_agent
from langchain.callbacks import StreamlitCallbackHandler
from langchain_community.tools import (
    ArxivQueryRun,
    DuckDuckGoSearchRun,
    WikipediaQueryRun,
)
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq


# Load the shared project .env even when Streamlit starts from this subdirectory.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Search tools with enough content for the LLM to produce a useful answer.
web_search = DuckDuckGoSearchRun(
    name="web_search",
    description=(
        "Use for current or time-sensitive information, especially today's weather, "
        "news, prices, recent events, and anything described as latest."
    ),
)
arxiv = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=800)
)
wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=800)
)
tools = [web_search, arxiv, wiki]

agent_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a reliable search assistant.

Available tools:
{tools}

Valid tool names: {tool_names}

Routing rules:
- For today/current/latest/weather/news/prices/recent events, MUST use web_search.
- Use wikipedia for stable general knowledge.
- Use arxiv for academic papers and scientific research.
- Use only the most relevant tool first. Do not repeatedly call unrelated tools.
- If results are missing, stale, conflicting, or insufficient, say that clearly.
- For weather, include location, conditions, temperature, and rain chance when found.

Return exactly one fenced JSON object.
To call a tool:
```json
{{"action": "tool name", "action_input": "precise search query"}}
```
To answer:
```json
{{"action": "Final Answer", "action_input": "clear, concise answer"}}
```""",
        ),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)


def get_agent_history() -> list:
    """Return summarized history plus recent verbatim turns for the agent."""
    history = []
    if st.session_state.history_summary:
        history.append(
            SystemMessage(
                content=(
                    "Summary of the earlier conversation: "
                    f"{st.session_state.history_summary}"
                )
            )
        )

    for message in st.session_state.messages[-6:]:
        if message["role"] == "user":
            history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            history.append(AIMessage(content=message["content"]))
    return history


def summarize_history_if_needed(llm, trigger: int = 12, keep_recent: int = 6) -> None:
    """Incrementally summarize older turns without losing the visible chat."""
    messages = st.session_state.messages
    if len(messages) <= trigger:
        return

    cutoff = len(messages) - keep_recent
    start = st.session_state.summarized_count
    if cutoff <= start:
        return

    new_older_messages = messages[start:cutoff]
    transcript = "\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in new_older_messages
    )
    summary_response = llm.invoke(
        "Update the conversation summary using the previous summary and new messages. "
        "Preserve user preferences, locations, key facts, and unresolved questions. "
        "Be concise.\n\n"
        f"Previous summary:\n{st.session_state.history_summary or 'None'}\n\n"
        f"New messages:\n{transcript}"
    )
    st.session_state.history_summary = summary_response.content
    st.session_state.summarized_count = cutoff


def direct_search_fallback(question: str, llm) -> str:
    """Guarantee a useful web-search attempt if agent routing/parsing fails."""
    results = web_search.invoke(question)
    return llm.invoke(
        "Answer the user's question using only these web search results. "
        "For weather, state that web snippets may not be real-time and avoid inventing "
        "missing values. If the results are insufficient, say so clearly.\n\n"
        f"Question: {question}\n\nSearch results:\n{results}"
    ).content


st.title("🔎 Groq Search Assistant")
st.write("Ask about current weather, recent news, general knowledge, or research papers.")

st.sidebar.title("Settings")
entered_api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")
api_key = entered_api_key or os.getenv("GROQ_API_KEY")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi, I'm a chatbot that can search the web. How can I help?",
        }
    ]
if "history_summary" not in st.session_state:
    st.session_state.history_summary = ""
if "summarized_count" not in st.session_state:
    st.session_state.summarized_count = 1

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

if not api_key:
    st.warning("Add GROQ_API_KEY to the project .env file or enter it in the sidebar.")
    st.stop()

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.1-8b-instant",
    temperature=0,
    streaming=True,
)
agent = create_json_chat_agent(llm, tools, agent_prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    max_iterations=4,
    verbose=False,
)

if user_prompt := st.chat_input(
    placeholder="Can you explain today's weather in Bangalore?"
):
    history_for_agent = get_agent_history()
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    st.chat_message("user").write(user_prompt)

    with st.chat_message("assistant"):
        callback = StreamlitCallbackHandler(
            st.container(), expand_new_thoughts=False
        )
        try:
            result = agent_executor.invoke(
                {"input": user_prompt, "chat_history": history_for_agent},
                config={"callbacks": [callback]},
            )
            response = result["output"]
            if response.startswith("Agent stopped"):
                response = direct_search_fallback(user_prompt, llm)
        except Exception:
            response = direct_search_fallback(user_prompt, llm)

        st.write(response)
        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )
        summarize_history_if_needed(llm)

if st.session_state.history_summary:
    with st.sidebar.expander("Conversation memory"):
        st.write(st.session_state.history_summary)

