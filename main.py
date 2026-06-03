from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-1.5-flash")


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    search_results: str
    report: str
    steps_taken: int


def research_node(state: ResearchState) -> dict:
    question = state["messages"][-1].content
    print(f"\n[research_node] searching for: {question}")
    result = f"Search results for '{question}': Found relevant info about the topic..."
    return {
        "search_results": result,
        "steps_taken": state.get("steps_taken", 0) + 1
    }


def llm_node(state: ResearchState) -> dict:
    question = state["messages"][-1].content
    context = state.get("search_results", "")
    print(f"\n[llm_node] generating answer...")

    prompt = f"""You are a research assistant.
Context from search: {context}
Question: {question}
Give a detailed answer based on the context."""

    response = model.generate_content(prompt)
    return {
        "messages": [AIMessage(content=response.text)],
        "report": response.text
    }


def should_research_or_end(state: ResearchState) -> str:
    steps = state.get("steps_taken", 0)
    if steps >= 2:
        print("\n[router] enough research — ending")
        return "end"
    if not state.get("search_results"):
        print("\n[router] no results yet — researching")
        return "research"
    print("\n[router] have results — generating answer")
    return "answer"


def build_research_agent():
    graph = StateGraph(ResearchState)

    graph.add_node("research", research_node)
    graph.add_node("answer", llm_node)

    graph.set_entry_point("research")

    graph.add_conditional_edges(
        "research",
        should_research_or_end,
        {
            "research": "research",
            "answer": "answer",
            "end": END
        }
    )

    graph.add_edge("answer", END)

    checkpointer = InMemorySaver()  # fixed — no SqliteSaver

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["answer"]
    )


if __name__ == "__main__":
    app = build_research_agent()
    config = {"configurable": {"thread_id": "research-1"}}

    print("=== Starting research agent ===")
    result = app.invoke(
        {"messages": [HumanMessage(content="What is LangGraph?")]},
        config=config
    )

    print("\n=== Agent paused — ready to answer ===")
    print("Search results found:", result["search_results"][:100])

    approval = input("\nApprove and generate answer? (y/n): ")

    if approval == "y":
        final = app.invoke(None, config=config)
        print("\n=== FINAL REPORT ===")
        print(final["report"])
    else:
        print("Cancelled.")