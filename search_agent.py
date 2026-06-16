from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain_core.messages import ToolMessage,SystemMessage

load_dotenv()

search= TavilySearch(max_results=4)
tools =[search]

llm= ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

SYSTEM = SystemMessage(content="You are a research agent.When asked about anything current, factual or beyond your knowledge, USE the search tool.After searching answer concisely and cite the source URLS you used")

def agent(state: State) -> str:
    return {"messages":[llm_with_tools.invoke([SYSTEM]+state["messages"])]}

def tool_node(state:State):
    last = state["messages"][-1]
    results=[]
    for call in last.tool_calls:
        args = {k: v for k, v in call["args"].items() if k not in ("time_range", "start_published_date", "end_published_date")}
        output = search.invoke(args)
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": results}


def route(state: State) -> str:
    return "tools" if state["messages"][-1].tool_calls else END

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route)
builder.add_edge("tools", "agent")
graph = builder.compile()
if __name__ == "__main__":
    print("Research Assistant (type 'quit' to exit)\n" + "-" * 40)
    history = []
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input or user_input.lower() in ("quit", "exit"):
            break

        history.append(("user", user_input))
        result = graph.invoke({"messages": history})

        # grab only the final AI reply
        ai_reply = next(
            m for m in reversed(result["messages"])
            if m.type == "ai" and not m.tool_calls
        )
        print(f"\nAssistant: {ai_reply.content}")

        # keep full history for next turn
        history = [(m.type, m.content) if m.type in ("human", "ai") else m
                   for m in result["messages"]]
