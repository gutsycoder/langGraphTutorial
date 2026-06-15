from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph , START,END
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

class State(TypedDict):
    topic: str
    questions: str
    research: str
    summary: str

def generate_questions(state: State) -> str:
    prompt = f"Generate 3 sharp questions about the topic '{state['topic']}. Just the questions,numbered"
    response = llm.invoke(prompt)
    print("\n===STEP 1: Questions generated ===\n",response.content)
    return {"questions": response.content}

def do_research(state: State) -> str:
    prompt = f"Answer these questions concisely:\n{state['questions']}"
    response = llm.invoke(prompt)
    print("\n===STEP 2: Research done ===\n",response.content)
    return {"research": response.content}

def synthesize(state: State) -> str:
    prompt = f"Write a tight 3-sentence summary based on the research:\n{state['research']}"
    response = llm.invoke(prompt)
    print("\n===STEP 3: Final Summary ===\n",response.content)
    return {"summary": response.content}

builder = StateGraph(State)
builder.add_node("generate_questions", generate_questions)
builder.add_node("do_research", do_research)
builder.add_node("synthesize", synthesize)
builder.add_edge(START, "generate_questions")
builder.add_edge("generate_questions", "do_research")
builder.add_edge("do_research", "synthesize")
builder.add_edge("synthesize", END) 
graph = builder.compile()
print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    result = graph.invoke({"topic": "The impact of AI on education"})
    print("\n===FINAL RESULT===\n")
    print("Summary:", result["summary"])

