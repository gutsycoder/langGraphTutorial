# LangGraph Learning Project

A simple LangGraph pipeline that takes a topic, generates research questions, researches them, and produces a summary — all using Google Gemini.

## Graph Flow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
        __start__([<p>__start__</p>]):::first
        generate_questions(generate_questions)
        do_research(do_research)
        synthesize(synthesize)
        __end__([<p>__end__</p>]):::last
        __start__ --> generate_questions;
        do_research --> synthesize;
        generate_questions --> do_research;
        synthesize --> __end__;
        classDef default fill:#f2f0ff,line-height:1.2
        classDef first fill-opacity:0
        classDef last fill:#bfb6fc
```

## What it does

1. **generate_questions** — generates 3 sharp questions about the given topic
2. **do_research** — answers each question concisely
3. **synthesize** — writes a tight 3-sentence summary from the research

## Setup

```bash
# Create and activate virtual environment
python -m venv env
env\Scripts\activate  # Windows

# Install dependencies
pip install langgraph langchain-google-genai python-dotenv
```

## Configuration

Create a `.env` file:

```
GOOGLE_API_KEY=your_api_key_here
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).

## Run

```bash
python main.py
```

## Tech Stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — graph-based agent orchestration
- [LangChain Google GenAI](https://python.langchain.com/docs/integrations/chat/google_generative_ai/) — Gemini integration
- Model: `gemini-2.5-flash-lite` (fast, free tier)
