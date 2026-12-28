# Agentic Profile Matching

A LangGraph agent that reads a job description, ranks 100 resumes, explains the ranking and takes feedback.

## Setup (Windows PowerShell)

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .env.example .env        # then add your GEMINI_API_KEY
    python scripts/generate_resumes.py
    python cli.py

The first line you type is the job description. After the top 10 appears you can say, for example:
compare the top 3, why did X rank above Y, add Docker as a must-have, run the full screening,
write interview questions for C049, save, done.

## State machine

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parse_jd(parse_jd)
	extract_requirements(extract_requirements)
	search_resumes(search_resumes)
	rank_candidates(rank_candidates)
	generate_report(generate_report)
	human_feedback(human_feedback)
	act(act)
	__end__([<p>__end__</p>]):::last
	__start__ --> parse_jd;
	act --> human_feedback;
	extract_requirements --> search_resumes;
	generate_report --> human_feedback;
	human_feedback -.-> __end__;
	human_feedback -.-> act;
	human_feedback -.-> search_resumes;
	parse_jd --> extract_requirements;
	rank_candidates --> generate_report;
	search_resumes --> rank_candidates;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

`human_feedback` pauses the graph with `interrupt()`. `act` answers and returns to it; a refinement
goes back to `search_resumes` and reports how the ranking changed.

## How it works

- **State** (`AgentState`): conversation history, requirements, matches, per-candidate results and shortlist.
- **Division of work:** the LLM extracts requirements, classifies messages, analyses resumes and writes
  questions. Code calculates scores, order and hire decisions.
- **Order:** candidates with fewer unmet requirements come first, then by score (60 must-have, 20 experience,
  10 nice-to-have, 10 search relevance).
- **Decision:** no gaps = HIRE, one gap = BORDERLINE, otherwise NO HIRE.
- **Search:** BM25 and Gemini embeddings merged with reciprocal rank fusion.
- **Tools:** `agent_tools.py` (extract, compare, interview questions), `fs_tools.py` (file tools),
  `resume_search.py` (RAG search). The graph picks a tool from the classified intent.

## Tests

    python -m pytest -q

Tests use a scripted LLM, so they need no API key. `tests/test_scenarios.py` holds six conversation flows.
They check the graph and the rules, not how well Gemini understands a message.

## Limitations

- The resumes are synthetic and follow one format (`Name:`, `Years of experience:`, `Skills:`).
- Skills match by exact name (case ignored), so "ReactJS" does not match "React".
- Conversation memory lasts until the program closes.
