import json

import pytest

from matching_agent import Command, build_agent
from resume_search import Candidate, ResumeIndex


def person(cid, name, skills, years):
    return Candidate(cid, name, years, tuple(skills), f"Name: {name}\nSkills: {', '.join(skills)}")


INDEX = ResumeIndex([person("C1", "John Shah", ["React", "TypeScript"], 5),
                     person("C2", "Jane Rao", ["React"], 5),
                     person("C3", "Sara Lee", ["Django"], 1)])
INTENTS = {
    "add django": {"action": "refine", "add_must": ["Django"], "remove": ["React", "TypeScript"]},
    "why john": {"action": "why", "names": ["Jane", "John"]},
    "screen": {"action": "screen"},
    "who is bob": {"action": "questions", "names": ["Bob"]},
    "bye": {"action": "done"},
}


def fake_llm(system, user):
    if system.startswith("TASK: extract"):
        return json.dumps({"must_have": ["React", "TypeScript"], "nice_to_have": [], "min_years": 3})
    if system.startswith("TASK: intent"):
        return json.dumps(INTENTS[user.rsplit("Message: ", 1)[1]])
    return json.dumps({"C1": "ok", "C2": "ok", "C3": "ok"})


def chat(*messages):
    agent, config = build_agent(fake_llm, INDEX), {"configurable": {"thread_id": "t"}}
    state = agent.invoke({"jd": "React developer"}, config)
    for message in messages:
        state = agent.invoke(Command(resume=message), config)
    return state


def test_first_run_ranks_and_pauses_for_feedback():
    state = chat()
    assert state["shortlist"] == ["C1", "C2", "C3"] and "__interrupt__" in state


def test_refinement_reranks_and_explains_changes():
    state = chat("add django")
    assert state["shortlist"][0] == "C3"
    assert "Sara Lee (C3) moved #3 -> #1" in state["reply"]


def test_why_puts_the_higher_ranked_first():
    reply = chat("why john")["reply"]
    assert reply.startswith("John Shah (C1) scores")
    assert "John Shah has 0, Jane Rao has 1 (TypeScript)" in reply


def test_screening_decisions():
    reply = chat("screen")["reply"]
    assert "John Shah (C1): HIRE" in reply and "Jane Rao (C2): BORDERLINE" in reply
    assert "Sara Lee (C3): NO HIRE" in reply


def test_unknown_name_does_not_crash():
    assert "don't know a candidate called 'Bob'" in chat("who is bob")["reply"]


def test_done_ends_the_graph():
    assert "__interrupt__" not in chat("bye")


def test_job_description_without_skills_is_rejected():
    empty = lambda system, user: json.dumps({"must_have": [], "nice_to_have": [], "min_years": 0})
    agent = build_agent(empty, INDEX)
    with pytest.raises(ValueError, match="No skills found"):
        agent.invoke({"jd": "Why did John rank higher?"}, {"configurable": {"thread_id": "e"}})
