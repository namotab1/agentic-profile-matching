"""Create 100 synthetic resumes in workspace/resumes/ (same output on every run)."""
import random
import sys
from pathlib import Path

FIRST = ["John", "Jane", "Aarav", "Priya", "Rahul", "Neha", "Vikram", "Sara", "David", "Meera"]
LAST = ["Shah", "Patel", "Smith", "Iyer", "Khan", "Brown", "Mehta", "Das", "Lee", "Rao"]
ROLES = {
    "Frontend Developer": ["React", "JavaScript", "TypeScript", "HTML", "CSS", "Redux", "Next.js", "Docker"],
    "Backend Developer": ["Python", "Django", "FastAPI", "PostgreSQL", "Redis", "Docker", "REST APIs"],
    "Full Stack Developer": ["React", "Node.js", "JavaScript", "MongoDB", "Docker", "Python", "AWS", "TypeScript"],
    "Data Engineer": ["Python", "SQL", "Spark", "Airflow", "Kafka", "AWS", "PostgreSQL"],
}
WORK = ["built a customer dashboard", "cut page or API response time", "led a migration",
        "automated the release process", "built an internal admin tool", "fixed recurring production bugs"]
RESULTS = ["used by 40 support staff", "reducing load time by 35%", "with tests added to CI",
           "serving 10,000 monthly users", "saving the team 5 hours a week", "with no downtime"]
OUT = Path(__file__).resolve().parents[1] / "workspace" / "resumes"


def generate(out: Path = OUT, seed: int = 42) -> int:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    names = [f"{f} {l}" for f in FIRST for l in LAST]
    for number, name in enumerate(names, start=1):
        role = rng.choice(list(ROLES))
        skills = rng.sample(ROLES[role], rng.randint(3, 6))
        years = rng.randint(0, 10)
        text = (f"Name: {name}\nTitle: {role}\nYears of experience: {years}\n"
                f"Skills: {', '.join(skills)}\n\nSummary\n{role} who has shipped projects using "
                f"{skills[0]} and {skills[1]}.\n\nProjects\n")
        # One project per pair of skills, so the analysis has concrete evidence to cite.
        for start in range(0, len(skills), 2):
            used = " and ".join(skills[start:start + 2])
            text += f"- {rng.choice(WORK).capitalize()} using {used}, {rng.choice(RESULTS)}.\n"
        (out / f"C{number:03d}.txt").write_text(text, encoding="utf-8")
    return len(names)


if __name__ == "__main__":
    print(f"Wrote {generate()} resumes to {OUT}", file=sys.stdout)
