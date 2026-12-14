from typing import TypedDict


class PracticeTask(TypedDict):
    task: str
    correct_answer: str


class TutorState(TypedDict, total=False):
    task: str
    steps: list[str]
    error_step: int | None
    error_type: str | None
    retrieved: list[dict]
    hint: str
    hint_level: int
    verification: dict
    known_answer: str | None
    previous_error_type: str | None
    practice_task: PracticeTask
    practice_unavailable: bool


def make_initial_state(task: str, steps: list[str], known_answer: str | None = None) -> TutorState:
    return {
        "task": task,
        "steps": steps,
        "error_step": None,
        "error_type": None,
        "retrieved": [],
        "hint": "",
        "hint_level": 0,
        "verification": {},
        "known_answer": known_answer,
    }
