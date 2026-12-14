import re
from collections.abc import Callable

from lambda_tutor.state import PracticeTask, TutorState, make_initial_state

MAX_CHARS = 1200
MAX_STEPS = 12
MAX_STEP_CHARS = 100
CUSTOM_TASK = "Своё уравнение"
PRACTICE_TASK = "Задача на закрепление"

TASKS = {
    "Линейное уравнение": ("2x + 3 = 11", "x = 4"),
    "Квадратное уравнение": ("x^2 - 5x + 6 = 0", "x = 2, x = 3"),
}

ERROR_LABELS = {
    "odz": "Потеря ОДЗ или посторонний корень",
    "non_equivalent": "Неравносильный переход",
    "sign": "Ошибка знака",
    "arithmetic": "Вычислительная ошибка",
}


def math_notation(text: str, *, practice: bool = False) -> bool:
    if practice:
        text = re.sub(r"(?:sqrt|log_[23])(?=\()", "", text)
    simple = re.sub(r"(?<=[x)])\^[234](?![0-9.])", "", text)
    return "**" not in text and bool(re.fullmatch(r"[0-9x+*/()=.,;<> \t-]+", simple))


def solution_steps(raw_steps: str) -> list[str]:
    return [line.strip() for line in raw_steps.splitlines() if line.strip()]


def get_feedback(
    task_name: str,
    raw_steps: str,
    invoke: Callable[[TutorState], TutorState],
    *,
    hint_level: int = 1,
    custom_task: str = "",
    practice_task: PracticeTask | None = None,
    previous_error_type: str | None = None,
) -> dict:
    if len(raw_steps) > MAX_CHARS:
        return {"input_error": f"Введите не больше {MAX_CHARS} символов."}

    steps = solution_steps(raw_steps)
    if not steps:
        return {"input_error": "Введите хотя бы один шаг решения."}
    if len(steps) > MAX_STEPS or any(len(step) > MAX_STEP_CHARS for step in steps):
        return {"input_error": f"До {MAX_STEPS} шагов по {MAX_STEP_CHARS} символов."}

    # The verifier uses SymPy's string parser. Limit browser input to
    # numeric notation and one variable, with bounded polynomial powers.
    for step in steps:
        if not math_notation(step, practice=task_name == PRACTICE_TASK):
            if task_name == PRACTICE_TASK:
                return {"input_error": "Введите шаги с x. Корни пишите как sqrt(...), логарифмы как log_2(...) или log_3(...), ответ к неравенству как x < число или x > число."}
            return {"input_error": "Используйте числа, переменную x и математические знаки. Степени записывайте как x^2, x^3 или x^4."}

    if task_name == PRACTICE_TASK and practice_task is not None:
        task, answer = practice_task["task"], practice_task["correct_answer"]
    elif task_name == CUSTOM_TASK:
        task, answer = custom_task.strip(), None
        sides = task.split("=")
        if (
            len(task) > MAX_STEP_CHARS
            or len(sides) != 2
            or any(not side.strip() for side in sides)
            or "x" not in task
            or any(char in task for char in ",;<>")
            or not math_notation(task)
        ):
            return {"input_error": "Введите уравнение с x и одним знаком равенства, до 100 символов."}
    else:
        task, answer = TASKS[task_name]

    initial = make_initial_state(task, steps, known_answer=answer)
    initial["hint_level"] = hint_level
    if previous_error_type is not None:
        initial["previous_error_type"] = previous_error_type
    try:
        result = invoke(initial)
    except Exception:
        return {"service_error": "Не удалось получить подсказку. Проверьте настройки модели и повторите попытку."}

    error_type = result["error_type"]
    feedback = {
        "error_type": error_type,
        "error_step": result["error_step"] if error_type != "none" else None,
        "hint": result["hint"],
    }
    if "practice_task" in result:
        feedback["practice_task"] = result["practice_task"]
    if result.get("practice_unavailable"):
        feedback["practice_unavailable"] = True
    return feedback
