import re
from collections.abc import Callable

from lambda_tutor.state import TutorState, make_initial_state

MAX_CHARS = 1200
MAX_STEPS = 12
MAX_STEP_CHARS = 100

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


def get_feedback(
    task_name: str, raw_steps: str, invoke: Callable[[TutorState], TutorState]
) -> dict:
    if len(raw_steps) > MAX_CHARS:
        return {"input_error": f"Введите не больше {MAX_CHARS} символов."}

    steps = [line.strip() for line in raw_steps.splitlines() if line.strip()]
    if not steps:
        return {"input_error": "Введите хотя бы один шаг решения."}
    if len(steps) > MAX_STEPS or any(len(step) > MAX_STEP_CHARS for step in steps):
        return {"input_error": f"До {MAX_STEPS} шагов по {MAX_STEP_CHARS} символов."}

    # The verifier uses SymPy's string parser. Limit browser input to
    # numeric notation and one variable, with bounded polynomial powers.
    for step in steps:
        simple = re.sub(r"(?<=[x)])\^[234](?![0-9.])", "", step)
        if "**" in step or not re.fullmatch(r"[0-9x+*/()=.,;<> \t-]+", simple):
            return {"input_error": "Используйте числа, переменную x и математические знаки. Степени записывайте как x^2, x^3 или x^4."}

    task, answer = TASKS[task_name]
    try:
        result = invoke(make_initial_state(task, steps, known_answer=answer))
    except Exception:
        return {"service_error": "Не удалось получить подсказку. Проверьте настройки модели и повторите попытку."}

    error_type = result["error_type"]
    return {
        "error_type": error_type,
        "error_step": result["error_step"] if error_type != "none" else None,
        "hint": result["hint"],
    }
