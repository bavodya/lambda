import streamlit as st

from lambda_tutor.demo import (
    CUSTOM_TASK, ERROR_LABELS, MAX_CHARS, MAX_STEP_CHARS, MAX_STEPS, PRACTICE_TASK, TASKS,
    get_feedback, solution_steps,
)


@st.cache_resource
def tutor_graph():
    from lambda_tutor.graph import build_graph

    return build_graph()


def invoke(state):
    return tutor_graph().invoke(state)


def clear_solution():
    st.session_state.pop("solution_steps", None)
    st.session_state.pop("attempt", None)


def open_practice(task):
    st.session_state.active_practice = task
    st.session_state.task_name = PRACTICE_TASK
    clear_solution()


st.title("Lambda")
active_practice = st.session_state.get("active_practice")
task_options = [*TASKS, CUSTOM_TASK]
if active_practice:
    task_options.append(PRACTICE_TASK)
task_name = st.selectbox("Задача", task_options, key="task_name", on_change=clear_solution)
custom_task = ""
practice_task = active_practice if task_name == PRACTICE_TASK else None
if task_name == CUSTOM_TASK:
    custom_task = st.text_input("Уравнение", max_chars=MAX_STEP_CHARS)
elif practice_task:
    st.text(practice_task["task"])
else:
    st.text(f"Решите уравнение {TASKS[task_name][0]}")

task_key = (task_name, practice_task["task"] if practice_task else custom_task.strip())
attempt = st.session_state.get("attempt")
if attempt and attempt["task"] != task_key:
    attempt = None
    st.session_state.pop("attempt", None)

profile = st.session_state.setdefault("profile", {"attempts": 0, "errors": {}})
can_continue = (
    attempt is not None
    and attempt["feedback"]["error_type"] != "none"
    and attempt["level"] < 3
)

with st.form("solution"):
    steps = st.text_area(
        "Решение — один шаг на строку",
        max_chars=MAX_CHARS,
        key="solution_steps",
        help=(
            "Корни: sqrt(...). Логарифмы: log_2(...) или log_3(...). "
            "Ответ к неравенству: x < число или x > число."
            if practice_task else
            f"До {MAX_STEPS} шагов. Используйте x и математическую запись без пояснений."
        ),
    )
    submitted = st.form_submit_button("Получить подсказку")
    next_hint = st.form_submit_button("Более конкретная подсказка", disabled=not can_continue)

message = None
if submitted or next_hint:
    current_steps = solution_steps(steps)
    same_attempt = attempt is not None and current_steps == attempt["steps"]
    retry_practice = same_attempt and attempt["feedback"].get("practice_unavailable")
    if not same_attempt or next_hint or retry_practice:
        level = attempt["level"] + 1 if same_attempt and next_hint else 1
        previous_error = attempt.get("previous_error") if attempt else None
        with st.spinner("Готовим подсказку…"):
            feedback = get_feedback(
                task_name, steps, invoke,
                hint_level=level,
                custom_task=custom_task,
                practice_task=practice_task,
                previous_error_type=previous_error,
            )
        if "input_error" in feedback or "service_error" in feedback:
            message = feedback
        else:
            error_type = feedback["error_type"]
            if error_type != "none":
                previous_error = error_type
            elif "practice_task" in feedback:
                previous_error = None
            st.session_state.attempt = {
                "task": task_key, "steps": current_steps, "level": level,
                "feedback": feedback, "previous_error": previous_error,
            }
            if not same_attempt:
                profile["attempts"] += 1
                if error_type != "none":
                    errors = profile["errors"]
                    errors[error_type] = errors.get(error_type, 0) + 1
            st.rerun()

if message:
    if "input_error" in message:
        st.warning(message["input_error"])
    else:
        st.error(message["service_error"])
elif attempt and solution_steps(steps) == attempt["steps"]:
    feedback = attempt["feedback"]
    if feedback["error_type"] == "none":
        st.info("Диагност не нашёл ошибки.")
    else:
        label = ERROR_LABELS[feedback["error_type"]]
        st.text(f"Шаг {feedback['error_step']} · {label} · L{attempt['level']}")
    st.text(feedback["hint"])
    if "practice_task" in feedback:
        follow_up = feedback["practice_task"]
        st.subheader("Задача на закрепление")
        st.text(follow_up["task"])
        st.button("Решить задачу на закрепление", on_click=open_practice, args=(follow_up,))
    elif feedback.get("practice_unavailable"):
        st.info("Задача на закрепление пока недоступна. Можно отправить решение ещё раз.")

if profile["attempts"]:
    with st.expander("Профиль ученика за эту сессию"):
        st.text(f"Попыток: {profile['attempts']}")
        for error_type, count in profile["errors"].items():
            st.text(f"{ERROR_LABELS[error_type]}: {count}")
