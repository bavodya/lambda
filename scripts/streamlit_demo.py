import streamlit as st

from lambda_tutor.demo import ERROR_LABELS, MAX_CHARS, MAX_STEPS, TASKS, get_feedback


@st.cache_resource
def tutor_graph():
    from lambda_tutor.graph import build_graph

    return build_graph()


def invoke(state):
    return tutor_graph().invoke(state)


st.title("Lambda")
task_name = st.selectbox("Задача", list(TASKS))
st.text(f"Решите уравнение {TASKS[task_name][0]}")

with st.form("solution"):
    steps = st.text_area(
        "Решение — один шаг на строку",
        max_chars=MAX_CHARS,
        help=f"До {MAX_STEPS} шагов. Используйте x и математическую запись без пояснений.",
    )
    submitted = st.form_submit_button("Получить подсказку")

if submitted:
    with st.spinner("Готовим подсказку…"):
        feedback = get_feedback(task_name, steps, invoke)
    if "input_error" in feedback:
        st.warning(feedback["input_error"])
    elif "service_error" in feedback:
        st.error(feedback["service_error"])
    else:
        if feedback["error_type"] == "none":
            st.info("Диагност не нашёл ошибки.")
        else:
            label = ERROR_LABELS[feedback["error_type"]]
            st.text(f"Шаг {feedback['error_step']} · {label}")
        st.text(feedback["hint"])
