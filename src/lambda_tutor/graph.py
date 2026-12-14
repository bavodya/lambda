from langgraph.graph import StateGraph, END

from lambda_tutor.state import TutorState
from lambda_tutor.agents.diagnostic import diagnose
from lambda_tutor.agents.methodist import retrieve
from lambda_tutor.agents.tutor import tutor
from lambda_tutor.generator import SUPPORTED_ERROR_TYPES, generate_task
from lambda_tutor.verifier import check_step_equivalence, check_root, hint_leaks_answer, parse_expr

SAFE_FALLBACK_HINT = "Проверь каждый шаг решения ещё раз — где-то в преобразовании что-то изменилось."


def diagnose_node(state: TutorState) -> dict:
    return diagnose(state)


def verify_diagnosis_node(state: TutorState) -> dict:
    checks = {}
    task = state.get("task", "")
    steps = state.get("steps", [])
    error_type = state.get("error_type")
    error_step = state.get("error_step")

    if error_type not in (None, "none") and error_step:
        idx = error_step - 1
        before = steps[idx - 1] if idx > 0 else task
        after = steps[idx] if idx < len(steps) else None
        if after is not None:
            checks["step_check"] = check_step_equivalence(before, after)

    if error_type == "none" and steps:
        last_step = steps[-1]
        try:
            candidates = parse_expr(last_step)
            values = list(candidates) if hasattr(candidates, "__iter__") else [candidates]
        except ValueError as error:
            checks["root_check"] = {"error": f"не удалось разобрать ответ ученика: {error}"}
        else:
            root_results = [check_root(task, f"x={value}") for value in values]
            all_confirmed = bool(root_results) and all(r["is_root"] for r in root_results if r["error"] is None)
            any_parse_error = any(r["error"] is not None for r in root_results)
            checks["root_check"] = {
                "all_roots_confirmed": all_confirmed,
                "any_parse_error": any_parse_error,
                "details": root_results,
            }

    return {"verification": {**state.get("verification", {}), "diagnosis": checks}}


def retrieve_node(state: TutorState) -> dict:
    return retrieve(state)


def tutor_node(state: TutorState) -> dict:
    return tutor(state)


def guard_hint_node(state: TutorState) -> dict:
    hint = state.get("hint", "")
    known_answer = state.get("known_answer")

    if not hint or not known_answer:
        return {"verification": {**state.get("verification", {}), "hint_leak_checked": False}}

    leaked = hint_leaks_answer(hint, known_answer)
    verification = {**state.get("verification", {}), "hint_leak_checked": True, "hint_leaked": leaked}

    if leaked:
        return {"hint": SAFE_FALLBACK_HINT, "verification": verification}
    return {"verification": verification}


def practice_route(state: TutorState) -> str:
    if state.get("error_type") == "none" and state.get("previous_error_type") in SUPPORTED_ERROR_TYPES:
        return "generate_practice"
    return END


def generate_practice_node(state: TutorState) -> dict:
    steps = state.get("steps", [])
    if not steps:
        return {}
    # Finite answer sets can be compared directly. For an interval answer,
    # compare the final inequality with the original problem instead.
    reference = state.get("known_answer") or state["task"]
    if reference.startswith(("(", "[")) and ";" in reference:
        reference = state["task"]
    try:
        confirmed = check_step_equivalence(reference, steps[-1]).get("equivalent") is True
    except (AttributeError, TypeError, ValueError, SyntaxError, ZeroDivisionError):
        confirmed = False
    if not confirmed:
        return {}

    result = generate_task(state["previous_error_type"])
    if "error" in result:
        return {"practice_unavailable": True}
    return {"practice_task": result}


def build_graph():
    graph = StateGraph(TutorState)

    graph.add_node("diagnose", diagnose_node)
    graph.add_node("verify_diagnosis", verify_diagnosis_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("tutor", tutor_node)
    graph.add_node("guard_hint", guard_hint_node)
    graph.add_node("generate_practice", generate_practice_node)

    graph.set_entry_point("diagnose")
    graph.add_edge("diagnose", "verify_diagnosis")
    graph.add_edge("verify_diagnosis", "retrieve")
    graph.add_edge("retrieve", "tutor")
    graph.add_edge("tutor", "guard_hint")
    graph.add_conditional_edges(
        "guard_hint", practice_route, {"generate_practice": "generate_practice", END: END}
    )
    graph.add_edge("generate_practice", END)

    return graph.compile()
