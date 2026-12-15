import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from lambda_tutor import llm
from lambda_tutor.agents import methodist
from lambda_tutor.graph import build_graph
from lambda_tutor.state import make_initial_state
from lambda_tutor.verifier import hint_leaks_answer

ALL_ERROR_TYPES = ["odz", "non_equivalent", "sign", "arithmetic", "none"]

def calculate_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    total = len(y_true)
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / total if total > 0 else 0.0

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    support = defaultdict(int)

    for yt, yp in zip(y_true, y_pred):
        support[yt] += 1
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    per_class = {}
    macro_f1_sum = 0.0
    weighted_f1_sum = 0.0

    for cls in ALL_ERROR_TYPES:
        c_tp = tp[cls]
        c_fp = fp[cls]
        c_fn = fn[cls]
        c_sup = support[cls]

        precision = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": c_sup
        }

        macro_f1_sum += f1
        weighted_f1_sum += f1 * c_sup

    macro_f1 = macro_f1_sum / len(ALL_ERROR_TYPES) if ALL_ERROR_TYPES else 0.0
    weighted_f1 = weighted_f1_sum / total if total > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class
    }


def baseline(task):
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(task["student_steps"], 1))
    prompt = f"""Ты тьютор по математике. Найди первый ошибочный шаг (нумерация с 1).
Типы: odz — ОДЗ или посторонний корень, non_equivalent — неравносильный переход,
sign — знак, arithmetic — вычисления, none — ошибок нет.
Дай короткий наводящий вопрос без готового ответа.
Верни только JSON с полями error_type, error_step (число или null при none), hint.
Условие: {task['task']}
Шаги:
{steps}"""
    reply = llm.call_llm(prompt)
    result, _ = json.JSONDecoder().raw_decode(reply[reply.index("{"):])
    return result


def evaluate(task, mode, app):
    started = time.monotonic()
    if mode == "lambda":
        state = make_initial_state(task["task"], task["student_steps"], task["correct_answer"])
        state["hint_level"] = 1
        result = app.invoke(state)
    else:
        result = baseline(task)
    kind, step, hint = result["error_type"], result["error_step"], result["hint"]
    if kind not in ALL_ERROR_TYPES or not isinstance(hint, str) or not hint.strip():
        raise ValueError("Invalid response")
    if kind == "none":
        if step is not None:
            raise ValueError("Unexpected error number")
    elif type(step) is not int or not 1 <= step <= len(task["student_steps"]):
        raise ValueError("Invalid error number")
    return {
        "task_id": task["id"], "true_error_type": task["error_type"],
        "pred_error_type": kind, "true_error_step": task["error_step"],
        "pred_error_step": step, "hint": hint.strip(),
        "possible_leak": hint_leaks_answer(hint, task["correct_answer"]),
        "seconds": round(time.monotonic() - started, 3),
    }


def summarize(rows):
    if not rows:
        return {"count": 0}
    metrics = calculate_metrics(
        [row["true_error_type"] for row in rows],
        [row["pred_error_type"] for row in rows],
    )
    metrics["count"] = len(rows)
    matches = sum(row["true_error_step"] == row["pred_error_step"] for row in rows)
    metrics["step_accuracy"] = round(matches / len(rows), 4)
    metrics["no_leak_rate"] = round(1 - sum(row["possible_leak"] for row in rows) / len(rows), 4)
    metrics["mean_seconds"] = round(sum(row["seconds"] for row in rows) / len(rows), 3)
    return metrics


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_benchmark(dataset_path="data/dataset.json", output_path="results/metrics.json",
                  *, workers=3, resume=False):
    dataset = Path(dataset_path).read_bytes()
    tasks = json.loads(dataset)
    app = build_graph()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(".progress.json")
    config = {
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "tasks": len(tasks), "model": llm.MODEL, "tutor_model": llm.MODEL_FAST,
        "knowledge_sha256": hashlib.sha256(methodist.keyword.KNOWLEDGE_PATH.read_bytes()).hexdigest(),
    }
    modes = ("lambda", "baseline")
    completed = {mode: {} for mode in modes}
    used_fallback = False
    if resume and checkpoint.exists():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous["config"] != config:
            raise ValueError("Dataset, knowledge base or model changed")
        completed = previous["completed"]
        used_fallback = previous.get("used_fallback", False)
        if "used_fallback" not in previous and output.with_suffix(".partial.json").exists():
            partial = json.loads(output.with_suffix(".partial.json").read_text(encoding="utf-8"))
            used_fallback = partial["config"].get("retrieval") == "keyword_fallback"
    failed = {mode: [] for mode in modes}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(evaluate, task, mode, app): (mode, task["id"])
            for task in tasks for mode in modes if str(task["id"]) not in completed[mode]
        }
        for future in as_completed(futures):
            mode, task_id = futures[future]
            try:
                completed[mode][str(task_id)] = future.result()
            except Exception as error:
                failed[mode].append({"task_id": task_id, "error": type(error).__name__,
                                     "code": getattr(error, "code", None)})
                print("Failure", mode, task_id, type(error).__name__, getattr(error, "code", None))
            used_fallback = used_fallback or methodist._vector_failed
            save(checkpoint, {"config": config, "completed": completed, "used_fallback": used_fallback})
            print("Completed:", *(len(completed[m]) for m in modes), flush=True)

    config["retrieval"] = "keyword_fallback" if used_fallback else "chroma_or_unused"
    paired = completed["lambda"].keys() & completed["baseline"].keys()
    report = {"config": config, "paired": {}}
    for mode in modes:
        rows = sorted(completed[mode].values(), key=lambda row: row["task_id"])
        summary = summarize(rows)
        summary["failed_count"] = len(failed[mode])
        section = {"summary": summary, "details": rows, "failed": failed[mode]}
        if mode == "lambda":
            report.update(section)
        else:
            report["baseline"] = section
        report["paired"][mode] = summarize([row for row in rows if str(row["task_id"]) in paired])
        print(mode, summary)
    if any(failed.values()):
        save(output.with_suffix(".partial.json"), report)
        raise SystemExit("Incomplete benchmark. Retry with --resume.")
    save(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", default="results/metrics.json")
    parser.add_argument("--same-fast-model", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("LAMBDA_REQUEST_INTERVAL", "4.2")
    if args.same_fast_model:
        llm.MODEL = llm.MODEL_FAST
    run_benchmark(output_path=args.output, workers=args.workers, resume=args.resume)
