import json
import re
from pathlib import Path

import sympy
from sympy import Eq, FiniteSet, S, SympifyError, solveset, symbols, sympify
from sympy.core.relational import Relational
from sympy.sets.conditionset import ConditionSet
from sympy.sets.fancysets import ImageSet

VARIABLE = symbols("x", real=True)

_CYRILLIC_PATTERN = re.compile(r"[а-яА-ЯёЁ]")
_LOG_BASE_PATTERN = re.compile(r"log_(\d+)\(")
_PLUS_MINUS_PATTERN = re.compile(r"[+-]\s*[+-]")
_ABSOLUTE_VALUE_PATTERN = re.compile(r"\|([^|]+)\|")
_IMPLICIT_PARENTHESIS_PRODUCT = re.compile(r"\)(\s*)([a-zA-Z0-9(])")
_IMPLICIT_PRODUCT = re.compile(r"(\d)([a-zA-Z])")
_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
_STEP_KEYWORD = r"(?:шаг|пункт|этап|строк|уровн|номер|step)\w*"
_STEP_REFERENCE_PATTERN = re.compile(
    rf"(?i)(?:{_STEP_KEYWORD}\s*№?\s*\d+|№\s*\d+|\d+\s*-?\s*(?:го|му|м|й|ой|ом|ый|ая|ую|ое)?\s*{_STEP_KEYWORD})"
)
_ROOT_PATTERN = re.compile(r"(?<![\w.])([a-zA-Z]\w*)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)")
_ROOT_LEFTOVER_PATTERN = re.compile(r"[,;\s]|или")
_NUMBER_LIST_PATTERN = re.compile(
    r"^-?\d+(?:\.\d+)?(?:/\d+)?(?:\s*[;,]\s*-?\d+(?:\.\d+)?(?:/\d+)?)*$"
)
_EQUATION_SPLIT_PATTERN = re.compile(r"(?<![<>!=])=(?!=)")
_INEQUALITY_PATTERN = re.compile(r">=|<=|>|<")
_ANSWER_PHRASES = (
    "нет корней",
    "корней нет",
    "нет решений",
    "решений нет",
    "не имеет решений",
    "не имеет корней",
)


def _strip_russian_text(expression):
    if ":" in expression:
        head, _, tail = expression.partition(":")
        if _CYRILLIC_PATTERN.search(head):
            expression = tail
    return expression.strip()


def _rewrite_logs(expression):
    parts = []
    position = 0
    while True:
        match = _LOG_BASE_PATTERN.search(expression, position)
        if match is None:
            parts.append(expression[position:])
            break
        parts.append(expression[position:match.start()])
        depth = 1
        cursor = match.end()
        while depth > 0 and cursor < len(expression):
            character = expression[cursor]
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
            cursor += 1
        if depth > 0:
            raise ValueError(f"нет закрывающей скобки в логарифме: {expression!r}")
        argument = expression[match.end():cursor - 1]
        parts.append(f"log({argument}, {match.group(1)})")
        position = cursor
    return "".join(parts)


def _normalize_notation(expression):
    expression = expression.replace("^", "**")
    expression = _ABSOLUTE_VALUE_PATTERN.sub(r"Abs(\1)", expression)
    expression = _rewrite_logs(expression)
    expression = _IMPLICIT_PARENTHESIS_PRODUCT.sub(r")*\2", expression)
    expression = _IMPLICIT_PRODUCT.sub(r"\1*\2", expression)
    return expression


def _sympify_safe(expression):
    try:
        parsed = sympify(expression, rational=True)
    except (SympifyError, SyntaxError, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"SymPy не понял запись {expression!r}: {error}")
    return parsed


def _canonicalize_variable(parsed):
    replacements = {
        symbol: VARIABLE
        for symbol in parsed.free_symbols
        if symbol.name == "x"
    }
    if replacements:
        parsed = parsed.subs(replacements)
    return parsed


def _parse_roots(expression):
    matches = _ROOT_PATTERN.findall(expression)
    if not matches:
        return None
    leftover = _ROOT_PATTERN.sub("", expression)
    if _ROOT_LEFTOVER_PATTERN.sub("", leftover):
        return None
    values = [sympify(value, rational=True) for _, value in matches]
    return FiniteSet(*values)


def _parse_number_list(expression):
    if not _NUMBER_LIST_PATTERN.match(expression):
        return None
    parts = re.split(r"[;,]", expression)
    values = [sympify(part.strip(), rational=True) for part in parts]
    return FiniteSet(*values)


def _as_values(parsed):
    if isinstance(parsed, FiniteSet):
        return set(parsed)
    if isinstance(parsed, sympy.Expr) and parsed.is_number:
        return {parsed}
    solution = _solution_set(parsed)
    if not isinstance(solution, FiniteSet):
        raise ValueError("шаг с '+-' должен давать конечный набор корней")
    return set(solution)


def _parse_plus_minus(expression):
    if expression.count("+-") > 1:
        raise ValueError(f"больше одного '+-' не поддерживается: {expression!r}")
    values = set()
    for alternative in (expression.replace("+-", "+"), expression.replace("+-", "-")):
        values |= _as_values(parse_expr(alternative))
    return FiniteSet(*values)


def parse_expr(expression):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("пустая строка")
    cleaned = _strip_russian_text(expression)
    if "=>" in cleaned:
        cleaned = cleaned.split("=>")[-1].strip()
    if "+-" in cleaned:
        return _parse_plus_minus(cleaned)
    if _PLUS_MINUS_PATTERN.search(cleaned):
        raise ValueError(f"запись с '+-' не поддерживается: {expression!r}")
    cleaned = _normalize_notation(cleaned)
    roots = _parse_roots(cleaned)
    if roots is not None:
        return roots
    number_list = _parse_number_list(cleaned)
    if number_list is not None:
        return number_list
    if _INEQUALITY_PATTERN.search(cleaned):
        return _canonicalize_variable(_sympify_safe(cleaned))
    parts = _EQUATION_SPLIT_PATTERN.split(cleaned)
    if len(parts) == 2:
        left = _sympify_safe(parts[0])
        right = _sympify_safe(parts[1])
        return _canonicalize_variable(Eq(left, right))
    if len(parts) == 1:
        return _canonicalize_variable(_sympify_safe(cleaned))
    raise ValueError(f"цепочка из нескольких '=' не поддерживается: {expression!r}")


def _solution_set(parsed):
    if isinstance(parsed, FiniteSet):
        return parsed
    if not isinstance(parsed, (Relational, sympy.Expr)):
        raise ValueError("не является уравнением или неравенством")
    if VARIABLE not in parsed.free_symbols:
        raise ValueError("выражение не содержит переменную x")
    others = sorted(str(symbol) for symbol in parsed.free_symbols if symbol != VARIABLE)
    if others:
        raise ValueError(f"посторонние переменные: {', '.join(others)}")
    solution = solveset(parsed, VARIABLE, S.Reals)
    unsolved = isinstance(solution, (ConditionSet, ImageSet))
    if not unsolved:
        unsolved = solution.has(ConditionSet) or solution.has(ImageSet)
    if unsolved:
        raise ValueError("SymPy не смог решить аналитически")
    return solution


def check_step_equivalence(expr_before, expr_after):
    try:
        before = parse_expr(expr_before)
        after = parse_expr(expr_after)
    except ValueError as error:
        return {"error": f"не удалось разобрать выражение: {error}"}
    try:
        set_before = _solution_set(before)
        set_after = _solution_set(after)
    except (ValueError, NotImplementedError) as error:
        return {"error": f"SymPy не смог проверить переход: {error}"}
    if set_before == set_after:
        return {"equivalent": True, "note": f"множества решений совпадают: {set_before}"}
    return {
        "equivalent": False,
        "note": f"множества решений различаются: {set_before} против {set_after}",
    }


def _parse_candidate(candidate):
    if not isinstance(candidate, str):
        raise ValueError("кандидат должен быть строкой")
    cleaned = candidate.strip()
    cleaned = re.sub(r"^[a-zA-Z]\w*\s*=\s*", "", cleaned)
    if not cleaned:
        raise ValueError("пустой кандидат")
    if _PLUS_MINUS_PATTERN.search(cleaned):
        raise ValueError(f"запись с '+-' не поддерживается: {candidate!r}")
    cleaned = _normalize_notation(cleaned)
    value = _sympify_safe(cleaned)
    if not value.is_number:
        raise ValueError(f"кандидат не является числом: {candidate!r}")
    return value


def _zero_status(expression):
    difference = sympy.simplify(expression)
    if difference == 0:
        return True
    if difference.is_zero is False:
        return False
    return None


def _truth_status(condition):
    simplified = sympy.simplify(condition)
    if simplified is S.true:
        return True
    if simplified is S.false:
        return False
    return None


def _check_root_single(equation_str, candidate):
    try:
        equation = parse_expr(equation_str)
        value = _parse_candidate(candidate)
    except (ValueError, TypeError) as error:
        return {"is_root": False, "error": f"не удалось разобрать выражение: {error}"}
    if isinstance(equation, FiniteSet):
        return {"is_root": False, "error": "ожидалось уравнение или неравенство, а не список корней"}
    try:
        substituted = equation.subs(VARIABLE, value)
        if substituted is S.true:
            status = True
        elif substituted is S.false:
            status = False
        elif isinstance(equation, Eq):
            status = _zero_status(substituted.lhs - substituted.rhs)
        elif isinstance(equation, Relational):
            status = _truth_status(substituted)
        elif isinstance(equation, sympy.Expr):
            status = _zero_status(substituted)
        else:
            status = None
    except (ValueError, TypeError, ZeroDivisionError) as error:
        return {"is_root": False, "error": f"ошибка при подстановке: {error}"}
    if status is None:
        return {
            "is_root": False,
            "error": "не удалось проверить подстановку (возможно, в уравнении не та переменная)",
        }
    return {"is_root": status, "error": None}


def check_root(equation_str, candidate):
    if isinstance(candidate, str) and "+-" in candidate:
        if candidate.count("+-") > 1:
            return {"is_root": False, "error": "больше одного '+-' в кандидате не поддерживается"}
        results = [
            _check_root_single(equation_str, candidate.replace("+-", sign, 1))
            for sign in ("+", "-")
        ]
        for result in results:
            if result["error"] is not None:
                return {"is_root": False, "error": result["error"]}
        return {"is_root": all(result["is_root"] for result in results), "error": None}
    return _check_root_single(equation_str, candidate)


def hint_leaks_answer(hint, correct_answer):
    if not isinstance(hint, str) or not isinstance(correct_answer, str):
        return False
    answer = _strip_russian_text(correct_answer).strip()
    if not answer:
        return False
    hint = _STEP_REFERENCE_PATTERN.sub(" ", hint)
    compact_answer = re.sub(r"\s+", "", answer)
    compact_hint = re.sub(r"\s+", "", hint)
    if len(compact_answer) >= 2 and compact_answer in compact_hint:
        return True
    numbers = set(_NUMBER_PATTERN.findall(answer))
    if not numbers:
        lowered_hint = hint.lower()
        return any(phrase in lowered_hint for phrase in _ANSWER_PHRASES)
    for number in numbers:
        boundaries = f"(?<![0-9a-zA-Z_.^]){re.escape(number)}(?![0-9a-zA-Z_.^])"
        if re.search(boundaries, hint):
            return True
    return False


def _load_dataset():
    dataset_path = Path(__file__).resolve().parents[2] / "data" / "dataset.json"
    with open(dataset_path, encoding="utf-8") as file:
        return json.load(file)


def _demo():
    dataset = _load_dataset()
    task1 = dataset[0]
    task2 = dataset[1]
    task3 = dataset[2]
    task4 = dataset[3]
    task6 = dataset[5]
    task7 = dataset[6]
    task9 = dataset[8]
    task10 = dataset[9]

    print("=== parse_expr на реальных строках датасета ===")
    print("условие задачи 1:         ", parse_expr(task1["task"]))
    print("задача 4, шаг 1:          ", parse_expr(task4["student_steps"][0]))
    print("задача 2, шаг 1:          ", parse_expr(task2["student_steps"][0]))
    print("задача 7, шаг 3 (корни):  ", parse_expr(task7["student_steps"][2]))
    print("задача 7, шаг 2 (+-):     ", parse_expr(task7["student_steps"][1]))
    print("5 +- 3 отдельно:          ", parse_expr("5 +- 3"))

    print()
    print("=== check_step_equivalence на реальных задачах ===")
    print("задача 1, шаг 1 -> шаг 2 (равносильный переход):")
    print("   ", check_step_equivalence(task1["student_steps"][0], task1["student_steps"][1]))
    print("задача 3, условие -> шаг 1 (возведение в квадрат):")
    print("   ", check_step_equivalence(task3["task"], task3["student_steps"][0]))
    print("задача 4, условие -> шаг 1 (умножили на выражение с x):")
    print("   ", check_step_equivalence(task4["task"], task4["student_steps"][0]))
    print("задача 7, условие -> шаг 3 (неверные корни):")
    print("   ", check_step_equivalence(task7["task"], task7["student_steps"][2]))
    print("задача 7, условие -> шаг 2 (деление на 2 вместо 4):")
    print("   ", check_step_equivalence(task7["task"], task7["student_steps"][1]))
    print("задача 9, шаг 2 -> шаг 3 (ошибка знака):")
    print("   ", check_step_equivalence(task9["student_steps"][1], task9["student_steps"][2]))
    print("задача 7, шаг 1 (кривая запись — не падаем, а честно отказываемся):")
    print("   ", check_step_equivalence(task7["student_steps"][0], task7["student_steps"][1]))

    print()
    print("=== check_root на реальных задачах ===")
    print("задача 1, x=4:                       ", check_root(task1["task"], "x=4"))
    print("задача 2, x=5 (верный корень):       ", check_root(task2["task"], "x=5"))
    print("задача 2, x=1 (посторонний корень):  ", check_root(task2["task"], "x=1"))
    print("задача 10, x=2 (верный):             ", check_root(task10["task"], "x = 2"))
    print("задача 10, x=log_3(72/7) (ученика):  ", check_root(task10["task"], "x = log_3(72/7)"))
    print("уравнение с другой переменной y:     ", check_root("y^2 = 4", "x=2"))
    print("задача 7, (5 +- 3)/4 (оба верные):   ", check_root(task7["task"], "(5 +- 3) / 4"))
    print("задача 7, (5 +- 3)/2 (неверные):     ", check_root(task7["task"], "x = (5 +- 3) / 2"))
    print("кривой кандидат '5 +- 3 +- 1':       ", check_root(task2["task"], "5 +- 3 +- 1"))

    print()
    print("=== примеры из ТЗ ===")
    equation = "log_2(x) + log_2(x - 1) = 1"
    print("check_root, x=2:  ", check_root(equation, "x=2"))
    print("check_root, x=-1: ", check_root(equation, "x=-1"))

    print()
    print("=== hint_leaks_answer ===")
    print("ответ '5', подсказка с утечкой:  ", hint_leaks_answer(
        "Проверь, входит ли x = 5 в область допустимых значений",
        task2["correct_answer"],
    ))
    print("ответ '5', подсказка без утечки:", hint_leaks_answer(
        "Подставь каждый найденный корень в исходное уравнение",
        task2["correct_answer"],
    ))
    print("ответ '5', ссылка на шаг 5:      ", hint_leaks_answer(
        "Посмотри внимательно на шаг 5 своего решения",
        task2["correct_answer"],
    ))
    print("ответ '5', ссылка на 5-м шаге:   ", hint_leaks_answer(
        "Перепроверь вычисления на 5-м шаге",
        task2["correct_answer"],
    ))
    print("ответ '5', ссылка на 5-й строке: ", hint_leaks_answer(
        "Загляни в 5-й строке своего решения",
        task2["correct_answer"],
    ))
    print("ответ 'нет корней', с утечкой:   ", hint_leaks_answer(
        "Проверь знаменатель при x = 2: он обращается в ноль, значит корней нет",
        task6["correct_answer"],
    ))
    print("ответ 'нет корней', без утечки:  ", hint_leaks_answer(
        "Дробь равна нулю, когда числитель равен нулю, а знаменатель не равен. Проверь знаменатель",
        task6["correct_answer"],
    ))


if __name__ == "__main__":
    _demo()
