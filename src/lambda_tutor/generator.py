import random

from sympy import Eq, FiniteSet, Interval, S, Union, oo, solveset

from lambda_tutor.verifier import VARIABLE, check_root, parse_expr


MAX_ATTEMPTS = 200


def _shift(offset):
    if offset == 0:
        return ""
    if offset < 0:
        return f" - {-offset}"
    return f" + {offset}"


def _rational_finite(solution):
    return isinstance(solution, FiniteSet) and all(value.is_Rational for value in solution)


def _term_text(coefficient, variable_part, is_first):
    magnitude = abs(coefficient)
    if variable_part and magnitude == 1:
        body = variable_part
    elif variable_part:
        body = f"{magnitude}{variable_part}"
    else:
        body = str(magnitude)
    if is_first:
        return f"-{body}" if coefficient < 0 else body
    sign = "-" if coefficient < 0 else "+"
    return f" {sign} {body}"


def _polynomial_text(leading, linear, constant):
    parts = [_term_text(leading, "x^2", True)]
    if linear:
        parts.append(_term_text(linear, "x", False))
    if constant:
        parts.append(_term_text(constant, "", False))
    return "".join(parts)


def _format_bound(bound):
    if bound == oo:
        return "+inf"
    if bound == -oo:
        return "-inf"
    return str(bound)


def _format_interval(interval):
    left = "(" if interval.left_open else "["
    right = ")" if interval.right_open else "]"
    return f"{left}{_format_bound(interval.start)}; {_format_bound(interval.end)}{right}"


def _format_solution(solution):
    if isinstance(solution, FiniteSet):
        return "; ".join(str(value) for value in sorted(solution, key=float))
    if isinstance(solution, Union):
        return " U ".join(_format_interval(part) for part in solution.args)
    return _format_interval(solution)


def _interval_parts(solution):
    if isinstance(solution, Union):
        return list(solution.args)
    return [solution]


def _test_points(solution):
    if isinstance(solution, FiniteSet):
        return [(value, True) for value in solution]
    points = []
    for part in _interval_parts(solution):
        for bound in (part.start, part.end):
            if bound.is_finite:
                for candidate in (bound - 1, bound + 1):
                    points.append((candidate, bool(solution.contains(candidate))))
    return points


def _solution_is_confirmed(task, solution):
    points = _test_points(solution)
    if not points:
        return False
    for point, expected in points:
        result = check_root(task, f"x={point}")
        if result["error"] is not None or result["is_root"] != expected:
            return False
    return True


def _odz_candidate(rng):
    first, second = rng.sample(range(-4, 5), 2)
    base = rng.choice([2, 3])
    task = f"Решите уравнение: log_{base}(x{_shift(-first)}) + log_{base}(x{_shift(-second)}) = 1"
    naive = solveset(Eq((VARIABLE - first) * (VARIABLE - second), base), VARIABLE, S.Reals)
    if not _rational_finite(naive):
        return None
    real = FiniteSet(*[root for root in naive if check_root(task, f"x={root}")["is_root"]])
    if real == S.EmptySet or real == naive:
        return None
    return task, real


def _non_equivalent_candidate(rng):
    offset = rng.randint(-4, 4)
    shift = rng.randint(-3, 3)
    task = f"Решите уравнение: sqrt(x{_shift(offset)}) = x{_shift(shift)}"
    naive = solveset(Eq(VARIABLE + offset, (VARIABLE + shift) ** 2), VARIABLE, S.Reals)
    real = solveset(parse_expr(task), VARIABLE, S.Reals)
    if not _rational_finite(real) or real == S.EmptySet or real == naive:
        return None
    return task, real


def _sign_candidate(rng):
    slope = rng.randint(1, 4)
    intercept = rng.randint(-6, 6)
    bound = rng.randint(-6, 6)
    slope_text = "" if slope == 1 else str(slope)
    task = f"Решите неравенство: -{slope_text}x{_shift(intercept)} > {bound}"
    real = solveset(parse_expr(task), VARIABLE, S.Reals)
    if not isinstance(real, (Interval, Union)):
        return None
    return task, real


def _arithmetic_candidate(rng):
    first, second = rng.sample(range(-5, 6), 2)
    leading = rng.choice([1, 2, 3])
    linear = -leading * (first + second)
    constant = leading * first * second
    task = f"Решите уравнение: {_polynomial_text(leading, linear, constant)} = 0"
    real = solveset(parse_expr(task), VARIABLE, S.Reals)
    if real != FiniteSet(first, second):
        return None
    return task, real


CANDIDATE_BUILDERS = {
    "odz": _odz_candidate,
    "non_equivalent": _non_equivalent_candidate,
    "sign": _sign_candidate,
    "arithmetic": _arithmetic_candidate,
}

SUPPORTED_ERROR_TYPES = list(CANDIDATE_BUILDERS)


def generate_task(error_type, seed=None):
    if error_type not in CANDIDATE_BUILDERS:
        return {"error": f"тип ошибки '{error_type}' генератор не поддерживает"}
    rng = random.Random(seed)
    for _ in range(MAX_ATTEMPTS):
        candidate = CANDIDATE_BUILDERS[error_type](rng)
        if candidate is None:
            continue
        task, solution = candidate
        if not _solution_is_confirmed(task, solution):
            continue
        return {"task": task, "correct_answer": _format_solution(solution)}
    return {"error": "не удалось сгенерировать задачу, попробуйте другой seed"}


def _demo():
    for error_type in SUPPORTED_ERROR_TYPES:
        for seed in (1, 2):
            print(f"{error_type:15} seed={seed}: {generate_task(error_type, seed=seed)}")
    print(f"{'none':15} seed=1: {generate_task('none', seed=1)}")


if __name__ == "__main__":
    _demo()
