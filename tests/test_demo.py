import unittest
from unittest.mock import Mock

from lambda_tutor.demo import CUSTOM_TASK, MAX_CHARS, PRACTICE_TASK, get_feedback


class DemoAdapterTest(unittest.TestCase):
    task = "Линейное уравнение"

    def test_error(self):
        invoke = Mock(return_value={
            "error_type": "sign",
            "error_step": 2,
            "hint": "Как меняется знак?",
            "verification": {"diagnosis": {"step_check": {"error": "parse"}}},
            "known_answer": "x = 4",
        })
        feedback = get_feedback(self.task, "2x = 11 - 3\n\n x = -4 ", invoke)
        state, = invoke.call_args.args
        self.assertEqual(state["task"], "2x + 3 = 11")
        self.assertEqual(state["steps"], ["2x = 11 - 3", "x = -4"])
        self.assertEqual(state["known_answer"], "x = 4")
        self.assertEqual(feedback, {
            "error_type": "sign", "error_step": 2, "hint": "Как меняется знак?"
        })

    def test_correct_solution_has_no_error_number(self):
        invoke = Mock(return_value={
            "error_type": "none", "error_step": None, "hint": "Как проверить корень?"
        })
        feedback = get_feedback(self.task, "2x = 8\nx = 4", invoke)
        self.assertEqual(feedback["error_type"], "none")
        self.assertIsNone(feedback["error_step"])

    def test_invalid_input_does_not_call_graph(self):
        invoke = Mock()
        for steps in (" \n\t", "x" * (MAX_CHARS + 1), "x**2", "x.y"):
            with self.subTest(steps=steps[:20]):
                self.assertIn("input_error", get_feedback(self.task, steps, invoke))
        invoke.assert_not_called()

    def test_model_failure_has_generic_message(self):
        invoke = Mock(side_effect=RuntimeError("private provider diagnostics"))
        feedback = get_feedback(self.task, "x = 4", invoke)
        self.assertIn("service_error", feedback)
        self.assertNotIn("private provider diagnostics", feedback["service_error"])

    def test_custom_equation_preserves_requested_level(self):
        invoke = Mock(return_value={
            "error_type": "arithmetic", "error_step": 1, "hint": "Проверь вычитание."
        })
        get_feedback(CUSTOM_TASK, "x = 5", invoke, custom_task="3x = 12", hint_level=3)
        state, = invoke.call_args.args
        self.assertEqual(state["task"], "3x = 12")
        self.assertIsNone(state["known_answer"])
        self.assertEqual(state["hint_level"], 3)

    def test_invalid_custom_equation_does_not_call_graph(self):
        invoke = Mock()
        for task in ("", "x", "x = 2 = 3", "x.y = 2", "x = 2\nx = 3"):
            with self.subTest(task=task):
                feedback = get_feedback(CUSTOM_TASK, "x = 2", invoke, custom_task=task)
                self.assertIn("input_error", feedback)
        invoke.assert_not_called()

    def test_practice_task_passes_known_answer_and_previous_error(self):
        practice = {"task": "Решите уравнение: sqrt(x + 2) = x", "correct_answer": "2"}
        invoke = Mock(return_value={"error_type": "none", "hint": "Проверь подстановкой."})
        feedback = get_feedback(
            PRACTICE_TASK, "sqrt(x + 2) = x\nx = 2", invoke,
            practice_task=practice, previous_error_type="non_equivalent",
        )
        state, = invoke.call_args.args
        self.assertEqual(state["task"], practice["task"])
        self.assertEqual(state["known_answer"], "2")
        self.assertEqual(state["previous_error_type"], "non_equivalent")
        self.assertEqual(feedback["error_type"], "none")
