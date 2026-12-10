import unittest
from unittest.mock import Mock

from lambda_tutor.demo import MAX_CHARS, get_feedback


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
