import json
from pathlib import Path
import unittest

from tabletop.agent import evaluate_case, execute
from tabletop.cases import benchmark, demo_case, read_case
from tabletop.sim import Move, apply_move, can_finish, search_plan, validate_case


def plan(*moves):
    return json.dumps({"moves": [{"item": item, "to": zone} for item, zone in moves]})


class SimulatorTests(unittest.TestCase):
    def test_benchmark_reachable_and_unique(self):
        cases = list(benchmark())
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({case.id for case in cases}), len(cases))
        for case in [*cases, read_case(Path("examples/move_with_obstruction.json"))]:
            with self.subTest(case=case.id):
                validate_case(case)
                self.assertTrue(can_finish(case.initial, case.goals))

    def test_failed_move_keeps_board(self):
        initial = demo_case().initial
        board, error = apply_move(initial, Move("red_box", "target"))
        self.assertEqual(error, {"code": "blocked_item", "item": "red_box", "above": ["blue_box"]})
        self.assertEqual(board, initial)

    def test_buffer_capacity_and_terminal_check(self):
        case = demo_case()
        partial = execute(case, case.initial, plan(("blue_box", "buffer"), ("red_box", "target")), 0)
        self.assertEqual(partial["failure"]["code"], "unsatisfied_goals")
        self.assertTrue(partial["checks"][0]["passed"])
        self.assertFalse(partial["checks"][1]["passed"])
        crowded = execute(case, case.initial, plan(("blue_box", "buffer"), ("red_box", "buffer")), 0)
        self.assertEqual(crowded["failure"]["code"], "destination_full")

    def test_malformed_plan_gets_a_trace(self):
        case = demo_case()
        attempt = execute(case, case.initial, '{"moves":[1]}', 0)
        self.assertEqual(attempt["failure"]["code"], "invalid_plan")
        self.assertEqual(attempt["frames"][0]["after"], case.initial)


class AgentTests(unittest.TestCase):
    def test_both_methods_share_initial_and_feedback_preserves_prefix(self):
        prompts = []
        replies = iter([
            plan(("blue_box", "buffer"), ("red_box", "buffer")),
            plan(("blue_box", "buffer"), ("red_box", "target"), ("blue_box", "target")),
            plan(("red_box", "target"), ("blue_box", "target")),
        ])

        def planner(_system, prompt):
            prompts.append(prompt)
            return next(replies)

        record = evaluate_case(demo_case(), planner, 2)["methods"]
        self.assertEqual(len(prompts), 3)
        self.assertEqual(record["initial"][0], record["feedback"][0])
        self.assertEqual(record["initial"][0], record["self-review"][0])
        self.assertNotIn('"failure"', prompts[1])
        repair_context = json.loads(prompts[2].splitlines()[-1])
        self.assertEqual(repair_context["current_state"]["buffer"], ["blue_box"])
        self.assertEqual(repair_context["failure"]["move_index"], 2)
        self.assertIn({"item": "red_box", "to": "target"}, repair_context["allowed_first_moves"])
        self.assertTrue(record["self-review"][-1]["success"])
        self.assertTrue(record["feedback"][-1]["success"])

    def test_correct_plan_skips_repairs(self):
        replies = iter([plan(("blue_box", "buffer"), ("red_box", "target"), ("blue_box", "target"))])
        record = evaluate_case(demo_case(), lambda _system, _prompt: next(replies), 2)["methods"]
        self.assertTrue(all(sequence[-1]["success"] and len(sequence) == 1 for sequence in record.values()))

    def test_bounded_search_recovers_after_model_repeats_error(self):
        case = demo_case()
        self.assertIsNone(search_plan(case.initial, case.goals, max_states=1))
        record = evaluate_case(case, lambda _system, _prompt: plan(("red_box", "target")), 2)["methods"]
        self.assertFalse(record["feedback"][-1]["success"])
        self.assertEqual(record["feedback-search"][:-1], record["feedback"])
        recovery = record["feedback-search"][-1]
        self.assertEqual(recovery["source"], "bounded-search")
        self.assertTrue(recovery["success"])


if __name__ == "__main__":
    unittest.main()
