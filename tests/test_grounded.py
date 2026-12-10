import json
from pathlib import Path
import unittest

from tabletop.ground_cases import gallery_cases, intervention_cases, placement_cases
from tabletop.grounded import checks, custom_task, decode_goals, plan, rollout, run_event, with_model
from tabletop.sim import Goal


class GroundingTests(unittest.TestCase):
    def test_model_sees_instruction_and_stacks_only(self):
        case = placement_cases()[3]

        class Model:
            def complete(self, _system, prompt, schema):
                request = json.loads(prompt)
                self.request = request
                self.schema = schema
                return '{"goals":[{"kind":"at","item":"blue_box","value":"target"}]}'

        model = Model()
        answer = with_model(model, case.instruction, case.initial, constrained=True)
        self.assertEqual(model.request, {"instruction": case.instruction, "initial_stacks": case.initial})
        allowed = model.schema["properties"]["goals"]["items"]["oneOf"]
        self.assertEqual(allowed[0]["properties"]["value"]["enum"], ["source", "buffer", "target"])
        self.assertEqual(decode_goals(json.loads(answer), case.initial), case.goals)

    def test_relation_kind_rejects_wrong_value(self):
        case = placement_cases()[0]
        with self.assertRaises(ValueError):
            decode_goals({"goals": [{"kind": "on", "item": "red_box", "value": "target"}]}, case.initial)

    def test_custom_file_uses_no_reference_goal(self):
        class Model:
            def complete(self, _system, _prompt, _schema):
                return '{"goals":[{"kind":"at","item":"red_box","value":"target"}]}'

        record = custom_task(Path("examples/grounded_task.json"), Model())
        attempt = record["methods"]["llm-schema"][0]
        self.assertTrue(attempt["success"])
        self.assertTrue(attempt["intervention_applied"])
        self.assertNotIn("exact", attempt["grounding"])


class GroundedPlannerTests(unittest.TestCase):
    def test_gallery_distinguishes_recovery_unchanged_plan_and_stop(self):
        outcomes = {}
        for spec in gallery_cases():
            methods = run_event(spec)["methods"]
            original, replanned = methods["open-loop"][0], methods["replan"][0]
            self.assertEqual(original["frames"][:spec.after], replanned["frames"][:spec.after])
            event = replanned["frames"][spec.after]
            self.assertIn("event", event)
            self.assertEqual(len(event["history"]), spec.after)
            self.assertEqual(replanned["success"], spec.recoverable)
            outcomes[spec.case.id] = (original, replanned)
        self.assertTrue(outcomes["order-3"][0]["success"])
        self.assertEqual(outcomes["mixed-shipment"][0]["failure"]["destination"], "buffer")
        self.assertEqual(outcomes["shipping-full"][0]["failure"]["code"], "destination_full")
        original, stopped = outcomes["dispatch-outage"]
        self.assertEqual(original["failure"]["code"], "zone_closed")
        self.assertEqual(stopped["failure"]["code"], "no_route")
        self.assertEqual(stopped["actions"], 1)

    def test_every_reference_has_a_verified_plan(self):
        for case in placement_cases():
            with self.subTest(case=case.id):
                route = plan(case.initial, case.goals)
                self.assertIsNotNone(route)
                self.assertTrue(rollout(case, case.goals, route)["success"])

    def test_before_applies_to_first_robot_moves(self):
        case = placement_cases()[0]
        goal = Goal("before", "blue_box", "red_box")
        self.assertFalse(checks(case.initial, [goal], ["red_box", "blue_box", "red_box"])[0]["passed"])
        self.assertTrue(checks(case.initial, [goal], ["blue_box", "red_box"])[0]["passed"])
        self.assertIsNone(plan(case.initial, [goal], ["red_box", "blue_box"]))

    def test_intervention_has_shared_prefix_and_preserves_history(self):
        for spec in intervention_cases():
            with self.subTest(case=spec.case.id):
                record = run_event(spec)["methods"]
                original, replanned = record["open-loop"][0], record["replan"][0]
                self.assertEqual(original["frames"][0], replanned["frames"][0])
                baseline_event, repair_event = original["frames"][1], replanned["frames"][1]
                self.assertEqual(baseline_event["after"], repair_event["after"])
                self.assertEqual(repair_event["history"], replanned["frames"][0]["history"])
                self.assertNotEqual(repair_event["event"]["old"], repair_event["event"]["new"])
                self.assertFalse(original["success"])
                self.assertTrue(replanned["success"])


if __name__ == "__main__":
    unittest.main()
