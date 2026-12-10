import unittest

from tabletop.active import evaluate, ground, guard_grounding, metrics, sense
from tabletop.active_cases import Task, orders, worlds
from tabletop.sim import Move
from tabletop.stability import edit_distance, stable_plan


class ActivePolicyTests(unittest.TestCase):
    def test_model_only_receives_public_instruction(self):
        class Model:
            def complete(self, _system, prompt, _schema):
                self.prompt = prompt
                return '{"selector":"recheck","destination":"target"}'

        world = next(worlds())
        model = Model()
        self.assertEqual(ground(world.order.instruction, model), world.task)
        self.assertEqual(model.prompt, world.order.instruction)
        self.assertNotIn("red_box", model.prompt)

    def test_adaptive_obtains_evidence_through_three_different_actions(self):
        expected = {"cheap-scan": "scan", "human-only": "ask", "shared-prefix": "shared-move"}
        for world in worlds():
            if world.order.id in expected:
                with self.subTest(order=world.order.id, labels=world.labels):
                    _, _, _, evidence, _, chosen, _ = sense(world, world.task, "adaptive")
                    self.assertEqual(evidence[0]["type"], expected[world.order.id])
                    self.assertEqual(world.labels[chosen], world.task.selector)

    def test_risk_cap_prevents_low_stakes_guess_under_reference_grounding(self):
        tasks = {order.id: ground(order.instruction) for order in orders()}
        cheap, _ = evaluate(tasks)
        strict, _ = evaluate(tasks, max_risk=0)
        free_score = next(row for row in metrics(cheap) if row["policy"] == "adaptive")
        strict_score = next(row for row in metrics(strict) if row["policy"] == "adaptive")
        self.assertEqual(strict_score["wrong_targets"], 0)
        self.assertGreater(strict_score["weighted_evidence_cost"], free_score["weighted_evidence_cost"])

    def test_grounding_guard_only_uses_explicit_public_terms(self):
        proposed = Task("recheck", "source")
        checked, changes = guard_grounding("Return the crate cleared for dispatch to the intake area.", proposed)
        self.assertEqual((checked, changes), (Task("dispatch", "source"), ["selector"]))
        self.assertEqual(guard_grounding("Handle the crate as usual.", proposed), (proposed, []))


class StableRepairTests(unittest.TestCase):
    def test_edit_distance_for_insertions_and_replacements(self):
        a, b, c = Move("a", "source"), Move("b", "buffer"), Move("c", "target")
        self.assertEqual(edit_distance([a, b], [a, c, b]), 1)
        self.assertEqual(edit_distance([a, b], [a, c]), 2)

    def test_shared_event_and_commitments_with_fewer_edits(self):
        tasks = {order.id: ground(order.instruction) for order in orders()}
        _, pairs = evaluate(tasks)
        record = next(pair for pair in pairs if pair["case"]["id"] == "two-commitments-red_box")
        shortest = record["methods"]["open-loop"][0]
        stable = record["methods"]["replan"][0]
        left = next(frame for frame in shortest["frames"] if frame.get("event"))
        right = next(frame for frame in stable["frames"] if frame.get("event"))
        self.assertEqual((left["after"], left["history"]), (right["after"], right["history"]))
        self.assertTrue(shortest["success"] and stable["success"] and stable["contract_kept"])
        self.assertLess(stable["repair"]["edit_distance"], shortest["repair"]["edit_distance"])
        self.assertEqual(stable["actions"], shortest["actions"])

    def test_budget_counts_expansion_and_can_stop(self):
        world = next(worlds())
        path, nodes = stable_plan(world.order.initial, world.order.commitments, [], budget=0)
        self.assertIsNone(path)
        self.assertEqual(nodes, 0)


if __name__ == "__main__":
    unittest.main()
