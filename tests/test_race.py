import unittest
from dataclasses import replace

from tabletop.dispatch import run, repair
from tabletop.evidence import POLICIES, initial, options
from tabletop.race import replay
from tabletop.warehouse import generate, guard, KEYS, TEXTS, parse


class RaceTests(unittest.TestCase):
    def test_stuck_not_independent(self):
        b = initial(0, .8, 1, "race")
        self.assertAlmostEqual(b.observe("scan", 0).p, .8)
        naive = initial(0, .8, 1, "independent")
        self.assertGreater(naive.observe("scan", 0).p, .9)
        self.assertLess(b.observe("weigh", 1).p, b.p)

    def test_loss_changes_action(self):
        b = initial(0, .8, .9, "race")
        low, high = (options(b, (), loss, 20) for loss in (1, 350))
        self.assertEqual(min(low, key=low.get), "commit")
        self.assertNotEqual(min(high, key=high.get), "commit")

    def test_public_clauses(self):
        self.assertEqual(tuple(map(parse, TEXTS)), KEYS)
        self.assertEqual(guard(TEXTS[5], ("fail", "ship")), ("pass", "ship"))
        self.assertEqual(guard("Use the default.", ("fail", "ship")), ("fail", "ship"))

    def test_hidden_identity_does_not_change_actions(self):
        tape = generate(24, 1)[0]
        other = replace(tape, passed=1 - tape.passed)
        a, first = run([tape], "race", KEYS, trace=True)
        b, second = run([other], "race", KEYS, trace=True)
        self.assertEqual(first, second)
        self.assertNotEqual(a[0]["success"], b[0]["success"])

    def test_terminal_gate_once_and_top_only(self):
        jobs = generate(7508, 5)
        self.assertEqual(jobs, generate(7508, 5))
        for policy in POLICIES:
            results, events = run(jobs, policy, KEYS, trace=True)
            self.assertEqual(len(results), 5)
            for j in jobs:
                es = [e for e in events if e["i"] == j.ticket.id]
                self.assertGreaterEqual(es[0]["at"], j.ticket.release)
                self.assertEqual(sum(e["action"] in ("ship", "restock") for e in es), 1)
                self.assertEqual(es[-2]["action"], "pack")
                gate = es[-1]
                self.assertEqual(gate["before"]["target"][-1], gate["pick"])
                self.assertNotIn(gate["pick"], sum(gate["board"].values(), []))
            self.assertTrue(all(a["end"] <= b["at"] for a, b in zip(events, events[1:])))

    def test_stability(self):
        for layout in range(3):
            for pick in "AB":
                a, b = [repair(layout, pick, flag) for flag in (False, True)]
                self.assertEqual(a[0], b[0])
                self.assertLessEqual(a[2], b[2])
        self.assertLess(repair(0, "A", False)[2], repair(0, "A", True)[2])

    def test_branch_shared_prefix(self):
        r = replay(generate(7508, 5), KEYS, 5, 7508)["tracks"]["race"]
        for k, e in enumerate(r["events"]):
            for action, branch in e.get("branches", {}).items():
                self.assertEqual(branch["events"][k]["action"], action)
                self.assertEqual(branch["events"][:k], [
                    {a: b for a, b in event.items() if a != "branches"} for event in r["events"][:k]])
                if action == e["action"]:
                    self.assertEqual(branch["results"], r["results"])
