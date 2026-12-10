import json
import unittest

from tabletop.continual import Memory, advance, batch, fresh
from tabletop.warehouse import KEYS


class LearningTests(unittest.TestCase):
    def test_delay_and_device_isolation(self):
        s = fresh(7506)
        for _ in range(2):
            rows, _ = advance(s, 50, KEYS)
            self.assertTrue(all(r["trust"] == .9 for r in rows))
        feedback = s["pending"]["2"]
        rows, _ = advance(s, 50, KEYS)
        for r in rows:
            a = feedback[r["order"] % 2]
            expected = .9 if r["mode"] == "fixed" else (9 + sum(a)) / (10 + len(a))
            self.assertAlmostEqual(r["trust"], expected)

    def test_old_evidence_fades(self):
        recent, lifetime = Memory(), Memory()
        for correct in [1] * 50 + [0] * 20:
            recent.update("recent", [correct])
            lifetime.update("lifetime", [correct])
        self.assertLess(recent.trust, lifetime.trust)
        self.assertGreater(recent.trust, 0)

    def test_checkpoint(self):
        state = fresh(91)
        for _ in range(4):
            advance(state, 3, KEYS)
        loaded = json.loads(json.dumps(state))
        for _ in range(5):
            self.assertEqual(advance(state, 3, KEYS), advance(loaded, 3, KEYS))
        self.assertEqual(loaded, state)

    def test_device_shift_has_no_ticket_audit_leak(self):
        jobs, _, rates = batch(1, 49, 50)
        self.assertTrue(all(not j.ticket.audits for j in jobs))
        self.assertEqual(rates[::-1], batch(1, 50, 50)[2])
        self.assertEqual(rates, batch(1, 100, 50)[2])
