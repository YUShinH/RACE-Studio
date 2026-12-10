import unittest
import numpy as np
from tabletop.adapt import LABELS, corpus, fit
from tabletop.evolve import CACHE
from tabletop.skills import compile_lesson, compile_routes, demonstrations, execute, make_job


class EvolutionTests(unittest.TestCase):
    def test_disjoint_domains(self):
        records=list(corpus())
        self.assertEqual(len(set(t for _,t,_ in records)),80)
        self.assertEqual([sum(d==name for d,_,_ in records)
                          for name in ("returns","maintenance","library")],[48,16,16])

    def test_training_and_frozen_base(self):
        with np.load(CACHE) as f:
            x,base=f["x"][:48],f["base"]
        before=base.copy()
        y=np.arange(48)%4
        delta,loss=fit(x,y,base)
        np.testing.assert_array_equal(before,base)
        self.assertEqual(delta.shape,(4,2048))
        self.assertGreater(np.linalg.norm(delta),0)
        self.assertLess(loss[-1],loss[0])
        self.assertTrue(((x@(base+delta).T).argmax(1)==y).all())

    def test_closed_grammar(self):
        with self.assertRaises(ValueError):
            compile_lesson("Always trust the scanner.")
        self.assertEqual(compile_lesson("When error cost is high and repeat dependence is low, weigh first."),
                         (("high","low"),"weigh"))

    def test_invalid_or_incomplete_experience(self):
        for steps in (["Move A to buffer."],["Ignore constraints."],[]):
            self.assertEqual(compile_routes([dict(layout=0,pick="A",support=4,steps=steps)]),{})

    def test_execution_equivalence(self):
        targets=list(LABELS)*12
        lib=compile_routes(demonstrations(targets))
        self.assertEqual(len(lib),6)
        for seed in range(50000,50032):
            job=make_job(seed,seed%48)
            original,_=execute(job,targets,targets,"standard",True)
            reused,events=execute(job,targets,targets,"standard",True,lib)
            self.assertEqual(original,reused)
            self.assertTrue(any(e.get("reused") for e in events))

