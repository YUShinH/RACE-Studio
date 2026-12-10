import unittest
from tabletop.studio import simulate,interpret

def sample():
    return dict(text="Ship the damaged parcel to the supplier.",source="AB",buffer="Y",
                target="G",value=350,due=21,release=0,passed="A",incident=True,
                accuracy=78,sticky=93,readings="BBBAA")

class StudioTest(unittest.TestCase):
    def test_custom(self):
        o=sample()
        report=simulate(dict(orders=[o,dict(o,release=5,source="GB",target="A")],mode="quick",baseline="vote"))
        self.assertEqual(report["right"]["events"][0]["before"]["source"],["A","B"])
        self.assertEqual(len(report["right"]["results"]),2)
        self.assertFalse(report["left"]["results"][0]["success"])
        self.assertTrue(report["right"]["results"][0]["success"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            simulate(dict(orders=[dict(sample(),source="AA")],mode="quick",baseline="vote"))
        with self.assertRaises(ValueError):
            interpret("Do something","quick")
        self.assertEqual(interpret("Restock the approved return.","quick"),("pass","restock"))
