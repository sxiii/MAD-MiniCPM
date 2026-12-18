import unittest
from datetime import date

from inventory import Item, Ledger, StockError, load_csv


def sample() -> Ledger:
    l = Ledger()
    l.add_item(Item("A1", "bolt M6", 12, reorder_level=100, reorder_qty=50, on_hand=120))
    l.add_item(Item("B2", "nut M6", 5, reorder_level=200, reorder_qty=100, on_hand=200))
    l.add_item(Item("C3", "washer", 2, reorder_level=0, reorder_qty=0, on_hand=10))
    return l


class LedgerTest(unittest.TestCase):
    def test_issue_and_receive(self):
        l = sample()
        l.issue(date(2026, 1, 2), "A1", 30)
        l.receive(date(2026, 1, 3), "A1", 10)
        self.assertEqual(l.items["A1"].on_hand, 100)
        self.assertEqual(l.on_hand_at("A1", date(2026, 1, 2)), 90)

    def test_negative_stock_refused(self):
        l = sample()
        with self.assertRaises(StockError):
            l.issue(date(2026, 1, 2), "C3", 11)
        self.assertEqual(l.items["C3"].on_hand, 10)

    def test_reorder_at_the_level(self):
        # "at or below their reorder level": B2 sits exactly on its level
        l = sample()
        self.assertEqual([i.sku for i in l.needs_reorder()], ["B2"])

    def test_reorder_plan(self):
        l = sample()
        l.issue(date(2026, 1, 2), "A1", 70)  # 50 left, level 100 -> short 50
        plan = l.reorder_plan()
        self.assertEqual(plan["A1"], 100)
        self.assertEqual(plan["B2"], 100)

    def test_usage_and_cover(self):
        l = sample()
        l.issue(date(2026, 1, 1), "A1", 10)
        l.issue(date(2026, 1, 4), "A1", 10)
        self.assertAlmostEqual(l.usage_per_day("A1", date(2026, 1, 1), date(2026, 1, 4)), 5.0)
        self.assertAlmostEqual(l.days_of_cover("A1", date(2026, 1, 1), date(2026, 1, 4)), 20.0)

    def test_load_csv(self):
        l = load_csv("sku,name,unit_price,reorder_level,reorder_qty,on_hand\nX,thing,0.29,5,10,3\n")
        self.assertEqual(l.items["X"].unit_price_cents, 29)
        self.assertEqual(l.reorder_plan(), {"X": 10})


if __name__ == "__main__":
    unittest.main()
