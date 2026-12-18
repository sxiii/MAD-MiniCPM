"""Small stock ledger: items, stock movements, reorder suggestions and a CSV report.

Quantities are integers (units); prices are integer cents to keep the arithmetic exact.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from datetime import date


class StockError(Exception):
    """Raised when a movement would leave an item with negative stock."""


@dataclass
class Item:
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int = 0
    reorder_qty: int = 0
    on_hand: int = 0

    def value_cents(self) -> int:
        return self.on_hand * self.unit_price_cents


@dataclass
class Movement:
    day: date
    sku: str
    delta: int
    note: str = ""


@dataclass
class Ledger:
    items: dict[str, Item] = field(default_factory=dict)
    movements: list[Movement] = field(default_factory=list)

    def add_item(self, item: Item) -> None:
        if item.sku in self.items:
            raise KeyError(f"duplicate sku {item.sku}")
        if item.on_hand < 0:
            raise StockError(f"{item.sku}: negative opening stock")
        self.items[item.sku] = item

    def receive(self, day: date, sku: str, qty: int, note: str = "") -> None:
        if qty <= 0:
            raise ValueError("receive needs a positive quantity")
        self._move(day, sku, qty, note)

    def issue(self, day: date, sku: str, qty: int, note: str = "") -> None:
        if qty <= 0:
            raise ValueError("issue needs a positive quantity")
        self._move(day, sku, -qty, note)

    def _move(self, day: date, sku: str, delta: int, note: str) -> None:
        item = self.items[sku]
        if item.on_hand + delta < 0:
            raise StockError(f"{sku}: only {item.on_hand} on hand, cannot issue {-delta}")
        item.on_hand += delta
        self.movements.append(Movement(day, sku, delta, note))

    def history(self, sku: str, since: date | None = None) -> list[Movement]:
        return [m for m in self.movements if m.sku == sku and (since is None or m.day >= since)]

    def on_hand_at(self, sku: str, day: date) -> int:
        """Stock of `sku` at the end of `day`, rebuilt from the movements."""
        item = self.items[sku]
        later = sum(m.delta for m in self.movements if m.sku == sku and m.day > day)
        return item.on_hand - later

    def needs_reorder(self) -> list[Item]:
        """Items at or below their reorder level, most urgent (largest shortfall) first."""
        low = [i for i in self.items.values() if i.reorder_qty > 0 and i.on_hand < i.reorder_level]
        return sorted(low, key=lambda i: i.reorder_level - i.on_hand, reverse=True)

    def reorder_plan(self) -> dict[str, int]:
        """Units to order per sku: enough reorder_qty batches to get back above the level."""
        plan = {}
        for item in self.needs_reorder():
            short = item.reorder_level - item.on_hand
            batches = short // item.reorder_qty + 1
            plan[item.sku] = batches * item.reorder_qty
        return plan

    def total_value_cents(self) -> int:
        return sum(i.value_cents() for i in self.items.values())

    def usage_per_day(self, sku: str, start: date, end: date) -> float:
        """Average units issued per day over [start, end], both ends included."""
        days = (end - start).days + 1
        if days <= 0:
            raise ValueError("end before start")
        issued = -sum(m.delta for m in self.history(sku, start) if m.delta < 0 and m.day <= end)
        return issued / days

    def days_of_cover(self, sku: str, start: date, end: date) -> float | None:
        rate = self.usage_per_day(sku, start, end)
        if rate == 0:
            return None
        return self.items[sku].on_hand / rate

    def report_csv(self) -> str:
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["sku", "name", "on_hand", "unit_price", "value", "reorder"])
        plan = self.reorder_plan()
        for sku in sorted(self.items):
            i = self.items[sku]
            w.writerow([
                sku,
                i.name,
                i.on_hand,
                f"{i.unit_price_cents / 100:.2f}",
                f"{i.value_cents() / 100:.2f}",
                plan.get(sku, 0),
            ])
        w.writerow(["", "TOTAL", "", "", f"{self.total_value_cents() / 100:.2f}", ""])
        return out.getvalue()


def load_csv(text: str) -> Ledger:
    """Build a ledger from rows `sku,name,unit_price,reorder_level,reorder_qty,on_hand`."""
    ledger = Ledger()
    for row in csv.DictReader(io.StringIO(text)):
        cents = round(float(row["unit_price"]) * 100)
        ledger.add_item(Item(
            sku=row["sku"].strip(),
            name=row["name"].strip(),
            unit_price_cents=cents,
            reorder_level=int(row.get("reorder_level") or 0),
            reorder_qty=int(row.get("reorder_qty") or 0),
            on_hand=int(row.get("on_hand") or 0),
        ))
    return ledger
