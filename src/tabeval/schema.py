"""The single source of truth for every column: type, group and when it becomes known.

Column names are the cleaned snake_case names; `raw_name` is the name in the UCI file.
The data dictionary report is generated from this table, never written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Kind(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BINARY = "binary"


class Group(str, Enum):
    CLIENT = "client"          # who the customer is
    CONTACT = "contact"        # how and when this call is made
    HISTORY = "history"        # earlier contacts with this customer
    ECONOMIC = "economic"      # national indicators, outside the bank
    LEAKY = "leaky"            # only known after the call has ended


class KnownAt(str, Enum):
    BEFORE_CALL = "before the call"
    AFTER_CALL = "after the call ends (leakage)"


@dataclass(frozen=True)
class Column:
    name: str
    raw_name: str
    kind: Kind
    group: Group
    known_at: KnownAt
    description: str


B, A = KnownAt.BEFORE_CALL, KnownAt.AFTER_CALL

FEATURES: tuple[Column, ...] = (
    Column("age", "age", Kind.NUMERIC, Group.CLIENT, B, "Age in years"),
    Column("job", "job", Kind.CATEGORICAL, Group.CLIENT, B, "Type of job"),
    Column("marital", "marital", Kind.CATEGORICAL, Group.CLIENT, B, "Marital status"),
    Column("education", "education", Kind.CATEGORICAL, Group.CLIENT, B, "Education level"),
    Column("default", "default", Kind.CATEGORICAL, Group.CLIENT, B, "Has credit in default"),
    Column("housing", "housing", Kind.CATEGORICAL, Group.CLIENT, B, "Has a housing loan"),
    Column("loan", "loan", Kind.CATEGORICAL, Group.CLIENT, B, "Has a personal loan"),
    Column("contact", "contact", Kind.CATEGORICAL, Group.CONTACT, B, "Phone type: cellular or telephone"),
    Column("month", "month", Kind.CATEGORICAL, Group.CONTACT, B, "Month of the call"),
    Column("day_of_week", "day_of_week", Kind.CATEGORICAL, Group.CONTACT, B, "Weekday of the call"),
    Column("duration", "duration", Kind.NUMERIC, Group.LEAKY, A, "Call length in seconds; zero means the answer was no"),
    Column("campaign", "campaign", Kind.NUMERIC, Group.CONTACT, B, "Contacts in this campaign, including this call"),
    Column("pdays", "pdays", Kind.NUMERIC, Group.HISTORY, B, "Days since the last contact in an earlier campaign; 0 when never_contacted is 1"),
    Column("never_contacted", "pdays", Kind.BINARY, Group.HISTORY, B, "1 when pdays was 999 in the raw file (never contacted before)"),
    Column("previous", "previous", Kind.NUMERIC, Group.HISTORY, B, "Contacts before this campaign"),
    Column("poutcome", "poutcome", Kind.CATEGORICAL, Group.HISTORY, B, "Outcome of the earlier campaign"),
    Column("emp_var_rate", "emp.var.rate", Kind.NUMERIC, Group.ECONOMIC, B, "Employment variation rate, quarterly"),
    Column("cons_price_idx", "cons.price.idx", Kind.NUMERIC, Group.ECONOMIC, B, "Consumer price index, monthly"),
    Column("cons_conf_idx", "cons.conf.idx", Kind.NUMERIC, Group.ECONOMIC, B, "Consumer confidence index, monthly"),
    Column("euribor3m", "euribor3m", Kind.NUMERIC, Group.ECONOMIC, B, "Euribor 3-month rate, daily"),
    Column("nr_employed", "nr.employed", Kind.NUMERIC, Group.ECONOMIC, B, "Number of employees, quarterly"),
)

TARGET = "y"                 # 1 when the customer subscribed
ROW_ID = "row_id"            # position in the original file, which is in date order
YEAR = "year"                # inferred from the date order
PERIOD = "period"            # "YYYY-MM", for plots over time

RAW_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys(c.raw_name for c in FEATURES)) + (TARGET,)
LEAKY_COLUMNS: frozenset[str] = frozenset(c.name for c in FEATURES if c.known_at is KnownAt.AFTER_CALL)


def columns_in(groups: set[Group] | None = None) -> list[Column]:
    """Feature columns, optionally limited to some groups, in schema order."""
    return [c for c in FEATURES if groups is None or c.group in groups]
