"""Adapted whole-solver benchmarks for UATR."""

from .aaco import AACO
from .aedga import AEDGA
from .lemo import LEMODist
from .pga import PGA
from .seaa import SEAA

BASELINES = {
    "lemo-dist": LEMODist,
    "pga-vns": PGA,
    "seaa": SEAA,
    "aaco-nc": AACO,
    "aedga": AEDGA,
}
