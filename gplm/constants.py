"""Project constants used in GPLM"""

from __future__ import annotations

SNAP_TO_A = {
    2: 0.0769,
    3: 0.0833,
    4: 0.0909,
    6: 0.1000,
    8: 0.1111,
    11: 0.1250,
    13: 0.1429,
    17: 0.1667,
    21: 0.2000,
    25: 0.2500,
    33: 0.3333,
    40: 0.4000,
    50: 0.5000,
    59: 0.5882,
    67: 0.6667,
    72: 0.7143,
    78: 0.7692,
    84: 0.8333,
    91: 0.9091,
    99: 1.0000,
}

TEMPORAL_EDGE_KINDS = {"temporal", "time", "sublink", "progenitor", "temporal_progenitor"}
HOST_EDGE_KINDS = {"host", "spatial", "within", "host_edge"}

DEFAULT_FIELDS = ("M_star", "M_gas")
LOG_FIELDS = {"M_star", "M_gas", "M_wind", "M_bh", "SFR", "SubhaloSFR"}
BACKGROUND_FIELDS = {"M_halo"}

MASS_UNIT_TO_MSUN_OVER_H = 1.0e10
DEFAULT_MASS_LOG_EPS = 0.1
MASS_ZERO_EPS = 1.0e-6
