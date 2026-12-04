"""Common result container shared by the three optimisation stages."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class ModelResult:
    key: str                      # "original" | "non_convex" | "restored"
    label: str                    # human readable name
    objective_formula: str        # objective as formulated
    x: np.ndarray                 # optimised hourly consumption (kWh)
    objective_value: float        # objective value *as formulated* for this stage
    tariff_cost: float            # sum_t p_t x_t, the actual tariff cost of the schedule
    total_consumption: float      # sum_t x_t (kWh)
    status: str                   # solver / analysis status
    solver: str                   # which backend produced the solution
    dcp_cvxpy: Optional[bool]     # CVXPY problem.is_dcp(); None if CVXPY not installed
    dcp_note: str = ""
    curvature: str = ""           # analytic curvature of the objective
    max_violation: float = 0.0    # largest constraint violation of x
    extras: dict = field(default_factory=dict)
