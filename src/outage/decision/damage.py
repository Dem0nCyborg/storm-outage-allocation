"""Damage of a crew allocation (Phase 6, roadmap 10.1). Settings: ``config/decision.yaml``.

One county, one scenario (customer-hours lost):

* ``O = peak_frac x customers``          customers out at the peak
* ``h``                                  restoration hours given that peak (Phase 5 model's mean)
* ``r = O / customers_per_crew``         crews the outage needs to restore in ``h`` hours
* ``crews = L + x + delta z``            the county's own crews, crews placed before the storm,
  reserve crews sent after the peaks are known (worth ``delta`` each: they arrive late)
* ``hours = h (r / crews) ** e``         ``r`` crews restore at the historical pace (roadmap)
* ``damage = O x hours = A x crews ** -e`` with ``A = O h r ** e``

Every crew number is in units of ``customers_per_crew``; scaling it multiplies every damage by
the same constant, so allocations and percentage regret do not depend on it.

Changes from the roadmap (``docs/decisions.md``, 2026-11-29): the county's own crews ``L``
replace ``min_crews`` (damage is then smooth and convex in the crews, so the optimum is exact),
and crews are continuous crew-equivalents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DamageParams:
    elasticity: float  # e in (0, 1]
    customers_per_crew: float
    local_capacity: float  # own crews restore an outage of this share of customers at h hours

    def __post_init__(self):
        if not 0 < self.elasticity <= 1:
            raise ValueError(f"elasticity must lie in (0, 1], got {self.elasticity}")
        if self.customers_per_crew <= 0 or self.local_capacity <= 0:
            raise ValueError("customers_per_crew and local_capacity must be positive")


def customers_out(peak_frac, customers) -> np.ndarray:
    return np.clip(np.asarray(peak_frac, float), 0.0, 1.0) * np.asarray(customers, float)


def coefficients(peak_frac, customers, hours, p: DamageParams) -> np.ndarray:
    """A = O h r^e, broadcast over scenarios: damage = A x crews^-e."""
    out = customers_out(peak_frac, customers)
    r = out / p.customers_per_crew
    return out * np.asarray(hours, float) * r**p.elasticity


def local_crews(customers, p: DamageParams) -> np.ndarray:
    """L: each county's own crews (always at work, never moved)."""
    return p.local_capacity * np.asarray(customers, float) / p.customers_per_crew


def damage(A, crews, elasticity: float) -> np.ndarray:
    """Total damage over the last axis (counties): sum A crews^-e."""
    A, crews = np.asarray(A, float), np.asarray(crews, float)
    if np.any(crews <= 0):
        raise ValueError("crews at work must be positive (own crews L > 0)")
    return (A * crews**-elasticity).sum(axis=-1)


def hours_with_crews(hours, peak_frac, customers, crews, p: DamageParams) -> np.ndarray:
    """Restoration hours with `crews` at work (roadmap 10.1's crew_speedup, for reporting)."""
    r = customers_out(peak_frac, customers) / p.customers_per_crew
    return np.asarray(hours, float) * (r / np.asarray(crews, float)) ** p.elasticity
