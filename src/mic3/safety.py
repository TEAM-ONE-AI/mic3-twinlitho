"""Physics-informed safety interlocks and dose budgets for agentic microscopy."""

from __future__ import annotations

from dataclasses import dataclass, field


class SafetyViolation(ValueError):
    """Raised when an instrument command exceeds physical or dose bounds."""


@dataclass(frozen=True)
class SafetyBounds:
    """Physical hardware and beam-damage bounds for microscope control."""

    max_dose_per_step: float
    total_dose_budget: float
    param_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    dose_unit: str = "e-/A^2"

    def validate_params(self, params: dict[str, float]) -> None:
        for key, value in params.items():
            if key in self.param_limits:
                lo, hi = self.param_limits[key]
                if not (lo <= value <= hi):
                    raise SafetyViolation(
                        f"Parameter '{key}'={value} outside safe bounds [{lo}, {hi}]."
                    )


@dataclass
class DoseBudget:
    """Tracks cumulative exposure and blocks acquisitions exceeding budget."""

    bounds: SafetyBounds
    used_dose: float = 0.0
    history: list[float] = field(default_factory=list)

    @property
    def remaining(self) -> float:
        return max(0.0, self.bounds.total_dose_budget - self.used_dose)

    def request_acquisition(self, dose: float, params: dict[str, float] | None = None) -> float:
        if dose <= 0:
            raise SafetyViolation(f"Acquisition dose must be positive, got {dose}.")
        if dose > self.bounds.max_dose_per_step:
            raise SafetyViolation(
                f"Step dose {dose} {self.bounds.dose_unit} exceeds per-step limit "
                f"{self.bounds.max_dose_per_step} {self.bounds.dose_unit}."
            )
        if self.used_dose + dose > self.bounds.total_dose_budget:
            raise SafetyViolation(
                f"Requested dose {dose} {self.bounds.dose_unit} exceeds remaining budget "
                f"{self.remaining:.3f} {self.bounds.dose_unit}."
            )
        if params:
            self.bounds.validate_params(params)
        self.used_dose += dose
        self.history.append(dose)
        return self.remaining
