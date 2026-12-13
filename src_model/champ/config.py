"""Configuration and ablation semantics for the local CHAMP reproduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

AblationName = Literal[
    "full",
    "no_weather",
    "no_poi",
    "no_external",
    "no_fusion",
    "no_hierarchy",
    "no_regression_pool",
    "no_epm",
]

ABLATION_NAMES: tuple[AblationName, ...] = (
    "full",
    "no_weather",
    "no_poi",
    "no_external",
    "no_fusion",
    "no_hierarchy",
    "no_regression_pool",
    "no_epm",
)


@dataclass(frozen=True)
class ChampConfig:
    """Paper defaults plus an explicit, mutually exclusive ablation profile."""

    embed_dim: int = 128
    source_hidden: int = 32
    event_hidden: int = 48
    dropout: float = 0.3
    temporal_radius: int = 1
    spatial_radius: int = 1
    delta_weight: float = 0.001
    lambda_event: float = 0.2
    lambda_cons: float = 0.01
    lambda_smooth: float = 0.001
    pos_weight: float = 2.0
    neg_weight: float = 1.0
    ablation: AblationName = "full"
    assumption_profile: str = "independent_paper_v1"

    def __post_init__(self) -> None:
        self.validate()

    @property
    def source_embed_dim(self) -> int:
        """Descriptive alias used by model-building code."""

        return self.embed_dim

    @property
    def source_hidden_dim(self) -> int:
        return self.source_hidden

    @property
    def event_hidden_dim(self) -> int:
        return self.event_hidden

    def validate(self) -> None:
        if self.ablation not in ABLATION_NAMES:
            expected = ", ".join(ABLATION_NAMES)
            raise ValueError(
                f"Unknown CHAMP ablation {self.ablation!r}; expected one of: {expected}"
            )
        for name in ("embed_dim", "source_hidden", "event_hidden"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        for name in ("temporal_radius", "spatial_radius"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "delta_weight",
            "lambda_event",
            "lambda_cons",
            "lambda_smooth",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("pos_weight", "neg_weight"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not self.assumption_profile.strip():
            raise ValueError("assumption_profile cannot be empty")

    def effective_flags(self) -> dict[str, bool]:
        """Resolve the selected named ablation into concrete module switches."""

        flags = {
            "use_clinical": True,
            "use_weather": True,
            "use_poi": True,
            "use_fusion": True,
            "use_hierarchy": True,
            "use_regression_pool": True,
            "use_epm": True,
            "use_ecc": True,
        }
        if self.ablation == "no_weather":
            flags["use_weather"] = False
        elif self.ablation == "no_poi":
            flags["use_poi"] = False
        elif self.ablation == "no_external":
            flags["use_weather"] = False
            flags["use_poi"] = False
        elif self.ablation == "no_fusion":
            flags["use_fusion"] = False
        elif self.ablation == "no_hierarchy":
            flags["use_hierarchy"] = False
            flags["use_regression_pool"] = False
        elif self.ablation == "no_regression_pool":
            flags["use_regression_pool"] = False
        elif self.ablation == "no_epm":
            flags["use_epm"] = False
            flags["use_ecc"] = False
        return flags

    @property
    def flags(self) -> dict[str, bool]:
        """Property alias for serialization and interactive inspection."""

        return self.effective_flags()

    def effective_lambdas(self) -> dict[str, float]:
        flags = self.effective_flags()
        return {
            "event": self.lambda_event if flags["use_epm"] else 0.0,
            "cons": self.lambda_cons if flags["use_hierarchy"] else 0.0,
            "smooth": (
                self.lambda_smooth
                if flags["use_hierarchy"] and flags["use_regression_pool"]
                else 0.0
            ),
        }

    def to_manifest(self) -> dict[str, Any]:
        """Return a JSON-serializable record of requested and effective settings."""

        manifest = asdict(self)
        manifest["ablation"] = cast(str, self.ablation)
        manifest["implementation_origin"] = "independent_from_paper"
        manifest["effective_flags"] = self.effective_flags()
        manifest["effective_lambdas"] = self.effective_lambdas()
        return manifest

    def manifest(self) -> dict[str, Any]:
        """Backward-friendly method alias."""

        return self.to_manifest()
