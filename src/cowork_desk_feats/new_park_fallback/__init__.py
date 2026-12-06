"""New coworking campus cold-start similarity bridge and OOD guard subpackage."""

from cowork_desk_feats.new_park_fallback.contracts import (
    AnchorMatch,
    CampusAmenityProfile,
    ColdParkFallbackDecision,
    MatureAnchorIndex,
)
from cowork_desk_feats.new_park_fallback.service import NewParkFallbackService

__all__ = [
    "AnchorMatch",
    "CampusAmenityProfile",
    "ColdParkFallbackDecision",
    "MatureAnchorIndex",
    "NewParkFallbackService",
]
