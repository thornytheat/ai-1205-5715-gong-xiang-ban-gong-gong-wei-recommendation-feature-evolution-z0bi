"""Feature-view generation registry and cross-generation bridging subpackage."""

from cowork_desk_feats.hub_schema_vault.contracts import (
    BridgedFeatureFrame,
    BridgeTransformRule,
    FeatureSlotSpec,
    FeatureViewGeneration,
    GenerationSummary,
    ViewActivationReceipt,
    WindowConflictReport,
)
from cowork_desk_feats.hub_schema_vault.service import HubSchemaVaultService

__all__ = [
    "BridgedFeatureFrame",
    "BridgeTransformRule",
    "FeatureSlotSpec",
    "FeatureViewGeneration",
    "GenerationSummary",
    "HubSchemaVaultService",
    "ViewActivationReceipt",
    "WindowConflictReport",
]
