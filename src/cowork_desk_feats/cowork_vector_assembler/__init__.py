"""Batch-invariant coworking vector assembly subpackage."""

from cowork_desk_feats.cowork_vector_assembler.contracts import (
    AssembledBatchPacket,
    AssembledVectorRow,
    BatchInvarianceCheckResult,
    DeskFeatureInputRow,
)
from cowork_desk_feats.cowork_vector_assembler.service import CoworkVectorAssemblerService

__all__ = [
    "AssembledBatchPacket",
    "AssembledVectorRow",
    "BatchInvarianceCheckResult",
    "CoworkVectorAssemblerService",
    "DeskFeatureInputRow",
]
