"""Inference pipeline modules and production-style inspection engine."""

from circuitsentry.inference.engine import (
    DECISION_NO_ALERT,
    DECISION_REVIEW,
    SUPPORTED_CATEGORIES,
    BundleIntegrityError,
    CircuitSentryEngine,
    InspectionResult,
    InvalidInputError,
    ROIConfig,
    UnsupportedCategoryError,
)
from circuitsentry.inference.input_validation import (
    CATEGORY_HUMAN_LABELS,
    UNSUPPORTED_IMAGE_USER_MESSAGE,
    PCBInputValidator,
    PCBValidationResult,
    ValidationStatus,
)

__all__ = [
    "BundleIntegrityError",
    "CATEGORY_HUMAN_LABELS",
    "CircuitSentryEngine",
    "DECISION_NO_ALERT",
    "DECISION_REVIEW",
    "InspectionResult",
    "InvalidInputError",
    "PCBInputValidator",
    "PCBValidationResult",
    "ROIConfig",
    "SUPPORTED_CATEGORIES",
    "UNSUPPORTED_IMAGE_USER_MESSAGE",
    "UnsupportedCategoryError",
    "ValidationStatus",
]
