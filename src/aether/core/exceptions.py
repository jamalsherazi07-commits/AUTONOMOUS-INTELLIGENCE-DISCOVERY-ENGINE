"""Domain exceptions for Project JK AETHER."""


class AetherError(Exception):
    """Base exception for all AETHER errors."""


class ReadOnlyViolationError(AetherError):
    """Raised when an operation attempts a disallowed write/actuation against a read-only source."""


class VerificationError(AetherError):
    """Raised when a model or discovery fails mandatory verification gates."""


class InsufficientDataError(AetherError):
    """Raised when a dataset lacks sufficient samples or variance for inference."""


class ModelNotFittedError(AetherError):
    """Raised when prediction or simulation is requested before fitting a world model."""


class RollbackError(AetherError):
    """Raised when knowledge version rollback cannot locate or restore a target snapshot."""
