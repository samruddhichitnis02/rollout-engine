"""Model interface + built-in models. Importing this package registers them."""

from rollout_engine.models import persistence, vit  # noqa: F401  (registers the models)
from rollout_engine.models.base import (
    StepModel,
    available_models,
    build_model,
    count_parameters,
    load_checkpoint,
    register_model,
    save_checkpoint,
)

__all__ = [
    "StepModel",
    "available_models",
    "build_model",
    "count_parameters",
    "load_checkpoint",
    "register_model",
    "save_checkpoint",
]
