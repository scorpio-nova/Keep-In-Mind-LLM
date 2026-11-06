# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Jacobian lens: fit and apply the average input-output Jacobian as a readout
of decoder-transformer residuals.

Vendored from https://github.com/anthropics/jacobian-lens (Apache-2.0) rather
than pip-installed, so the estimator can be read and modified alongside the
experiments that depend on it; see ./NOTICE for what was changed. Upstream's
``hf.py`` adapter is dropped, and :mod:`jlens.qwen3_5` supplies the
``LensModel`` for the checkpoint studied here.
"""

from jlens._logging import configure_logging
from jlens.fitting import fit, jacobian_for_prompt
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens
from jlens.protocol import LensModel

__all__ = [
    "ActivationRecorder",
    "JacobianLens",
    "LensModel",
    "configure_logging",
    "fit",
    "jacobian_for_prompt",
]
