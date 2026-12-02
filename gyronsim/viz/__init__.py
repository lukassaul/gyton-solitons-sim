"""Visualization: diagnostics, validation plots, field maps, spin-sphere maps, VTK export.

All plotting uses the non-interactive Agg backend, so it works on headless runs.
"""

import matplotlib

matplotlib.use("Agg")

from . import diagnostics, fields, sphere, validation, vtk  # noqa: E402,F401
