"""Dependency-free VTK export for 3D fields (opens in ParaView, VisIt, pyvista).

Legacy-format binary STRUCTURED_POINTS: one file per snapshot, scalars and vectors on a uniform grid.
"""

from pathlib import Path

import numpy as np


def write_structured_points(path, origin, spacing, scalars=None, vectors=None, title="gyronsim"):
    """Write fields on a uniform grid.

    Arrays are indexed [ix, iy, iz] (shape nx, ny, nz); vectors have a trailing axis of length 3.
    """
    scalars = scalars or {}
    vectors = vectors or {}
    shapes = {np.asarray(a).shape for a in scalars.values()} | {np.asarray(a).shape[:3] for a in vectors.values()}
    if len(shapes) != 1:
        raise ValueError(f"all fields must share one grid shape, got {shapes}")
    nx, ny, nz = shapes.pop()
    path = Path(path)
    with open(path, "wb") as f:
        head = (
            "# vtk DataFile Version 3.0\n"
            f"{title[:255]}\n"
            "BINARY\n"
            "DATASET STRUCTURED_POINTS\n"
            f"DIMENSIONS {nx} {ny} {nz}\n"
            f"ORIGIN {origin[0]} {origin[1]} {origin[2]}\n"
            f"SPACING {spacing[0]} {spacing[1]} {spacing[2]}\n"
            f"POINT_DATA {nx * ny * nz}\n"
        )
        f.write(head.encode())
        # VTK wants x varying fastest: transpose [ix,iy,iz] -> [iz,iy,ix] before flattening.
        for name, a in scalars.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
            f.write(np.ascontiguousarray(np.asarray(a, ">f4").transpose(2, 1, 0)).tobytes())
            f.write(b"\n")
        for name, a in vectors.items():
            f.write(f"VECTORS {name} float\n".encode())
            f.write(np.ascontiguousarray(np.asarray(a, ">f4").transpose(2, 1, 0, 3)).tobytes())
            f.write(b"\n")
    return path
