import numpy as np
from scenes.hw4.geometry import make_cloth_grid


def make_scene():
    # Grid resolution
    nx, ny = 64, 48

    # Physical room dimensions
    sx, sy = 2.4, 1.8

    dx = sx / nx
    dy = sy / ny

    # Reuse the existing grid geometry
    positions, triangles, _, _ = \
        make_cloth_grid(nx, ny, sx, sy)

    # Place grid cell centers on the XZ plane
    x = (np.arange(nx) + 0.5) * dx - sx / 2
    z = (np.arange(ny) + 0.5) * dy - sy / 2

    positions[:, 0] = np.tile(x, ny)
    positions[:, 1] = 0.0
    positions[:, 2] = np.repeat(z, nx)

    # Keep the visualization grid stationary
    inv_masses = np.zeros(len(positions), dtype=np.float32)
    velocities = np.zeros_like(positions)

    # Initial smoke density
    density = np.zeros(nx * ny, dtype=np.float32)
    density[(ny // 2) * nx + nx // 2] = 1.0

    return {
        'positions': positions,
        'velocities': velocities,
        'inv_masses': inv_masses,
        'triangles': triangles,

        'cloth_grid_size': (nx, ny),
        'spacing': (dx, dy),

        'room_size': (sx, sy),
        'density': density,

        'substeps': 1,
        'iterations': 20,

        'planes': np.array([
            [0.0, 1.0, 0.0, -1.0],
        ], dtype=np.float32),

        # Overhead camera
        'cam_pos': (0.0, 4.0, 0.0),
        'cam_target': (0.0, 0.0, 0.0),
        'cam_up': (0.0, 0.0, -1.0),
    }