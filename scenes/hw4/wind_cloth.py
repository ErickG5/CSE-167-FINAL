import numpy as np
from scenes.hw4.cloth import make_scene as make_cloth
from scenes.hw4.geometry import make_cloth_grid, make_fluid_box

def make_scene():
    cloth = make_cloth()

    # Create a rectangular flag
    nx, ny = 31, 17
    sx, sy = 1.6, 0.8

    positions, triangles, dx, dy = make_cloth_grid(
        nx, ny, sx, sy)

    # Rotate the cloth into a vertical flag
    positions[:, 1] = positions[:, 2] + 0.25
    positions[:, 2] = positions[:, 0]
    positions[:, 0] = 0.0

    # Pin the entire left edge
    inv_masses = np.ones(len(positions), dtype=np.float32)
    inv_masses[::nx] = 0.0

    cloth['positions'] = positions
    cloth['triangles'] = triangles
    cloth['inv_masses'] = inv_masses
    cloth['cloth_grid_size'] = (nx, ny)
    cloth['spacing'] = (dx, dy)

    # Create a visible flagpole
    pole_vertices = []
    pole_normals = []
    pole_triangles = []

    segments = 24
    radius = 0.025

    for i in range(segments):
        angle = 2 * np.pi * i / segments
        x = np.cos(angle)
        z = np.sin(angle)

        pole_vertices.extend([
            (radius * x, -1.0, -0.8 + radius * z),
            (radius * x, 0.72, -0.8 + radius * z)
        ])

        pole_normals.extend([
            (x, 0.0, z),
            (x, 0.0, z)
        ])

        a = 2 * i
        b = 2 * ((i + 1) % segments)

        pole_triangles.extend([
            (a, a + 1, b),
            (a + 1, b + 1, b)
        ])

    cloth['collision_mesh'] = {
        'vertices': np.array(pole_vertices, dtype=np.float32),
        'vertex_normals': np.array(pole_normals, dtype=np.float32),
        'triangles': np.array(pole_triangles, dtype=np.uint32)
    }

    # Create the fluid domain
    fx, fy, fz = 32, 32, 32
    lx, ly, lz = 4.0, 4.0, 4.0

    fluid_positions, dx, dy, dz = make_fluid_box(
        fx, fy, fz, lx, ly, lz)

    velocities = np.zeros_like(fluid_positions)
    density = np.zeros_like(fluid_positions)

    windSpeed = 8.0

    for i in range(len(fluid_positions)):
        x, y, z = fluid_positions[i]

        gust = 1.0 + 0.15 * np.sin(3.0 * x)

        velocities[i][1] = (
            windSpeed * gust * ly / (2 * lz)
            * np.sin(2 * np.pi * y / ly)
            * np.sin(np.pi * z / lz)
        )

        velocities[i][2] = (
            windSpeed * gust
            * np.cos(2 * np.pi * y / ly)
            * np.cos(np.pi * z / lz)
        )

    cloth['fluid'] = {
        'positions': fluid_positions,
        'velocities': velocities,
        'density': density,
        'fluid_grid_size': (fx, fy, fz),
        'room_size': (lx, ly, lz),
        'spacing': (dx, dy, dz)
    }

    # Camera and background
    cloth['cam_pos'] = (-2.8, 0.5, 0.7)
    cloth['cam_target'] = (0.0, 0.0, 0.0)
    cloth['background_color'] = (0.35, 0.55, 0.8)

    return cloth