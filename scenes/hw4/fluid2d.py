import numpy as np
from scenes.hw4.geometry import make_cloth_grid

def make_scene():

    #Number of cells in each direction
    nx = 64
    ny = 48

    #Physical size of the room
    sx = 2.4
    sy = 1.8

    #Size of each cell
    dx = sx / nx
    dy = sy / ny

    #Generate grid geometry for visualization
    positions, triangles, _, _ = make_cloth_grid(nx, ny, sx, sy)

    #Total number of cells
    num_cells = nx * ny

    #Set the position of every cell
    for y in range(ny):
        for x in range(nx):

            index = y * nx + x

            positions[index][0] = x * dx + dx / 2 - sx / 2
            positions[index][1] = 0.0
            positions[index][2] = y * dy + dy / 2 - sy / 2

    #add smoke to the center cell
    center_x = nx // 2
    center_y = ny // 2
    center_index = center_y * nx + center_x

    #Every cell starts with zero velocity
    velocities = np.zeros((num_cells, 3), dtype=np.float32)
    #generates a rotational velocity field
    for y in range(ny):
        for x in range(nx):
            #this is jsut getting the index so we can index the velocity array
            index = y * nx + x

            #tells you were each cell is realtive to the center
            rx = x - center_x
            ry = y - center_y

            #rotates the velocity vector 90 degrees
            #0.003 is basically just controlling the strength of the swirl
            velocities[index][0] = -ry * 0.03
            velocities[index][2] =  rx * 0.03

    #Every cell starts with zero density
    density = np.zeros((num_cells,3), dtype=np.float32)

    #places smoke in different parts of room
    #since we are representing density using a float3 we can actually represent these using different colors
    density[center_y *nx + (center_x - 15)] = [100.0, 0.0, 0.0]
    density[(center_y -10) * nx + center_x] = [0.0, 100.0, 0.0]
    density[center_y *nx + (center_x + 15)] = [0.0, 0.0, 100.0]

    #Keep the visualization mesh stationary
    inv_masses = np.zeros(num_cells, dtype=np.float32)

    return {
        'positions': positions,
        'velocities': velocities,
        'density': density,
        'triangles': triangles,
        'inv_masses': inv_masses,

        'cloth_grid_size': (nx, ny),
        'room_size': (sx, sy),
        'spacing': (dx, dy),
        'fluid_grid_size': (nx, ny),

        'substeps': 1,
        'iterations': 20,

        'planes': np.array([
            [0.0, 1.0, 0.0, -1.0],
        ], dtype=np.float32),

        # Camera looking directly down
        'cam_pos': (0.0, 4.0, 0.0),
        'cam_target': (0.0, 0.0, 0.0),
        'cam_up': (0.0, 0.0, -1.0),
    }