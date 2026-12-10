import numpy as np
from scenes.hw4.geometry import make_fluid_box


def make_scene():
    #number of total cells
    nx = 32
    ny = 24
    nz = 32

    #physical size of the box
    sx = 2.4
    sy = 1.8
    sz = 2.4

    #using our new geometry function
    positions, dx, dy, dz = make_fluid_box(nx, ny, nz,sx, sy, sz)

    #gets total number of cells
    num_cells = nx * ny * nz

    #holds 3d velocity
    velocities =np.zeros((num_cells, 3), dtype=np.float32)

    #stored as a float3 so we can give it different colors
    density = np.zeros((num_cells, 3), dtype=np.float32)

    #gets center of the cells
    centerX = nx//2
    centerY = ny//2
    centerZ = nz//2

    #strength of swirl
    swirlStrength = 0.03

    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                #gets the index for 1d array
                index = x + y * nx + z * nx * ny

                #tells you were each cell is relative to the center
                rx = x - centerX
                rz = z - centerZ

                #rotates the velocity vector 90 degrees and does it using the swirl strength
                velocities[index][0] = -rz * swirlStrength
                velocities[index][1] = 0.0
                velocities[index][2] = rx * swirlStrength

    # Add small spherical smoke blobs so they remain visible after diffusion.
    def addBlob(cx, cy, cz, radius, color):
        radiusSquared = radius * radius

        for z in range(max(0, cz - radius), min(nz, cz + radius + 1)):
            for y in range(max(0, cy - radius), min(ny, cy + radius + 1)):
                for x in range(max(0, cx - radius), min(nx, cx + radius + 1)):
                    dxCell = x - cx
                    dyCell = y - cy
                    dzCell = z - cz

                    if(dxCell * dxCell+ dyCell * dyCell+ dzCell * dzCell<= radiusSquared):
                        index = x + y * nx + z * nx * ny
                        density[index] = color

    #adds blobs
    addBlob(centerX - 8,centerY,centerZ,2,[100.0, 0.0, 0.0])
    addBlob(centerX,centerY + 5,centerZ - 8,2,[0.0, 100.0, 0.0])
    addBlob(centerX + 8,centerY - 4,centerZ + 5,2,[0.0, 0.0, 100.0])

    return {
        'positions': positions,
        'velocities': velocities,
        'density': density,
        'fluid_grid_size':(nx, ny, nz),
        'room_size':(sx, sy, sz),
        'spacing':(dx, dy, dz),
        'substeps': 1,
        'iterations': 20,
        'show_particles':True,
        'cam_pos':(3.2, 2.5, 3.2),
        'cam_target':(0.0, 0.0, 0.0),
        'cam_up':(0.0, 1.0, 0.0),
        'background_color':(0.08, 0.08, 0.12),
    }
