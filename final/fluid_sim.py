import numpy as np
import slangpy as spy
import buffer
import device
from scenes.hw4.geometry import make_fluid_box


def make_flag_wind():
    # Create the fluid domain
    fx, fy, fz = 32, 32, 32
    lx, ly, lz = 10.0, 8.0, 6.0

    fluid_positions, dx, dy, dz = make_fluid_box(
        fx, fy, fz, lx, ly, lz)

    velocities = np.zeros_like(fluid_positions)
    density = np.zeros_like(fluid_positions)

    windSpeed = 8.0

    for i in range(len(fluid_positions)):
        x, y, z = fluid_positions[i]

        gust = 1.0 + 0.15 * np.sin(3.0 * z)

        velocities[i][1] = (
            windSpeed * gust * ly / (2 * lx)
            * np.sin(2 * np.pi * y / ly)
            * np.sin(np.pi * x / lx)
        )

        velocities[i][0] = (
            windSpeed * gust
            * np.cos(2 * np.pi * y / ly)
            * np.cos(np.pi * x / lx)
        )

    return {
        'positions': fluid_positions,
        'velocities': velocities,
        'density': density,
        'fluid_grid_size': (fx, fy, fz),
        'room_size': (lx, ly, lz),
        'spacing': (dx, dy, dz)
    }


def initialize_fluid(slang_device, fluid, iterations=10):
    num_fluid_cells = len(fluid['positions'])

    # Some temporary buffers we need for the simulation
    old_velocities = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['velocities'].copy(), 'float3')
    scratch_velocities = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['velocities'].copy(), 'float3')
    old_density = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['density'].copy(), 'float3')
    scratch_density = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['density'].copy(), 'float3')

    #fluid buffers
    fluid_velocities = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['velocities'].copy(), 'float3')
    fluid_density = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['density'].copy(), 'float3')
    target_velocities = buffer.structured_typed_buffer_from_numpy(
        slang_device, fluid['velocities'].copy(), 'float3')

    # The compute shaders we will use.
    predict = device.load_compute_shader(
        slang_device, 'hw4/final3D.slang', 'predict')
    project = device.load_compute_shader(
        slang_device, 'hw4/final3D.slang', 'project_constraints')
    update = device.load_compute_shader(
        slang_device, 'hw4/final3D.slang', 'update_velocity')

    wind = device.load_compute_shader(
        slang_device, 'hw4/windClothInteraction.slang', 'apply_wind')
    sustain_wind = device.load_compute_shader(
        slang_device, 'hw4/windClothInteraction.slang', 'sustain_wind')

    simulation_time = 0.0

    def begin_frame():
        presIn = buffer.structured_typed_buffer_from_numpy(
            slang_device,np.zeros(num_fluid_cells, dtype=np.float32),'float')
        presOut = buffer.structured_typed_buffer_from_numpy(
            slang_device,np.zeros(num_fluid_cells, dtype=np.float32),'float')
        d = buffer.structured_typed_buffer_from_numpy(
            slang_device,np.zeros(num_fluid_cells, dtype=np.float32),'float')

        return presIn, presOut, d

    def step(command_encoder, dt, positions, velocities,
             inv_masses, num_particles, pressure_buffers):

        nonlocal scratch_velocities
        nonlocal scratch_density
        nonlocal fluid_density
        nonlocal simulation_time

        presIn, presOut, d = pressure_buffers

        simulation_time += dt
        sustain_wind.kernel.dispatch(
            thread_count=[num_fluid_cells, 1, 1],
            command_encoder=command_encoder,
            fluid_velocities=fluid_velocities,
            target_velocities=target_velocities,
            num_particles=num_fluid_cells,
            dt=dt,
            time=simulation_time,grid_size=spy.int3(fluid['fluid_grid_size']))
        command_encoder.global_barrier()

        # Predict position
        predict.kernel.dispatch(
            thread_count=[num_fluid_cells, 1, 1],
            command_encoder=command_encoder,
            velocities=fluid_velocities, old_velocities=old_velocities,
            density=fluid_density, old_density=old_density,
            spacing=spy.float3(fluid['spacing']),
            grid_size=spy.int3(fluid['fluid_grid_size']),
            num_particles=num_fluid_cells, dt=dt)
        command_encoder.global_barrier()

        # Project constraints using Jacobi iterations
        srcV, dstV = old_velocities, scratch_velocities
        srcD, dstD = fluid_density, scratch_density
        srcPres, dstPres = presIn, presOut

        for _ in range(iterations):
            project.kernel.dispatch(
                thread_count=[num_fluid_cells, 1, 1],
                command_encoder=command_encoder,
                velocities_in=srcV, velocities_out=dstV,
                density_in=srcD, density_out=dstD,
                old_density= old_density,
                divergence=d,
                pressure_in=srcPres,
                pressure_out=dstPres,
                spacing=spy.float3(fluid['spacing']),
                grid_size=spy.int3(fluid['fluid_grid_size']),
                num_particles=num_fluid_cells)
            command_encoder.global_barrier()
            srcD, dstD = dstD, srcD
            srcPres, dstPres = dstPres, srcPres

        fluid_density, scratch_density = srcD, dstD

        # Update velocity
        update.kernel.dispatch(
            thread_count=[num_fluid_cells, 1, 1],
            command_encoder=command_encoder,
            velocities=fluid_velocities, old_velocities=old_velocities,
            density=fluid_density, old_density=old_density,
            pressure=srcPres,
            spacing=spy.float3(fluid['spacing']),
            grid_size=spy.int3(fluid['fluid_grid_size']),
            num_particles=num_fluid_cells, dt=dt)
        command_encoder.global_barrier()

        wind.kernel.dispatch(
            thread_count=[num_particles, 1, 1],
            command_encoder=command_encoder,
            positions=positions,
            velocities=velocities,
            inv_masses=inv_masses,
            fluid_velocities=fluid_velocities,
            room_size=spy.float3(fluid['room_size']),
            spacing=spy.float3(fluid['spacing']),
            grid_size=spy.int3(fluid['fluid_grid_size']),
            num_particles=num_particles,
            dt=dt)
        command_encoder.global_barrier()

    return begin_frame, step