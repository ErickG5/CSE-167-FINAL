import slangpy as spy
import device
import buffer
import window
import math
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from hw3 import hw3_scene
import json
import runpy
from hw4 import bvh
from hw4 import record
import imageio.v2 as imageio
from pathlib import Path
from final.fluid_sim import make_flag_wind, initialize_fluid


def final_lake(args):
    slang_device = spy.create_device()
    fluid = make_flag_wind()
    begin_fluid_frame, step_fluid = initialize_fluid(slang_device, fluid)

    compute_shader = device.load_compute_shader(
        slang_device, 'final/lake_tracer.slang')

    img = buffer.create_texture_2d(
        slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)
    
    nx, ny = 8, 12

    poles = [
        (-2.1, 1.108, 0.2),
        (2.2, 1.114, 0.5),
        (-1.55, 1.045, -1.15),
        (1.65, 1.065, -0.85),
    ]

    height, width = 0.7, 1.1

    dx_down = height / (nx - 1)
    dy_out = width / (ny - 1)

    cloth_positions = []
    inv_masses = []
    cloth_triangles = []

    for pole_x, pole_top, pole_z in poles:
        offset = len(cloth_positions)

        for gy in range(ny):
            for gx in range(nx):
                cloth_positions.append([
                    pole_x + gy * dy_out,
                    pole_top - gx * dx_down,
                    pole_z
                ])

                inv_masses.append(0.0 if gy == 0 else 1.0)

        for gy in range(ny - 1):
            for gx in range(nx - 1):
                a = offset + gx + gy * nx
                b = a + 1
                c = a + nx
                d = c + 1

                cloth_triangles.append([a, b, d])
                cloth_triangles.append([a, d, c])

    cloth_positions = np.array(cloth_positions, dtype=np.float32)
    cloth_triangles = np.array(cloth_triangles, dtype=np.uint32)
    inv_masses = np.array(inv_masses, dtype=np.float32)

    num_particles = len(cloth_positions)
    num_cloth_tri = len(cloth_triangles)

    cloth_pos = buffer.structured_typed_buffer_from_numpy(
        slang_device, cloth_positions, 'float3')

    cloth_tri = buffer.structured_typed_buffer_from_numpy(
        slang_device, cloth_triangles, 'uint3')

    cloth_inv_masses = buffer.structured_typed_buffer_from_numpy(
        slang_device, inv_masses, 'float')

    cloth_velocities = buffer.structured_typed_buffer_from_numpy(
        slang_device, np.zeros((num_particles, 3), dtype=np.float32), 'float3')

    old_positions = buffer.structured_typed_buffer_from_numpy(
        slang_device, cloth_positions.copy(), 'float3')

    scratch_positions = buffer.structured_typed_buffer_from_numpy(
        slang_device, cloth_positions.copy(), 'float3')

    bindings['cloth_pos'] = cloth_pos
    bindings['cloth_tri'] = cloth_tri
    bindings['num_cloth_tri'] = num_cloth_tri

    predict = device.load_compute_shader(
        slang_device,
        'hw4/hw4_2.slang',
        'predict'
    )

    project = device.load_compute_shader(
        slang_device,
        'final/cloth_constraints.slang',
        'project_constraints'
    )

    update_cloth = device.load_compute_shader(
        slang_device,
        'final/cloth.slang',
        'update_velocity'
    )

    grid_size = spy.int2(nx, ny)
    spacing = spy.float2(dx_down, dy_out)

    fps = getattr(args, 'fps', 60)
    if not fps:
        fps = 60

    frame_dt = 1.0 / fps
    substeps = 4
    iterations = 10
    sim_time = 0.0
    dt = frame_dt / substeps

    def step_cloth(command_encoder):
        nonlocal cloth_pos, scratch_positions, sim_time, dt

        pressure_buffers = begin_fluid_frame()

        for _ in range(substeps):
            step_fluid(
                command_encoder,
                dt,
                cloth_pos,
                cloth_velocities,
                cloth_inv_masses,
                num_particles,
                pressure_buffers
            )

            predict.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=cloth_pos,
                old_positions=old_positions,
                velocities=cloth_velocities,
                inv_masses=cloth_inv_masses,
                num_particles=num_particles,
                dt=dt
            )
            sim_time += dt
            
            command_encoder.global_barrier()

            src = cloth_pos
            dst = scratch_positions

            for _ in range(iterations):
                project.kernel.dispatch(
                    thread_count=[num_particles, 1, 1],
                    command_encoder=command_encoder,
                    positions_in=src,
                    positions_out=dst,
                    inv_masses=cloth_inv_masses,
                    grid_size=grid_size,
                    spacing=spacing,
                    num_particles=num_particles
                )

                command_encoder.global_barrier()

                src, dst = dst, src

            cloth_pos = src
            scratch_positions = dst
            update_cloth.kernel.dispatch(
                thread_count=[num_particles, 1, 1],
                command_encoder=command_encoder,
                positions=cloth_pos,
                old_positions=old_positions,
                velocities=cloth_velocities,
                inv_masses=cloth_inv_masses,
                num_particles=num_particles,
                dt=dt
            )

            command_encoder.global_barrier()

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):

        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)

        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)

        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = (
            hw3_scene.get_transformation(camera, t)
        )

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration

            update_scene(
                t,
                bindings,
                scene,
                shapes,
                compute_shader.module,
                slang_device
            )

        bindings['time'] = t
        return bindings

    def render(command_encoder, bindings, img):
        
        step_cloth(command_encoder)
        bindings['cloth_pos'] = cloth_pos

        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings
        )

    if args.output is None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)


    else:
        if args.output.endswith('.mp4'):
            output = Path(args.output)
            frame_count = math.ceil(duration * args.fps)
            output.parent.mkdir(parents=True, exist_ok=True)

            writer = imageio.get_writer(
                str(output),
                fps=args.fps,
                codec='libx264',
                pixelformat='yuv420p',
                macro_block_size=1
            )
            with writer:
                for frame in range(frame_count):
                    t = frame / args.fps

                    update(t, bindings)

                    command_encoder = (
                        slang_device.create_command_encoder()
                    )

                    render(command_encoder, bindings, img)

                    submission = slang_device.submit_command_buffer(
                        command_encoder.finish()
                    )

                    slang_device.wait_for_submit(submission)

                    frame_pixels = img.to_numpy()
                    rgb = frame_pixels[:, :, :3]
                    rgb = np.clip(rgb, 0.0, 1.0)

                    
                    rgb = np.where(
                        rgb <= 0.0031308,
                        12.92 * rgb,
                        1.055 * np.power(rgb, 1.0 / 2.4) - 0.055
                    )

                    rgb = np.ascontiguousarray(
                        (rgb * 255.0 + 0.5).astype(np.uint8)
                    )

                    writer.append_data(rgb)

            print(f'Saved {output}')

        # Single image output.
        else:
            t = (
                args.time % duration
                if hasattr(args, 'time') and duration > 0
                else 0.0
            )

            update(t, bindings)

            command_encoder = slang_device.create_command_encoder()

            render(command_encoder, bindings, img)

            submit_id = slang_device.submit_command_buffer(
                command_encoder.finish()
            )

            slang_device.wait_for_submit(submit_id)

            image.save_png(args.output, img.to_numpy())
