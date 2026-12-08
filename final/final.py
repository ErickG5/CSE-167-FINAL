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

def final_lake(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'final/lake_tracer.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        bindings['time'] = t
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:

        if args.output.endswith('.mp4'):
            output = Path(args.output)
            frame_count = math.ceil(duration * args.fps)

            output.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                str(output), fps=args.fps, codec='libx264',
                pixelformat='yuv420p', macro_block_size=1)

            with writer:
                for frame in range(frame_count):
                    t = frame / args.fps
                    update(t, bindings)
                    command_encoder = slang_device.create_command_encoder()
                    render(command_encoder, bindings, img)

                    submission = slang_device.submit_command_buffer(command_encoder.finish())
                    slang_device.wait_for_submit(submission)

                    frame_pixels = img.to_numpy()
                    rgb = frame_pixels[:, :, :3]
                    rgb = np.clip(rgb, 0.0, 1.0)
                    # sRGB conversion
                    rgb = np.where(
                        rgb <= 0.0031308,
                        12.92 * rgb,
                        1.055 * np.power(rgb, 1.0 / 2.4) - 0.055
                    )
                    rgb = np.ascontiguousarray(
                        (rgb * 255.0 + 0.5).astype(np.uint8))
                    writer.append_data(rgb)

            print(f'Saved {output}')


        else:
            t = args.time % duration if \
                hasattr(args, 'time') and duration > 0 else 0.0
            update(t, bindings)
            command_encoder = slang_device.create_command_encoder()
            render(command_encoder, bindings, img)
            submit_id = slang_device.submit_command_buffer(
                command_encoder.finish()
            )
            # explicit synchronization
            slang_device.wait_for_submit(submit_id)
            image.save_png(args.output, img.to_numpy())


        #Sim loop

        # scene = load_scene(args)
        # app = hw4_app.HW4App(scene)
        # num_particles = app.num_particles
        # substeps = scene.get('substeps', 4)
        # iterations = scene.get('iterations', 10)
        # dt = FRAME_DT / substeps
    
        # # Some temporary buffers we need for the simulation
        # old_positions = buffer.structured_typed_buffer_from_numpy(
        #     app.device, scene['positions'].copy(), 'float3')
        # scratch_positions = buffer.structured_typed_buffer_from_numpy(
        #     app.device, scene['positions'].copy(), 'float3')
        # rest_buffer = buffer.structured_typed_buffer_from_numpy(
        #     app.device, scene['rest_lengths'], 'float')
    
        # # The compute shaders we will use. 
        # predict = device.load_compute_shader(
        #     app.device, 'hw4/hw4_2.slang', 'predict')
        # project = device.load_compute_shader(
        #     app.device, 'hw4/hw4_2.slang', 'project_constraints')
        # update = device.load_compute_shader(
        #     app.device, 'hw4/hw4_2.slang', 'update_velocity')
    
        # def step(command_encoder):
        #     # This function is executed every frame before the rendering.
        #     nonlocal scratch_positions
        #     for _ in range(substeps):
        #         # Predict position
        #         predict.kernel.dispatch(
        #             thread_count=[num_particles, 1, 1],
        #             command_encoder=command_encoder,
        #             positions=app.positions, old_positions=old_positions,
        #             velocities=app.velocities, inv_masses=app.inv_masses,
        #             num_particles=num_particles, dt=dt)
        #         command_encoder.global_barrier()
    
        #         # Project constraints using Jacobi iterations
        #         src, dst = app.positions, scratch_positions
        #         for _ in range(iterations):
        #             project.kernel.dispatch(
        #                 thread_count=[num_particles, 1, 1],
        #                 command_encoder=command_encoder,
        #                 positions_in=src, positions_out=dst,
        #                 inv_masses=app.inv_masses, rest_lengths=rest_buffer,
        #                 num_particles=num_particles)
        #             command_encoder.global_barrier()
        #             src, dst = dst, src
        #         app.positions, scratch_positions = src, dst
    
        #         # Update velocity
        #         update.kernel.dispatch(
        #             thread_count=[num_particles, 1, 1],
        #             command_encoder=command_encoder,
        #             positions=app.positions, old_positions=old_positions,
        #             velocities=app.velocities, inv_masses=app.inv_masses,
        #             num_particles=num_particles, dt=dt)
        #         command_encoder.global_barrier()