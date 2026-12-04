cam = CameraState(center_re=-0.743643887037151, center_im=0.13182590420533, scale=1e-9, max_iterations=1024)
orch = CPUOrchestrator(width=1280, height=720)
orbit = orch.build_reference_orbit(cam)

runner = MandelbrotPerturbOpenCLRunner(ctx, queue, width=1280, height=720)
esc_buf, glitches = runner.render_from_orbit(orbit, max_iterations=cam.max_iterations, readback_glitches=True)


# Feed escape_buffer directly into ColorizeOpenCLRunner.render(...)