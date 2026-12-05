"""Blender render of a GLB at the camera views of an existing transforms.json.

    blender -b -P render_from_transforms.py -- --object <glb> --transforms <transforms.json> --output_folder <dir>
"""
import bpy, sys, os, json, argparse
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R  # render.py (its __main__ block does not run on import)

# Y-up -> Z-up (Blender glTF import convention): (x, y, z) -> (x, -z, y)
RX90 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def main(a):
    """Render with the settings, scene setup and lighting of render.py, so the images match the TRELLIS feature-render
    distribution.

    Camera frame: a transforms.json tagged "frame": "zup" stores c2w in Blender's Z-up world (where the glTF importer
    puts a Y-up GLB), so they are used as is. An untagged file stores Y-up c2w, which are rotated into Blender's world
    by Rx(+90 deg). Blender cameras use the OpenGL convention (-Z forward, +Y up), so no further flip is needed."""
    R.init_render(engine=a.engine, resolution=a.resolution)
    if a.samples:
        bpy.context.scene.cycles.samples = a.samples
    R.init_scene()
    R.load_object(a.object)
    cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    R.init_lighting()
    print('[INFO] scene ready, rendering from transforms', flush=True)

    tj = json.load(open(a.transforms)); frames = tj['frames']
    zup = tj.get('frame') == 'zup'
    for fr in frames:
        c2w = np.asarray(fr['transform_matrix'], dtype=np.float64)
        cam.matrix_world = Matrix((c2w if zup else RX90 @ c2w).tolist())
        cam.data.lens = 16.0 / np.tan(float(fr['camera_angle_x']) / 2.0)
        out = os.path.join(a.output_folder, fr['file_path'])
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        bpy.context.scene.render.filepath = out[:-4] if out.lower().endswith('.png') else out
        bpy.ops.render.render(write_still=True)
    print('[INFO] done:', len(frames), 'views ->', a.output_folder, flush=True)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:]
    p = argparse.ArgumentParser()
    p.add_argument('--object', required=True,
                   help='GLB, used as is: the dataset GLBs are already in the shared [-0.5, 0.5]^3 assembly frame, so '
                        'parts are not re-normalized and stay on the assembly\'s cameras and voxels')
    p.add_argument('--transforms', required=True, help='transforms.json whose camera views are rendered')
    p.add_argument('--output_folder', required=True,
                   help='each frame is written to <output_folder>/<frame file_path>; transforms.json is not written')
    p.add_argument('--engine', default='CYCLES', help='Blender render engine')
    p.add_argument('--resolution', type=int, default=512, help='image side in pixels')
    p.add_argument('--samples', type=int, default=0, help='Cycles samples (0 keeps the render.py default of 128)')
    main(p.parse_args(argv))
