"""Run in a Blender window: blender --factory-startup --python tests/test_tidy_screenshots.py

Screenshots need a window, so this does not work with --background.
Add names after -- to run some tests only: -- test_shadings
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import addon_utils
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FOLDER = Path(tempfile.mkdtemp())


def wait_for(name):
    for _ in range(30):
        yield
        if (FOLDER / name).exists():
            # Then the time to put the settings back.
            yield
            return
    raise AssertionError(f"{name} was not made")


def view_area():
    window = bpy.context.window_manager.windows[0]
    return window, next(a for a in window.screen.areas if a.type == 'VIEW_3D')


def shoot(**options):
    window, area = view_area()
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with bpy.context.temp_override(window=window, area=area, region=region):
        return bpy.ops.view3d.tidy_screenshot(**options)


def state():
    space = view_area()[1].spaces.active
    names = ("show_region_header", "show_region_tool_header", "show_region_toolbar",
             "show_region_ui", "show_gizmo")
    overlay = [getattr(space.overlay, n) for n in ("show_text", "show_stats", "show_cursor")]
    return ([getattr(space, n) for n in names] + overlay
            + [bpy.context.preferences.apps.show_regions_visibility_toggle])


def pixels(name):
    return sys.modules["tidy_screenshots"].read_pixels(FOLDER / name)


def files():
    return sorted(p.name for p in FOLDER.iterdir())


def look():
    """Return the settings that a capture may change, as text."""
    scene = bpy.context.scene
    space = view_area()[1].spaces.active
    owners = (scene.render, scene.render.image_settings, scene.view_settings, space.shading,
              space.overlay, space)
    values = []
    for owner in owners:
        for prop in owner.bl_rna.properties:
            if prop.type in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING'}:
                value = getattr(owner, prop.identifier)
                values.append((prop.identifier, value[:] if hasattr(value, "copy") else str(value)))
    view = space.region_3d
    values += [view.view_perspective, view.view_distance, view.view_location[:], view.view_rotation[:]]
    selected = [ob.name for ob in bpy.context.view_layer.objects if ob.select_get()]
    return state(), selected, [str(v) for v in values], [len(getattr(bpy.data, n)) for n in (
        "scenes", "objects", "cameras", "meshes")]


def check_restored(start):
    end = look()
    assert start == end, [(a, b) for x, y in zip(start, end) for a, b in zip(x, y) if a != b]


def turntable():
    window, area = view_area()
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with bpy.context.temp_override(window=window, area=area, region=region):
        return bpy.ops.view3d.tidy_turntable()


def test_shadings(settings):
    space = view_area()[1].spaces.active
    settings.with_interface = False
    settings.wait = 5
    space.region_3d.view_perspective = 'PERSP'
    images = {}
    # Each shading, at screen size and larger. Everything comes back after.
    for mode in ('CURRENT', 'SOLID', 'MATCAP', 'CLAY_WIRE', 'WIREFRAME', 'MATERIAL', 'RENDERED'):
        for scale in '12':
            settings.shading, settings.scale = mode, scale
            settings.file_name = f"{mode.lower()}{scale}x"
            start = look()
            shoot()
            yield from wait_for(f"{settings.file_name}.png")
            check_restored(start)
            images[mode, scale] = pixels(f"{settings.file_name}.png")
        small, large = images[mode, '1'], images[mode, '2']
        height, width = small.shape[:2]
        assert large.shape == (2 * height, 2 * width, 4), (mode, small.shape, large.shape)
        half = large.reshape(height, 2, width, 2, 4).mean(axis=(1, 3))
        print(f"{mode}: average difference {abs(small - half).mean():.4f}", flush=True)
        # Outside of the solid modes, Blender also applies the view transform of the
        # scene to the background of larger images.
        assert abs(small - half).mean() < 0.04, mode
    settings.shading, settings.scale = 'SOLID', '1'

    settings.transparent = True
    settings.file_name = "clear"
    start = look()
    shoot()
    yield from wait_for("clear.png")
    check_restored(start)
    alpha = pixels("clear.png")[:, :, 3]
    assert alpha.min() == 0 and alpha.max() == 1, (alpha.min(), alpha.max())


def test_turntables(settings):
    space = view_area()[1].spaces.active
    settings.shading = 'SOLID'
    settings.transparent = True
    # A thin and tall object, off center, stays in the image all around.
    cube = bpy.data.objects["Cube"]
    cube.location, cube.scale = (5, 3, 1), (3, 0.2, 1)
    settings.turntable_duration = 0.5
    settings.turntable_output = 'IMAGES'
    for size, view in (('WIDE', 'PERSP'), ('TALL', 'ORTHO'), ('SQUARE', 'CAMERA')):
        settings.turntable_size = size
        settings.file_name = view.lower()
        space.region_3d.view_perspective = view
        yield
        start = look()
        turntable()
        yield from wait_for(f"{view.lower()}-turntable")
        check_restored(start)
        frames = sorted((FOLDER / f"{view.lower()}-turntable").iterdir())
        assert len(frames) == 15, len(frames)
        largest = 0
        for frame in frames:
            alpha = pixels(frame)[:, :, 3]
            assert not alpha[0].any() and not alpha[-1].any(), (view, frame.name)
            assert not alpha[:, 0].any() and not alpha[:, -1].any(), (view, frame.name)
            used = (np.ptp(np.flatnonzero(alpha.any(axis=axis))) / alpha.shape[1 - axis]
                    for axis in (0, 1))
            largest = max(largest, *used)
        print(f"{size} {view}: fills up to {largest:.0%}", flush=True)
        assert largest > 0.6, largest

    settings.transparent = False
    settings.turntable_output = 'MOVIE'
    settings.file_name = "film"
    space.region_3d.view_perspective = 'PERSP'
    start = look()
    turntable()
    yield from wait_for("film-turntable.mp4")
    check_restored(start)
    movie = bpy.data.movieclips.load(str(FOLDER / "film-turntable.mp4"))
    assert movie.frame_duration == 15 and movie.size[:] == (1080, 1080), movie.frame_duration

    # The place of the .blend file is not in larger images nor in movies.
    settings.scale = '2'
    bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER / "secret_scene.blend"))
    settings.file_name = "large"
    shoot()
    yield from wait_for("large.png")
    settings.file_name = "saved"
    turntable()
    yield from wait_for("saved-turntable.mp4")
    for name in ("large.png", "saved-turntable.mp4"):
        data = (FOLDER / name).read_bytes()
        assert b"secret_scene" not in data and FOLDER.name.encode() not in data, name


def test_basics(settings):
    space = view_area()[1].spaces.active
    space.show_region_ui = True
    yield

    try:
        shoot(step='AFTER')
        raise AssertionError("an after image needs a before image")
    except RuntimeError as error:
        assert "first image" in str(error), error

    # The interface is hidden for the capture, then comes back.
    start = state()
    settings.file_name = "one"
    shoot()
    yield from wait_for("one.png")
    assert files() == ["one.png"], files()
    assert state() == start, (start, state())

    # With the interface, the image is different. Nothing is overwritten.
    settings.with_interface = True
    shoot()
    yield from wait_for("one-2.png")
    assert files() == ["one-2.png", "one.png"], files()
    assert pixels("one.png").shape == pixels("one-2.png").shape
    assert (pixels("one.png") != pixels("one-2.png")).any()

    # The second image goes back to the view of the first one.
    settings.with_interface = False
    settings.file_name = "pair"
    shoot(step='BEFORE')
    yield from wait_for("pair-before.png")
    space.region_3d.view_distance *= 3
    space.region_3d.view_location.x += 2
    space.lens = 90
    shoot(step='AFTER')
    yield from wait_for("pair-after-side-by-side.png")
    first, second = pixels("pair-before.png"), pixels("pair-after.png")
    assert abs(first - second).mean() < 0.001, abs(first - second).mean()
    joined = pixels("pair-after-side-by-side.png")
    assert joined.shape[1] > 2 * first.shape[1]
    assert (joined[:, :first.shape[1]] == first).all()

    # A camera view comes back too.
    space.region_3d.view_perspective = 'CAMERA'
    space.region_3d.view_camera_zoom = 10
    settings.file_name = "camera"
    shoot(step='BEFORE')
    yield from wait_for("camera-before.png")
    space.region_3d.view_perspective = 'PERSP'
    space.region_3d.view_camera_zoom = 0
    shoot(step='AFTER')
    yield from wait_for("camera-after-side-by-side.png")
    assert abs(pixels("camera-before.png") - pixels("camera-after.png")).mean() < 0.001

    # The images do not hold the place of the .blend file.
    bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER / "secret_scene.blend"))
    settings.file_name = "saved"
    shoot()
    yield from wait_for("saved.png")
    data = (FOLDER / "saved.png").read_bytes()
    assert b"secret_scene" not in data and FOLDER.name.encode() not in data
    assert FOLDER.name.encode() not in (FOLDER / "secret_scene.blend").read_bytes()



def tests():
    """Each yield leaves Blender the time to do the capture."""
    settings = bpy.context.preferences.addons["tidy_screenshots"].preferences
    settings.folder = str(FOLDER)
    names = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    for test in (test_basics, test_shadings, test_turntables):
        if not names or test.__name__ in names:
            yield from test(settings)
            print("Passed:", test.__name__, flush=True)


def main():
    bpy.context.preferences.view.show_splash = False
    assert addon_utils.enable("tidy_screenshots", default_set=True)
    steps = tests()

    def advance():
        code = 1
        try:
            next(steps)
            return 2.0
        except StopIteration:
            print("All tests passed on Blender", bpy.app.version_string)
            code = 0
        except Exception:
            traceback.print_exc()
        sys.stdout.flush()
        os._exit(code)

    bpy.app.timers.register(advance, first_interval=2.0)


main()
