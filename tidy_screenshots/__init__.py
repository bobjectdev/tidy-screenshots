# SPDX-FileCopyrightText: 2026 Bobjectdev
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture the 3D View: single images, matching before and after images, turntables."""

import shutil
import tempfile
from contextlib import contextmanager
from math import pi, tau
from pathlib import Path

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from mathutils import Quaternion, Vector

# Time for menus to close and for hidden regions to finish sliding out.
DELAY = 0.6

# Width of the line between the two halves of a before and after image.
DIVIDER = 4

# What is hidden during a capture without the interface. The other overlays, such as sharp edges, stay.
HIDDEN_IN_SPACE = (
    "show_region_header", "show_region_tool_header", "show_region_toolbar",
    "show_region_ui", "show_region_hud", "show_region_asset_shelf", "show_gizmo",
)
HIDDEN_IN_OVERLAY = ("show_text", "show_stats", "show_cursor")
# The small arrows that Blender draws in place of hidden regions.
HIDDEN_IN_APPS = ("show_regions_visibility_toggle",)

VIEW_SETTINGS = (
    "view_perspective", "view_location", "view_rotation", "view_distance",
    "view_camera_zoom", "view_camera_offset",
)
LENS_SETTINGS = ("lens", "clip_start", "clip_end")

# Everything a turntable turns off, so that only the asset is left.
SCENE_OVERLAYS = (
    "show_floor", "show_ortho_grid", "show_axis_x", "show_axis_y", "show_axis_z",
    "show_extras", "show_bones", "show_relationship_lines", "show_motion_paths",
    "show_outline_selected", "show_object_origins", "show_annotation",
)
GRID_OVERLAYS = SCENE_OVERLAYS[:5]

# Types of objects that a turntable can show.
SURFACES = {
    'MESH', 'CURVE', 'CURVES', 'SURFACE', 'META', 'FONT', 'VOLUME', 'POINTCLOUD',
    'GREASEPENCIL', 'GPENCIL',
}

FRAME_RATE = 30
TURNTABLE_SIZES = {'WIDE': (1920, 1080), 'SQUARE': (1080, 1080), 'TALL': (1080, 1920)}

# Free space around the asset in a turntable: 1.0 would touch the borders.
TURNTABLE_MARGIN = 1.08

# The last "before" capture of this session: its file and its view.
before = {}


def preferences():
    return bpy.context.preferences.addons[__package__].preferences


def default_folder():
    return str(Path.home() / "Pictures" / "Blender Screenshots")


def output_folder():
    folder = preferences().folder.strip()
    return Path(bpy.path.abspath(folder) if folder else default_folder())


def free_path(folder, name, suffix=".png"):
    """Return a path that does not exist yet, so nothing is overwritten."""
    path = folder / f"{name}{suffix}"
    number = 2
    while path.exists():
        path = folder / f"{name}-{number}{suffix}"
        number += 1
    return path


def read_settings(owner, names):
    values = {}
    for name in names:
        if hasattr(owner, name):
            value = getattr(owner, name)
            values[name] = value.copy() if hasattr(value, "copy") else value
    return values


def write_settings(owner, values):
    for name, value in values.items():
        # Setting the same value again can still trigger a redraw or an animation.
        if getattr(owner, name) != value:
            setattr(owner, name, value)


def read_view(space):
    region_3d = space.region_3d
    view = read_settings(region_3d, VIEW_SETTINGS)
    # The offset is a plain array, which would follow the view if kept as is.
    view["view_camera_offset"] = tuple(region_3d.view_camera_offset)
    return view, read_settings(space, LENS_SETTINGS)


def write_view(space, saved):
    view, lens = saved
    for name, value in view.items():
        setattr(space.region_3d, name, value)
    write_settings(space, lens)


def shading_changes(space, mode):
    """Return the settings that give a shading mode, as (owner, values) pairs."""
    shading, overlay = space.shading, space.overlay
    solid = {"light": 'STUDIO', "show_xray": False}
    clay = {"color_type": 'SINGLE', "single_color": (0.8, 0.8, 0.8)}
    wires = {"show_overlays": True, "show_wireframes": True,
             "wireframe_threshold": 1.0, "wireframe_opacity": 1.0}
    return {
        'CURRENT': [],
        'SOLID': [(shading, {"type": 'SOLID', **solid})],
        'MATCAP': [(shading, {"type": 'SOLID', **solid, **clay, "light": 'MATCAP'})],
        'CLAY_WIRE': [(shading, {"type": 'SOLID', **solid, **clay}), (overlay, wires)],
        'WIREFRAME': [(shading, {"type": 'WIREFRAME'})],
        'MATERIAL': [(shading, {"type": 'MATERIAL'})],
        'RENDERED': [(shading, {"type": 'RENDERED'})],
    }[mode]


class Changes:
    """Settings changed for a capture, with their values from before."""

    def __init__(self):
        self.saved = []

    def apply(self, owner, values):
        for name, value in values.items():
            if hasattr(owner, name):
                self.saved.append((owner, read_settings(owner, (name,))))
                write_settings(owner, {name: value})

    def hide(self, owner, names):
        self.apply(owner, dict.fromkeys(names, False))

    def restore(self):
        while self.saved:
            write_settings(*self.saved.pop())


def uses_cycles(space):
    return space.shading.type == 'RENDERED' and bpy.context.scene.render.engine == 'CYCLES'


@contextmanager
def drawing_settings(space, width, height, transparent):
    """Set the scene up to draw the 3D View at a given size, then put it back."""
    scene = bpy.context.scene
    changes = Changes()
    result = bpy.data.images.get("Render Result")
    slots = result.render_slots if result else None
    slot = slots.active_index if slots else 0
    try:
        changes.apply(scene.render, {
            "resolution_x": width, "resolution_y": height, "resolution_percentage": 100,
            "pixel_aspect_x": 1.0, "pixel_aspect_y": 1.0, "film_transparent": transparent,
            "use_border": False, "use_multiview": False,
        })
        # Since 5.0, an image format can only be set after the media type.
        changes.apply(scene.render.image_settings, {"media_type": 'IMAGE'})
        changes.apply(scene.render.image_settings, {
            "file_format": 'PNG', "color_mode": 'RGBA' if transparent else 'RGB',
            "color_depth": '8',
        })
        if space.shading.type in {'SOLID', 'WIREFRAME'}:
            # These modes ignore the view transform of the scene on the screen.
            changes.apply(scene.view_settings, {
                "view_transform": 'Standard', "look": 'None', "exposure": 0.0, "gamma": 1.0})
        if slots:
            # Do not replace the last render: use the last slot instead.
            slots.active_index = len(slots) - 1
        yield
    finally:
        changes.restore()
        if slots:
            slots.active_index = slot


def draw_view(path):
    """Draw the 3D View in a file. Needs a context with the 3D View."""
    bpy.ops.render.opengl(view_context=True, write_still=False)
    bpy.data.images["Render Result"].save_render(str(path))


def without_metadata(path):
    """Write the image again without the notes of Blender, such as the .blend path."""
    write_pixels(path, read_pixels(path))


def read_pixels(path):
    """Return the pixels of an image file as rows of RGBA values."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


def write_pixels(path, pixels):
    height, width = pixels.shape[:2]
    image = bpy.data.images.new(path.stem, width, height, alpha=bool((pixels[:, :, 3] < 1).any()))
    try:
        image.pixels.foreach_set(pixels.ravel())
        image.file_format = 'PNG'
        image.filepath_raw = str(path)
        image.save()
    finally:
        bpy.data.images.remove(image)


def save_side_by_side(left_path, right_path, path):
    """Join two images of the same size. Return False if the sizes differ."""
    left, right = read_pixels(left_path), read_pixels(right_path)
    if left.shape != right.shape:
        return False
    divider = np.ones((left.shape[0], DIVIDER, 4), dtype=np.float32)
    write_pixels(path, np.hstack((left, divider, right)))
    return True


def outer_points(ob):
    """Return a few points of an object that are enough to know the space it takes."""
    if ob.type != 'MESH' or not ob.data.vertices:
        return np.array([corner[:] for corner in ob.bound_box])
    points = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
    ob.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    # Keep the furthest vertex in directions spread evenly over a sphere.
    turn = np.arange(256) + 0.5
    z = 1 - 2 * turn / 256
    around = turn * pi * (3 - 5 ** 0.5)
    ring = np.sqrt(1 - z * z)
    directions = np.stack((ring * np.cos(around), ring * np.sin(around), z), axis=1)
    furthest = {int(np.argmax(points @ way)) for way in directions.astype(np.float32)}
    return points[sorted(furthest)]


def outline(context):
    """Return outer points of the selected objects, or of all visible ones."""
    wanted = set(context.selected_objects or context.visible_objects)
    known, points = {}, []
    for instance in context.evaluated_depsgraph_get().object_instances:
        source = instance.parent if instance.is_instance else instance.object
        # Lights, cameras and empties have no surface to show.
        if source.original not in wanted or instance.object.type not in SURFACES:
            continue
        # Copies share their data, so read it once.
        key = instance.object.data.as_pointer() if instance.object.data else instance.object.name
        if key not in known:
            known[key] = outer_points(instance.object)
        matrix = np.array(instance.matrix_world)
        points.append(known[key] @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(points) if points else np.empty((0, 3))


def turntable_view(points, rotation, lens, width, height, perspective):
    """Return the center and the distance that keep the asset in the image all around."""
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    # Half of the image at a distance of 1. In the 3D View, the lens applies to
    # the longer side, on a sensor of 72 mm.
    half = np.array((width, height)) * 36 / lens / max(width, height) / TURNTABLE_MARGIN
    distance = 0.001
    for step in range(72):
        turned = Quaternion((0, 0, 1), step * tau / 72) @ rotation
        seen = (points - center) @ np.array(turned.to_matrix())
        needed = (np.abs(seen[:, :2]) / half).max(axis=1)
        if perspective:
            needed = needed + seen[:, 2]
        distance = max(distance, float(needed.max()))
    return Vector(center), distance


def make_movie(frames, path, width, height):
    """Join image files in an MP4 file, from a scene that is removed right after."""
    scene = bpy.data.scenes.new("Tidy Screenshots")
    try:
        editor = scene.sequence_editor_create()
        # Renamed in Blender 4.4.
        strips = editor.strips if hasattr(editor, "strips") else editor.sequences
        strip = strips.new_image(
            name="turntable", filepath=str(frames[0]), channel=1, frame_start=1)
        for frame in frames[1:]:
            strip.elements.append(frame.name)
        strip.frame_final_duration = len(frames)
        render = scene.render
        scene.frame_start, scene.frame_end = 1, len(frames)
        render.resolution_x, render.resolution_y = width, height
        render.resolution_percentage = 100
        render.fps, render.fps_base = FRAME_RATE, 1.0
        render.use_sequencer = True
        render.use_stamp_filename = False
        scene.view_settings.view_transform = 'Standard'
        if hasattr(render.image_settings, "media_type"):
            render.image_settings.media_type = 'VIDEO'
        render.image_settings.file_format = 'FFMPEG'
        render.ffmpeg.format = 'MPEG4'
        render.ffmpeg.codec = 'H264'
        render.ffmpeg.constant_rate_factor = 'HIGH'
        render.ffmpeg.audio_codec = 'NONE'
        render.use_file_extension = False
        render.filepath = str(path)
        bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        bpy.data.scenes.remove(scene)


class TidyScreenshotsPreferences(bpy.types.AddonPreferences):
    # Kept in the preferences and not in the scene, so that no folder of this
    # computer is saved in a .blend file.
    bl_idname = __package__

    folder: StringProperty(
        name="Folder",
        description="Where images are saved. Leave empty to use Pictures/Blender Screenshots",
        subtype='DIR_PATH',
    )
    file_name: StringProperty(
        name="Name",
        description="Start of the file names. A number is added if the file already exists",
        default="screenshot",
    )
    with_interface: BoolProperty(
        name="With Interface",
        description="Capture the 3D View as you see it, with its header and open panels. "
                    "When off, they are hidden during the capture, with the gizmos and the text",
    )
    shading: EnumProperty(
        name="Shading",
        description="Shading used for the capture. Your own shading comes back right after",
        items=(
            ('CURRENT', "As in the View", "Keep the shading of the 3D View"),
            ('SOLID', "Solid", "Solid shading with studio lights"),
            ('MATCAP', "Matcap", "Plain gray with the matcap chosen in the 3D View"),
            ('CLAY_WIRE', "Clay and Wireframe", "Plain gray with all the edges, to show the topology"),
            ('WIREFRAME', "Wireframe", "Edges only"),
            ('MATERIAL', "Material Preview", "Materials with the preview lighting"),
            ('RENDERED', "Rendered", "The render engine and the lights of the scene"),
        ),
        default='CURRENT',
    )
    wait: FloatProperty(
        name="Wait",
        description="Time given to Material Preview and Rendered to load shaders and clean the noise",
        min=DELAY, max=600.0, default=3.0, subtype='TIME_ABSOLUTE',
    )
    scale: EnumProperty(
        name="Size",
        description="Size of the image, compared to the 3D View on the screen",
        items=(
            ('1', "Screen", "Same size as on the screen"),
            ('2', "2x", "Twice the width and height"),
            ('4', "4x", "Four times the width and height"),
        ),
        default='1',
    )
    transparent: BoolProperty(
        name="Transparent Background",
        description="Leave the background and the grid out. A turntable is then saved as images, "
                    "because a movie cannot be transparent",
    )
    turntable_size: EnumProperty(
        name="Size",
        items=(
            ('WIDE', "Wide", "1920 x 1080"),
            ('SQUARE', "Square", "1080 x 1080"),
            ('TALL', "Tall", "1080 x 1920"),
        ),
        default='WIDE',
    )
    turntable_duration: FloatProperty(
        name="Duration",
        description=f"Time of a full turn, at {FRAME_RATE} images per second",
        min=0.5, max=60.0, default=4.0, subtype='TIME_ABSOLUTE',
    )
    turntable_output: EnumProperty(
        name="Save As",
        items=(
            ('MOVIE', "Movie", "One MP4 file. It has no transparent background"),
            ('IMAGES', "Images", "A folder of PNG files"),
        ),
        default='MOVIE',
    )
    side_by_side: BoolProperty(
        name="Side by Side",
        description="After the second capture, also save both images joined in one file",
        default=True,
    )

    def draw(self, context):
        self.layout.prop(self, "folder")


class CaptureOperator:
    """What a single capture and a turntable have in common."""

    @classmethod
    def poll(cls, context):
        if bpy.app.background or context.area is None or context.area.type != 'VIEW_3D':
            cls.poll_message_set("Needs a visible 3D View")
            return False
        return True

    def make_folder(self):
        try:
            output_folder().mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.report({'ERROR'}, f"Cannot use the folder: {error.strerror}")
            return False
        return True

    def start(self, context):
        self.window, self.area = context.window, context.area
        self.space = self.area.spaces.active
        self.changes = Changes()
        self.deselected = []
        for owner, values in shading_changes(self.space, preferences().shading):
            self.changes.apply(owner, values)

    def hide_interface(self, context):
        self.changes.hide(self.space, HIDDEN_IN_SPACE)
        self.changes.hide(self.space.overlay, HIDDEN_IN_OVERLAY)
        self.changes.hide(context.preferences.apps, HIDDEN_IN_APPS)
        if preferences().shading in {'CLAY_WIRE', 'WIREFRAME'} and context.mode == 'OBJECT':
            # The edges of selected objects are orange.
            self.deselected = context.selected_objects[:]
            for ob in self.deselected:
                ob.select_set(False)

    def wait(self, context):
        """Let the 3D View settle, then call do()."""
        self.delay = DELAY
        if self.space.shading.type in {'MATERIAL', 'RENDERED'}:
            self.delay = max(DELAY, preferences().wait)
        self.area.tag_redraw()
        self.timer = context.window_manager.event_timer_add(0.05, window=self.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        # Other events are blocked, so that the view cannot move before the capture.
        if event.type == 'ESC':
            self.cancel(context)
            self.report({'INFO'}, "Capture canceled")
            return {'CANCELLED'}
        if event.type != 'TIMER' or self.timer.time_duration < self.delay:
            return {'RUNNING_MODAL'}
        # The 3D View may have been closed or changed by a script in the meantime.
        if self.area not in self.window.screen.areas[:] or self.area.type != 'VIEW_3D':
            self.changes.saved = [
                c for c in self.changes.saved if c[0] == context.preferences.apps]
            self.cancel(context)
            self.report({'ERROR'}, "The 3D View was closed before the capture")
            return {'CANCELLED'}
        try:
            result = self.do(context)
        except (OSError, RuntimeError) as error:
            self.report({'ERROR'}, f"Capture failed: {error}")
            result = {'CANCELLED'}
        except Exception:
            self.cancel(context)
            raise
        if result != {'RUNNING_MODAL'}:
            self.cancel(context)
        return result

    def cancel(self, context):
        """Put everything back. Blender also calls this when it stops the operator."""
        context.window_manager.event_timer_remove(self.timer)
        self.changes.restore()
        for ob in self.deselected:
            ob.select_set(True)
        for area in self.window.screen.areas:
            area.tag_redraw()

    def in_view(self):
        region = next(r for r in self.area.regions if r.type == 'WINDOW')
        return bpy.context.temp_override(window=self.window, area=self.area, region=region)


class VIEW3D_OT_tidy_screenshot(CaptureOperator, bpy.types.Operator):
    """Save an image of this 3D View"""
    bl_idname = "view3d.tidy_screenshot"
    bl_label = "Tidy Screenshot"
    bl_options = {'REGISTER'}

    step: EnumProperty(
        items=(
            ('SINGLE', "Single", "Save one image"),
            ('BEFORE', "Before", "Save the first image and remember the view"),
            ('AFTER', "After", "Go back to the view of the first image, then save the second one"),
        ),
        default='SINGLE',
        options={'SKIP_SAVE'},
    )

    @classmethod
    def description(cls, context, properties):
        return {
            'SINGLE': "Save an image of this 3D View",
            'BEFORE': "Save the first image and remember the view",
            'AFTER': "Go back to the view of the first image, then save the second one",
        }[properties.step]

    def execute(self, context):
        if self.step == 'AFTER' and not before:
            self.report({'ERROR'}, "Capture the first image before this one")
            return {'CANCELLED'}
        if not self.make_folder():
            return {'CANCELLED'}
        self.start(context)
        if self.step == 'AFTER':
            write_view(self.space, before["view"])
        if not preferences().with_interface:
            self.hide_interface(context)
            if preferences().transparent:
                self.changes.hide(self.space.overlay, GRID_OVERLAYS)
        return self.wait(context)

    def do(self, context):
        return self.capture()

    def capture(self):
        name = bpy.path.clean_name(preferences().file_name.strip()) or "screenshot"
        if self.step != 'SINGLE':
            name = f"{name}-{self.step.lower()}"
        path = free_path(output_folder(), name)
        settings = preferences()
        scale = int(settings.scale)
        draw = not settings.with_interface and (scale > 1 or settings.transparent)
        if draw and uses_cycles(self.space):
            self.report({'WARNING'}, "Cycles only allows captures at screen size, with a background")
            draw = False
        with self.in_view():
            if draw:
                self.capture_larger(path, scale, settings.transparent)
            else:
                bpy.ops.screen.screenshot_area(filepath=str(path), check_existing=False)
        if not path.is_file():
            self.report({'ERROR'}, "Blender could not save the image")
            return {'CANCELLED'}

        if self.step == 'BEFORE':
            before.update(path=path, view=read_view(self.space))
        elif self.step == 'AFTER' and preferences().side_by_side:
            if not before["path"].is_file():
                self.report({'WARNING'}, "The first image was moved, so there is no side by side image")
                return {'FINISHED'}
            joined = free_path(path.parent, f"{name}-side-by-side")
            if not save_side_by_side(before["path"], path, joined):
                self.report({'WARNING'}, "The 3D View changed size, so there is no side by side image")
                return {'FINISHED'}
        self.report({'INFO'}, f"Saved {path.name}")
        return {'FINISHED'}

    def capture_larger(self, path, scale, transparent):
        """Save the view at another size than on the screen."""
        width, height = bpy.context.region.width, bpy.context.region.height
        if self.space.region_3d.view_perspective == 'CAMERA':
            # Only the frame of the camera is drawn.
            render = bpy.context.scene.render
            width = render.resolution_x * render.resolution_percentage // 100
            height = render.resolution_y * render.resolution_percentage // 100
        with drawing_settings(self.space, width * scale, height * scale, transparent):
            draw_view(path)
        without_metadata(path)


class VIEW3D_OT_tidy_turntable(CaptureOperator, bpy.types.Operator):
    """Save a full turn around the selected objects. Nothing is added to the scene"""
    bl_idname = "view3d.tidy_turntable"
    bl_label = "Tidy Turntable"
    bl_options = {'REGISTER'}

    def execute(self, context):
        points = outline(context)
        if not len(points):
            self.report({'ERROR'}, "Select the objects to show")
            return {'CANCELLED'}
        settings = preferences()
        if not self.make_folder():
            return {'CANCELLED'}
        self.start(context)
        if uses_cycles(self.space):
            self.changes.restore()
            self.report({'ERROR'}, "Turntables do not work with Cycles. Choose another shading")
            return {'CANCELLED'}

        self.transparent = settings.transparent
        self.as_movie = settings.turntable_output == 'MOVIE' and not self.transparent
        self.size = TURNTABLE_SIZES[settings.turntable_size]
        self.count = max(2, round(settings.turntable_duration * FRAME_RATE))
        self.frames = []
        self.folder = Path(tempfile.mkdtemp(prefix="tidy_turntable_"))
        self.base_name = bpy.path.clean_name(settings.file_name.strip()) or "screenshot"

        self.hide_interface(context)
        overlay = self.space.overlay
        if settings.shading == 'CLAY_WIRE' or (overlay.show_overlays and overlay.show_wireframes):
            self.changes.hide(overlay, SCENE_OVERLAYS)
        else:
            self.changes.hide(overlay, ("show_overlays",))
        self.set_up_view(points)
        context.window_manager.progress_begin(0, self.count)
        return self.wait(context)

    def set_up_view(self, points):
        view = self.space.region_3d
        self.saved_view = read_view(self.space)
        # Start from the side that is on the screen, also in a camera view.
        self.rotation = view.view_matrix.inverted().to_quaternion()
        if view.view_perspective == 'CAMERA':
            view.view_perspective = 'PERSP'
        center, distance = turntable_view(
            points, self.rotation, self.space.lens, *self.size,
            view.view_perspective == 'PERSP')
        view.view_location = center
        view.view_distance = distance
        view.view_rotation = self.rotation
        reach = 2 * float(np.linalg.norm(points - np.array(center), axis=1).max())
        self.space.clip_end = max(self.space.clip_end, distance + reach)

        shading = self.space.shading
        self.light_angle = None
        self.changes.apply(shading, {"use_world_space_lighting": False})
        # This light can already follow the view, depending on the user's setting.
        if (shading.type == 'MATERIAL' and not shading.use_scene_world
                and shading.use_studiolight_view_rotation):
            self.light_angle = shading.studiolight_rotate_z
            self.changes.apply(shading, {"studiolight_rotate_z": self.light_angle})

    def do(self, context):
        if len(self.frames) == self.count:
            return self.finish()
        angle = tau * len(self.frames) / self.count
        self.space.region_3d.view_rotation = Quaternion((0, 0, 1), angle) @ self.rotation
        if self.light_angle is not None:
            # The preview light follows the view, as if the asset was turning.
            self.space.shading.studiolight_rotate_z = (self.light_angle - angle + pi) % tau - pi
        path = self.folder / f"{len(self.frames) + 1:04}.png"
        with self.in_view(), drawing_settings(self.space, *self.size, self.transparent):
            draw_view(path)
        self.frames.append(path)
        context.window_manager.progress_update(len(self.frames))
        return {'RUNNING_MODAL'}

    def finish(self):
        name = f"{self.base_name}-turntable"
        if self.as_movie:
            path = free_path(output_folder(), name, ".mp4")
            make_movie(self.frames, path, *self.size)
            if path.is_file():
                self.report({'INFO'}, f"Saved {path.name}")
                return {'FINISHED'}
            self.report({'WARNING'}, "Blender could not make the movie, so the images are kept")
        path = free_path(output_folder(), name, "")
        path.mkdir()
        for frame in self.frames:
            without_metadata(frame)
            shutil.move(frame, path / f"{name}-{frame.name}")
        self.report({'INFO'}, f"Saved {self.count} images in {path.name}")
        return {'FINISHED'}

    def cancel(self, context):
        context.window_manager.progress_end()
        if self.area.type == 'VIEW_3D':
            write_view(self.space, self.saved_view)
        super().cancel(context)
        shutil.rmtree(self.folder, ignore_errors=True)


class VIEW3D_OT_tidy_screenshot_folder(bpy.types.Operator):
    """Open the folder where images are saved"""
    bl_idname = "view3d.tidy_screenshot_folder"
    bl_label = "Open Folder"

    def execute(self, context):
        folder = output_folder()
        if not folder.is_dir():
            self.report({'INFO'}, "No image saved yet")
            return {'CANCELLED'}
        bpy.ops.wm.path_open(filepath=str(folder))
        return {'FINISHED'}


class VIEW3D_PT_tidy_screenshots(bpy.types.Panel):
    bl_label = "Tidy Screenshots Settings"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_ui_units_x = 14

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        settings = preferences()
        layout.prop(settings, "file_name")
        layout.prop(settings, "folder", placeholder="Pictures/Blender Screenshots")
        layout.prop(settings, "shading")
        if settings.shading in {'CURRENT', 'MATERIAL', 'RENDERED'}:
            layout.prop(settings, "wait")
        layout.prop(settings, "transparent")

        layout.separator()
        layout.label(text="Image")
        layout.prop(settings, "with_interface")
        row = layout.row()
        row.enabled = not settings.with_interface
        row.prop(settings, "scale", expand=True)
        layout.prop(settings, "side_by_side")

        layout.separator()
        layout.label(text="Turntable")
        layout.row().prop(settings, "turntable_size", expand=True)
        layout.prop(settings, "turntable_duration")
        layout.row().prop(settings, "turntable_output", expand=True)


class VIEW3D_MT_tidy_screenshots(bpy.types.Menu):
    # A menu and not a popover: it closes on a click, so it is never in the image.
    bl_label = "Tidy Screenshots"

    def draw(self, context):
        layout = self.layout
        operator = VIEW3D_OT_tidy_screenshot.bl_idname
        layout.operator(operator, text="Capture", icon='RESTRICT_RENDER_OFF').step = 'SINGLE'
        layout.separator()
        layout.operator(operator, text="Capture Before").step = 'BEFORE'
        after = layout.column()
        after.enabled = bool(before)
        after.operator(operator, text="Capture After, Same View").step = 'AFTER'
        layout.separator()
        layout.operator(VIEW3D_OT_tidy_turntable.bl_idname, text="Turntable", icon='FILE_REFRESH')
        layout.separator()
        layout.prop_menu_enum(preferences(), "shading")
        layout.prop(preferences(), "with_interface")
        settings = layout.operator("wm.call_panel", text="Settings...", icon='PREFERENCES')
        settings.name = VIEW3D_PT_tidy_screenshots.__name__
        settings.keep_open = True
        layout.operator(VIEW3D_OT_tidy_screenshot_folder.bl_idname, icon='FILE_FOLDER')


def draw_header(self, context):
    self.layout.menu(VIEW3D_MT_tidy_screenshots.__name__, text="", icon='RESTRICT_RENDER_OFF')


classes = (
    TidyScreenshotsPreferences,
    VIEW3D_OT_tidy_screenshot,
    VIEW3D_OT_tidy_turntable,
    VIEW3D_OT_tidy_screenshot_folder,
    VIEW3D_PT_tidy_screenshots,
    VIEW3D_MT_tidy_screenshots,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_HT_header.append(draw_header)


def unregister():
    bpy.types.VIEW3D_HT_header.remove(draw_header)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    before.clear()
