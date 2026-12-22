# Tidy Screenshots

A Blender add-on that saves clean images of the 3D View, matching before and after images, and turntables.

It is made for add-on pages, tutorials and documentation, where a screenshot has to show the scene without the clutter, or show the same view twice.

![The same view in four shadings](images/featured-image.png)

## Features

- **Capture** saves the 3D View without its header, toolbar, sidebar, gizmos and text. They come back right after.
- **With Interface** keeps the header and the open panels in the image, to show an add-on at work.
- **Capture Before** remembers the view. **Capture After** goes back to it, even if you moved around in between.
- **Side by Side** also joins both images in one file.
- **Turntable** saves a full turn around the selected objects, as an MP4 movie or a folder of images. The framing is automatic, the loop is seamless, and nothing is added to your scene. [See an example](images/turntable.mp4).
- **Shading** forces a look for the capture: Solid, Matcap, Clay and Wireframe, Wireframe, Material Preview or Rendered. Your own shading comes back right after.
- **Size** makes images 2 or 4 times larger than the screen.
- **Transparent Background** leaves out the background and the grid.
- Overlays such as sharp edges, wireframes and the grid stay as you set them.
- Files are never overwritten: a number is added to the name.

Only the 3D View is captured, so the title bar, which can show the path of your file, is never in the image. The images do not contain the path of the .blend file either.

## Install

Blender 4.2 or later. Drag the `.zip` into the Blender window.

## Use

![The menu in the header of the 3D View](images/menu.png)

Click the camera in the header of the 3D View. **Settings** sets the name, the folder, the size and the turntable. By default, images go to `Pictures/Blender Screenshots`.

For a turntable, select the asset and turn the view to the side and height you want to start from. `Esc` stops it.

Right-click an entry of the menu to give it a shortcut.

## Good to know

- In a camera view, larger and transparent images show the frame of the camera, at the resolution of the scene.
- Cycles only works for captures at screen size, with a background. It does not work for turntables.
- In a turntable, the light follows the view, as if the asset was turning. With **Rendered**, the lights stay in the scene.
- Material Preview and Rendered need time to load. Raise **Wait** in the settings if the image is noisy or incomplete.
- If the 3D View changes size between the two captures, the side by side image is skipped.

## Build and test

```
blender --command extension build --source-dir tidy_screenshots
blender --factory-startup --python tests/test_tidy_screenshots.py
```

## License

GPL-3.0-or-later. Copyright 2026 Bobjectdev.
