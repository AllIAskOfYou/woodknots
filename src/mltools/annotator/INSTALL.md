# Knot annotator: installation

The annotator is a desktop app (`mltools.annotator`) for viewing a COLMAP + OpenMVS reconstruction of a log and annotating knots in 3D. It needs Python 3.11–3.13 and an OpenGL 4.3 GPU driver. OpenGL 4.2 also works if the driver offers `GL_ARB_shader_storage_buffer_object` and `GL_ARB_compute_shader`, as WSLg does. At startup the app prints the OpenGL renderer and version it got, and it exits with a message if the driver is not good enough.

The app itself needs only a few packages: numpy, opencv-python, pillow, moderngl, imgui-bundle, glfw and pycolmap. The rest of `mltools` (torch, ultralytics, ...) is not needed. Below, the "minimal" install puts in only those packages; the "full" install sets up the whole repository.

## Windows (native)

1. Install a current NVIDIA driver; it provides OpenGL 4.6.
2. Install Python 3.12 from python.org (tick "Add python.exe to PATH") and git.
3. In PowerShell:

   ```powershell
   git clone <repo-url> mltools
   cd mltools
   py -3.12 -m venv .venv-annotator
   .\.venv-annotator\Scripts\Activate.ps1
   pip install numpy opencv-python pillow moderngl imgui-bundle glfw pycolmap
   pip install --no-deps -e .
   ```

   For the full environment, use `uv sync --extra annotator` instead (installs all of `mltools`).

4. Run it:

   ```powershell
   python -m mltools.annotator --project D:\logs\log01
   # or: knot-annotator --mesh D:\logs\log01\mesh\textured.obj --sfm D:\logs\log01 --images D:\logs\log01\images
   ```

File dialogs use the native Windows dialogs; nothing else is needed.

## WSL2 Ubuntu (WSLg) with an NVIDIA GPU

WSLg runs OpenGL on the Windows GPU through Mesa's `d3d12` driver. Don't install the NVIDIA Linux driver inside WSL: the Windows driver provides GPU access.

1. On Windows: install a current NVIDIA driver and update WSL (`wsl --update` in PowerShell). Windows 11 or Windows 10 21H2+ is needed for WSLg.
2. In Ubuntu:

   ```bash
   sudo apt update
   sudo apt install -y mesa-utils libgl1 libegl1 libglx-mesa0 libgl1-mesa-dri zenity
   glxinfo -B | grep -E "renderer|version"
   ```

   The renderer must say `D3D12 (NVIDIA ...)`. If it says `llvmpipe`, OpenGL is running on the CPU: update WSL and the Windows driver, and run `wsl --shutdown` before starting Ubuntu again. On machines with several GPUs, pick the NVIDIA one with `export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`.

   If `glxinfo` (or the app) says `unable to open display`, the shell is missing WSLg's display variables. This happens e.g. in VS Code terminals after WSL was updated or restarted. Reload the VS Code window or open a new WSL terminal, or set them:

   ```bash
   export DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir
   ```

   Ubuntu 22.04's Mesa (23.2) reports OpenGL 4.2 with the needed extensions, which is enough. `zenity` provides the file dialogs; without it, type paths into the "Paths" fields in the menu.

3. Install, either minimal:

   ```bash
   cd ~/mltools
   python3 -m venv .venv-annotator && source .venv-annotator/bin/activate
   pip install numpy opencv-python pillow moderngl imgui-bundle glfw pycolmap
   pip install --no-deps -e .
   ```

   or full: `uv sync --extra annotator`. Note that `uv sync` removes packages that are not declared in `pyproject.toml`.

4. Run it: `python -m mltools.annotator --project /mnt/d/logs/log01`. Reading big meshes and images from `/mnt/c` or `/mnt/d` is slow. Copying a project into the Linux file system (e.g. `~/data`) makes the first load much faster.

## Data layout

`--project DIR` (or **Open project folder...**) expects:

```
DIR/mesh/textured.obj (+ .mtl and PNG textures)   OpenMVS
DIR/sparse/ or DIR/sparse/0/                      original COLMAP model (distorted cameras)
DIR/dense/sparse/ + DIR/dense/images/             undistorted model and images (image_undistorter)
DIR/images/                                       processed images (sizes used by the COCO export)
```

Paths can also be given separately with `--mesh`, `--sfm` and `--images`. `--annotations file.npz` loads saved annotations. `--coco-template file.json` makes the export copy the categories, info, licenses and image ids of an existing COCO file.

The first load of a mesh parses the OBJ (about 8 s for 4M faces) and caches the result in `~/.cache/mltools_annotator` (set `ANNOTATOR_CACHE` to change this); later loads take well under a second.

## Tests

```bash
uv run --group dev pytest tests/annotator        # or: pip install pytest && pytest tests/annotator
```

The GPU tests open a hidden window, so they need a display (on WSL, WSLg provides one). Without one, they are skipped.

## Controls

| Input | Action |
|---|---|
| Right drag | Rotate around the orbit centre |
| Shift + right drag | Pan (moves the orbit centre) |
| Wheel | Zoom towards the orbit centre |
| Left click (outside annotation mode) | Select the annotation under the cursor |
| Left drag (annotation mode) | Paint / erase |
| Shift + left drag (annotation mode) | Change the brush size |
| E | Toggle draw / erase |
| Ctrl+Z | Undo the last stroke |
| Q | Image panel: full image / zoom on the target point |
