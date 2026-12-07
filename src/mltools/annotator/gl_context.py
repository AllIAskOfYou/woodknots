"""OpenGL context creation (GLFW window or hidden window) and capability checks.

The app needs shader storage buffers. They are core in OpenGL 4.3. Some drivers
(e.g. Mesa's D3D12 driver used by WSLg) report 4.2 but expose
GL_ARB_shader_storage_buffer_object, which is enough: the shaders then enable
the extension explicitly.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

import imgui_bundle  # noqa: F401  (sets PYGLFW_LIBRARY so pyglfw uses imgui-bundle's glfw)
import glfw
import moderngl

SSBO_EXT = "GL_ARB_shader_storage_buffer_object"
COMPUTE_EXT = "GL_ARB_compute_shader"


class _GlfwLoader:
    """moderngl loader that resolves GL functions through glfw (works on Windows, X11, Wayland)."""

    def __init__(self) -> None:
        self.load_opengl_function = lambda name: glfw.get_proc_address(name) or 0

    def release(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


@dataclass
class GLInfo:
    renderer: str
    version: str
    version_code: int
    max_texture_size: int
    max_samples: int
    glsl_header: str  # first lines of every shader
    compute_header: str | None  # header for compute shaders, None if unsupported


def _try_create_window(width: int, height: int, title: str, visible: bool):
    glfw.default_window_hints()
    glfw.window_hint(glfw.VISIBLE, visible)
    glfw.window_hint(glfw.SAMPLES, 0)  # the default framebuffer never needs MSAA
    glfw.window_hint(glfw.DEPTH_BITS, 0)
    for major, minor in [(4, 6), (4, 5), (4, 3), (4, 2), (4, 1)]:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, major)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, minor)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        window = glfw.create_window(width, height, title, None, None)
        if window:
            return window
    return None


def _silence_glfw_errors() -> None:
    # Failed context attempts (e.g. GLXBadFBConfig for 4.6 on WSLg) are expected.
    glfw.set_error_callback(lambda code, msg: None)


def create_window(width: int = 1600, height: int = 900, title: str = "Knot annotator", visible: bool = True):
    """Create a GLFW window with the newest core context available and a moderngl context on it.

    Returns (window, ctx, info). Exits with a message if shader storage buffers are unavailable.
    """
    if not glfw.init():
        raise RuntimeError("glfw.init() failed (is a display available? On WSL check WSLg / $DISPLAY)")
    _silence_glfw_errors()
    window = _try_create_window(width, height, title, visible)
    if not window:
        glfw.terminate()
        raise RuntimeError("Could not create an OpenGL >= 4.1 core context")
    glfw.make_context_current(window)
    ctx, info = _init_moderngl()
    return window, ctx, info


def _init_moderngl():
    moderngl.init_context(_GlfwLoader())
    ctx = moderngl.get_context()
    renderer = ctx.info["GL_RENDERER"]
    version = ctx.info["GL_VERSION"]
    code = ctx.version_code
    has_ssbo = code >= 430 or SSBO_EXT in ctx.extensions
    print(f"[annotator] OpenGL renderer: {renderer}")
    print(f"[annotator] OpenGL version:  {version} (version code {code})")
    if not has_ssbo:
        raise RuntimeError(
            f"OpenGL >= 4.3 (or {SSBO_EXT}) is required, got {version}. "
            "Update the GPU driver (on WSL: a recent Mesa with the d3d12 driver, see INSTALL.md)."
        )
    if code >= 430:
        header = "#version 430 core\n"
        compute = header
    else:
        print(f"[annotator] OpenGL < 4.3: using {SSBO_EXT} on a {code} context")
        header = f"#version {code} core\n#extension {SSBO_EXT} : require\n"
        compute = header + f"#extension {COMPUTE_EXT} : require\n" if COMPUTE_EXT in ctx.extensions else None
    info = GLInfo(
        renderer=renderer,
        version=version,
        version_code=code,
        max_texture_size=int(ctx.info["GL_MAX_TEXTURE_SIZE"]),
        max_samples=int(ctx.info.get("GL_MAX_SAMPLES", 4)),
        glsl_header=header,
        compute_header=compute,
    )
    return ctx, info


def create_hidden_context():
    """Hidden window + context, used by tests and offline tools. Returns (window, ctx, info)."""
    return create_window(64, 64, "annotator-offscreen", visible=False)


def window_address(window) -> int:
    return ctypes.cast(window, ctypes.c_void_p).value


if __name__ == "__main__":  # quick capability check: python -m mltools.annotator.gl_context
    try:
        w, c, i = create_hidden_context()
        print(f"max texture size {i.max_texture_size}, max samples {i.max_samples}")
        print("OK")
    except RuntimeError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
