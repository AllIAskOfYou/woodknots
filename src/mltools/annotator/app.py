"""Knot annotator: GPU-rendered viewer of a COLMAP + OpenMVS reconstruction with 3D voxel annotations.

Run:  python -m mltools.annotator [--project DIR] [--mesh OBJ] [--sfm DIR] [--images DIR] [--annotations NPZ]
"""

from __future__ import annotations

import argparse
import math
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import glfw
import moderngl
import numpy as np
from imgui_bundle import imgui
from imgui_bundle import portable_file_dialogs as pfd

from mltools.annotator.annotations_io import load_annotations, save_annotations
from mltools.annotator.camera import OrbitCamera, RenderCam, default_orientation
from mltools.annotator.data import Mesh, SfmData, find_image_file, find_obj, load_obj, load_sfm, load_texture_rgb
from mltools.annotator.export import ExportSettings, export_coco
from mltools.annotator.gl_context import create_window, window_address
from mltools.annotator.image_panel import ImageCache, ImagePanel, PanelView
from mltools.annotator.painting import EditSession, Stroke, stroke_to_voxels
from mltools.annotator.renderer import Renderer, ViewSettings
from mltools.annotator.voxels import VoxelStore

MENU_WIDTH = 330
PANEL_FRACTION = 0.27
WINDOW_FLAGS = (
    imgui.WindowFlags_.no_title_bar
    | imgui.WindowFlags_.no_resize
    | imgui.WindowFlags_.no_move
    | imgui.WindowFlags_.no_collapse
    | imgui.WindowFlags_.no_bring_to_front_on_focus
    | imgui.WindowFlags_.no_saved_settings
)
VIEW_FLAGS = WINDOW_FLAGS | imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
MSAA_OPTIONS = [("Off", 0), ("2x MSAA", 2), ("4x MSAA", 4)]
ERASE_COLOR = (1.0, 0.25, 0.25)


def col32(r: float, g: float, b: float, a: float = 1.0) -> int:
    return imgui.get_color_u32(imgui.ImVec4(r, g, b, a))


def tex_ref(tex) -> imgui.ImTextureRef:
    return imgui.ImTextureRef(tex.glo)


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float


class App:
    def __init__(self, args: argparse.Namespace):
        self.window, self.ctx, self.info = create_window(1600, 900, "Knot annotator")
        glfw.swap_interval(1)
        imgui.create_context()
        io = imgui.get_io()
        io.set_ini_filename("")
        imgui.backends.glfw_init_for_opengl(window_address(self.window), True)
        imgui.backends.opengl3_init("#version 410")
        imgui.style_colors_dark()

        self.renderer = Renderer(self.ctx, self.info)
        self.store = VoxelStore()
        self.store.rebuild_table()
        self.settings = ViewSettings()
        self.mesh: Mesh | None = None
        self.sfm: SfmData | None = None
        self.orbit: OrbitCamera | None = None
        self.camera_touched = False
        self.view_cam: RenderCam | None = None
        self.view_dirty = True
        self.view_texture = None
        self.fb_scale = 1.0

        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="loader")
        self.jobs: dict[str, Future] = {}
        self.texture_jobs: list[tuple[int, Future]] = []
        self.texture_upload = None  # generator of the texture being uploaded
        self.status = "Load a project, a mesh or an SfM folder."
        self.loading_msg = ""
        self.loaded_from_file = False

        self.selected = 0
        self.session: EditSession | None = None
        self.brush_radius = 12.0
        self.stroke: Stroke | None = None
        self.stroke_tex = None
        self.resizing_brush: tuple[float, float, float] | None = None  # (centre x, centre y) in screen px
        self.left_press: tuple[float, float] | None = None
        self.erase = False

        self.panel = ImagePanel()
        self.cache = ImageCache(self.ctx, wake=glfw.post_empty_event)
        self.panel_size_key = None
        self.surface_query = None  # pending asynchronous surface-point query for the panel

        self.dialog = None  # (kind, pfd object)
        self.export_iter = None
        self.export_progress = (0, 0)
        self.export_settings = ExportSettings()
        self.voxel_size_input = self.store.voxel_size

        self.path_mesh = args.mesh or ""
        self.path_sfm = args.sfm or ""
        self.path_images = args.images or ""
        self.path_template = str(args.coco_template or "")
        if args.project:
            self.open_project(Path(args.project))
        else:
            if args.mesh:
                self.start_mesh_load(Path(args.mesh))
            if args.sfm:
                self.start_sfm_load(Path(args.sfm), Path(args.images) if args.images else None)
        self.pending_annotations = Path(args.annotations) if args.annotations else None

    # ================================================================== loading
    def open_project(self, root: Path) -> None:
        try:
            obj = find_obj(root)
            self.path_mesh = str(obj)
            self.start_mesh_load(obj)
        except FileNotFoundError as e:
            self.status = str(e)
        self.path_sfm = str(root)
        img = root / "images"
        self.path_images = str(img) if img.exists() else self.path_images
        self.start_sfm_load(root, img if img.exists() else None)

    def start_mesh_load(self, path: Path) -> None:
        if self.session is not None:
            self.status = "Finish the annotation before loading a mesh."
            return

        def job():
            return load_obj(find_obj(path), progress=self._set_loading)

        self.jobs["mesh"] = self._submit(job)
        self.loading_msg = f"Loading mesh {path.name}"

    def start_sfm_load(self, root: Path, images: Path | None) -> None:
        self.jobs["sfm"] = self._submit(lambda: load_sfm(root, images))

    def _submit(self, fn) -> Future:
        fut = self.pool.submit(fn)
        fut.add_done_callback(lambda f: glfw.post_empty_event())
        return fut

    def _set_loading(self, msg: str) -> None:
        self.loading_msg = msg
        glfw.post_empty_event()

    def poll_jobs(self) -> None:
        for name, fut in list(self.jobs.items()):
            if not fut.done():
                continue
            del self.jobs[name]
            try:
                result = fut.result()
            except Exception as e:
                traceback.print_exc()
                self.status = f"Loading {name} failed: {e}"
                continue
            if name == "mesh":
                self.on_mesh_loaded(result)
            elif name == "sfm":
                self.on_sfm_loaded(result)
        # textures: decoded on a worker thread, uploaded strip by strip within a per-frame time budget
        if self.texture_upload is None:
            for i, (mat, fut) in enumerate(self.texture_jobs):
                if fut.done():
                    self.texture_jobs.pop(i)
                    try:
                        self.texture_upload = self.renderer.upload_texture_steps(mat, fut.result())
                    except Exception as e:
                        self.status = f"Texture failed: {e}"
                    break
        if self.texture_upload is not None:
            t0 = time.perf_counter()
            try:
                while time.perf_counter() - t0 < 0.012:
                    if next(self.texture_upload):
                        self.texture_upload = None
                        self.view_dirty = True
                        self.invalidate_overlays()
                        break
            except Exception as e:
                self.texture_upload = None
                self.status = f"Texture upload failed: {e}"
        if not self.jobs and not self.texture_jobs and self.texture_upload is None:
            self.loading_msg = ""
        elif self.texture_jobs or self.texture_upload is not None:
            self.loading_msg = f"Loading textures ({len(self.texture_jobs) + (self.texture_upload is not None)} left)"

    def on_mesh_loaded(self, mesh: Mesh) -> None:
        self.mesh = mesh
        self.renderer.upload_mesh(mesh)
        self.texture_jobs = []
        self.texture_upload = None
        for i, m in enumerate(mesh.materials):
            if m.texture_path is not None:
                fut = self._submit(lambda p=m.texture_path: load_texture_rgb(p, self.info.max_texture_size))
                self.texture_jobs.append((i, fut))
        if not self.store.locked:
            self.store.voxel_size = mesh.diagonal / 1000.0
            self.voxel_size_input = self.store.voxel_size
            self.store.rebuild_table()
        self.reset_camera()
        self.update_panel_views()
        self.update_frustums()
        self.status = f"Mesh: {mesh.n_faces:,} faces, {len(mesh.positions):,} vertices, {len(mesh.materials)} material(s)"
        if self.pending_annotations is not None:
            self.load_annotation_file(self.pending_annotations)
            self.pending_annotations = None
        self.view_dirty = True

    def on_sfm_loaded(self, sfm: SfmData) -> None:
        self.sfm = sfm
        n_orig = len(sfm.original.images) if sfm.original else 0
        self.status = f"SfM: {len(sfm.undistorted.images)} undistorted images, {n_orig} original registered images"
        if sfm.undistorted_images_dir is None:
            self.status += " (no dense/images: panel images unavailable)"
        if self.mesh is not None and not self.camera_touched:
            self.reset_camera()
        self.update_panel_views()
        self.update_frustums()
        self.view_dirty = True

    def scene_scale(self) -> float:
        if self.mesh is not None:
            return self.mesh.diagonal
        if self.sfm is not None and self.sfm.undistorted.images:
            c = np.array([im.center for im in self.sfm.undistorted.images.values()])
            return float(np.linalg.norm(c.max(0) - c.min(0))) or 1.0
        return 1.0

    def _clip(self, cam: RenderCam) -> RenderCam:
        if self.mesh is not None:
            lo, hi = self.mesh.bbox
            diag = self.mesh.diagonal
            dist = float(np.linalg.norm(cam.center - (lo + hi) / 2))
            cam.near = max(diag * 1e-4, (dist - diag) * 0.5)
            cam.far = dist + 2 * diag
        return cam

    def update_panel_views(self) -> None:
        if self.sfm is None:
            return
        views = []
        for im, cam in self.sfm.dense_views:
            rc = self._clip(RenderCam.from_colmap(cam, im))
            views.append(PanelView(im.name, find_image_file(self.sfm.undistorted_images_dir, im.name), rc))
        self.panel.set_views(views)

    def update_frustums(self) -> None:
        if self.sfm is None:
            return
        cams = [RenderCam.from_colmap(cam, im) for im, cam in self.sfm.dense_views]
        self.renderer.set_frustums(cams, self.scene_scale() * 0.04)

    def reset_camera(self) -> None:
        if self.mesh is None:
            return
        down = None
        if self.sfm is not None and self.sfm.undistorted.images:
            down = np.mean([im.R[1] for im in self.sfm.undistorted.images.values()], axis=0)
        lo, hi = self.mesh.bbox
        R = default_orientation(self.mesh.positions, down)
        self.orbit = OrbitCamera.fit(lo.astype(np.float64), hi.astype(np.float64), R)
        self.camera_touched = False
        self.on_camera_changed()

    def on_camera_changed(self) -> None:
        self.view_dirty = True
        self.panel.pending_update = True

    def invalidate_overlays(self) -> None:
        for s in self.panel.slots:
            s.overlay_key = None

    # ================================================================== annotations
    def editing_id(self) -> int:
        return self.session.ann_id if self.session else 0

    def sync_store(self) -> None:
        self.renderer.sync_annotations(self.store, need_sprites=self.settings.sprites)

    def new_annotation(self) -> None:
        ann = self.store.new_annotation()
        self.store.lock()
        self.session = EditSession(ann, is_new=True)
        self.selected = ann
        self.erase = False
        self.after_annotation_change()

    def edit_annotation(self) -> None:
        if self.selected in self.store.annotations:
            self.session = EditSession(self.selected, is_new=False)
            self.erase = False
            self.after_annotation_change()

    def finish_annotation(self, save: bool) -> None:
        if self.session is None:
            return
        if not save:
            self.session.cancel(self.store)
            if self.session.ann_id not in self.store.annotations:
                self.selected = 0
        elif self.store.annotations[self.session.ann_id].n_voxels == 0 and self.session.is_new:
            self.store.delete_annotation(self.session.ann_id)
            self.selected = 0
            self.status = "Empty annotation discarded."
        self.session = None
        self.stroke = None
        if not self.store.annotations and not self.loaded_from_file:
            self.store.locked = False
        self.after_annotation_change()

    def delete_selected(self) -> None:
        if self.selected in self.store.annotations:
            self.store.delete_annotation(self.selected)
            self.selected = 0
            self.after_annotation_change()

    def after_annotation_change(self) -> None:
        self.sync_store()
        self.view_dirty = True
        self.invalidate_overlays()

    def undo(self) -> None:
        if self.session and self.session.undo_last(self.store):
            self.after_annotation_change()

    def finish_stroke(self) -> None:
        stroke, self.stroke = self.stroke, None
        if stroke is None or self.session is None or self.view_cam is None or not stroke.points:
            return
        t0 = time.perf_counter()
        keys, s = stroke_to_voxels(self.renderer, self.view_cam, stroke, self.store)
        changed = self.session.apply(self.store, keys, stroke.erase)
        dt = (time.perf_counter() - t0) * 1000
        self.status = f"Stroke: {keys.size} voxels hit, {changed} changed (x{s:.1f} supersampling, {dt:.0f} ms)"
        self.after_annotation_change()

    # ================================================================== files
    def poll_dialog(self) -> None:
        if self.dialog is None:
            return
        kind, dlg = self.dialog
        if not dlg.ready(0):
            return
        self.dialog = None
        res = dlg.result()
        if isinstance(res, list):
            res = res[0] if res else ""
        if not res:
            return
        p = Path(res)
        if kind == "project":
            self.open_project(p)
        elif kind == "mesh":
            self.path_mesh = str(p)
            self.start_mesh_load(p)
        elif kind == "sfm":
            self.path_sfm = str(p)
            self.start_sfm_load(p, Path(self.path_images) if self.path_images else None)
        elif kind == "images":
            self.path_images = str(p)
            if self.path_sfm:
                self.start_sfm_load(Path(self.path_sfm), p)
        elif kind == "save":
            self.save_annotation_file(p)
        elif kind == "load":
            self.load_annotation_file(p)
        elif kind == "export":
            self.start_export(p)
        elif kind == "template":
            self.path_template = str(p)

    def open_dialog(self, kind: str) -> None:
        if self.dialog is not None:
            return
        start = self.path_sfm or str(Path.cwd())
        try:
            if kind in ("project", "sfm", "images"):
                dlg = pfd.select_folder(f"Select {kind} folder", start)
            elif kind == "mesh":
                dlg = pfd.open_file("Open mesh", start, ["OBJ meshes", "*.obj", "All files", "*"])
            elif kind == "load":
                dlg = pfd.open_file("Load annotations", start, ["Annotations", "*.npz", "All files", "*"])
            elif kind == "template":
                dlg = pfd.open_file("COCO template", start, ["COCO JSON", "*.json", "All files", "*"])
            elif kind == "save":
                dlg = pfd.save_file("Save annotations", str(Path(start) / "annotations.npz"), ["Annotations", "*.npz"])
            elif kind == "export":
                dlg = pfd.save_file("Export COCO", str(Path(start) / "knots_coco.json"), ["COCO JSON", "*.json"])
            else:
                return
            self.dialog = (kind, dlg)
        except Exception as e:
            self.status = f"File dialog unavailable ({e}); type the path instead."

    def save_annotation_file(self, p: Path) -> None:
        try:
            save_annotations(self.store, p)
            self.status = f"Saved {len(self.store.annotations)} annotations to {p}"
        except Exception as e:
            self.status = f"Save failed: {e}"

    def load_annotation_file(self, p: Path) -> None:
        try:
            load_annotations(p, self.store)
            self.voxel_size_input = self.store.voxel_size
            self.loaded_from_file = True
            self.selected = 0
            self.status = f"Loaded {len(self.store.annotations)} annotations (voxel size {self.store.voxel_size:.5g}, locked)"
            self.renderer.sprite_version = -1
            self.after_annotation_change()
        except Exception as e:
            traceback.print_exc()
            self.status = f"Load failed: {e}"

    def start_export(self, p: Path) -> None:
        if self.sfm is None or self.mesh is None:
            self.status = "Export needs a mesh and an SfM model."
            return
        self.sync_store()
        self.export_settings.template = Path(self.path_template) if self.path_template else None
        self.export_iter = export_coco(self.renderer, self.store, self.sfm, p, self.export_settings)
        self.export_path = p
        self.export_progress = (0, len(self.sfm.pairs) or len(self.sfm.undistorted.images))

    def step_export(self) -> None:
        if self.export_iter is None:
            return
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < 0.05:
                done, total, _ = next(self.export_iter)
                self.export_progress = (done, total)
        except StopIteration:
            self.export_iter = None
            self.status = f"Exported COCO to {self.export_path}"
        except Exception as e:
            traceback.print_exc()
            self.export_iter = None
            self.status = f"Export failed: {e}"

    # ================================================================== main loop
    def busy(self) -> bool:
        return bool(self.jobs or self.texture_jobs or self.texture_upload is not None or self.cache.busy or self.export_iter is not None)

    def run(self) -> None:
        frames_left = 3
        while not glfw.window_should_close(self.window):
            if frames_left > 0 or self.export_iter is not None or self.texture_upload is not None:
                glfw.poll_events()
            else:
                timeout = self.panel.due()
                if self.dialog is not None:
                    timeout = min(timeout, 0.1)
                if math.isinf(timeout):
                    glfw.wait_events()
                else:
                    glfw.wait_events_timeout(max(timeout, 0.001))
                frames_left = 3
            frames_left -= 1
            if self.frame():
                frames_left = 3
        self.shutdown()

    def shutdown(self) -> None:
        self.cache.shutdown()
        self.pool.shutdown(wait=False, cancel_futures=True)
        imgui.backends.opengl3_shutdown()
        imgui.backends.glfw_shutdown()
        imgui.destroy_context()
        glfw.terminate()

    def frame(self) -> bool:
        """One UI frame. Returns True if something is still changing (keep drawing)."""
        self.poll_jobs()
        self.poll_dialog()
        self.step_export()
        if self.cache.poll():
            self.invalidate_overlays()

        imgui.backends.opengl3_new_frame()
        imgui.backends.glfw_new_frame()
        imgui.new_frame()
        io = imgui.get_io()
        self.fb_scale = float(io.display_framebuffer_scale.x) or 1.0
        W, H = io.display_size.x, io.display_size.y
        panel_w = max(200.0, (W - MENU_WIDTH) * PANEL_FRACTION)
        menu = Rect(0, 0, MENU_WIDTH, H)
        view = Rect(MENU_WIDTH, 0, max(1.0, W - MENU_WIDTH - panel_w), H)
        panel = Rect(view.x + view.w, 0, panel_w, H)

        self.handle_keys()
        self.draw_menu(menu)
        animating = self.draw_view(view)
        self.update_panel_selection()
        self.draw_panel(panel)
        imgui.render()

        fbw, fbh = glfw.get_framebuffer_size(self.window)
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, fbw, fbh)
        self.ctx.clear(0.1, 0.1, 0.1, 1.0)
        imgui.backends.opengl3_render_draw_data(imgui.get_draw_data())
        glfw.swap_buffers(self.window)
        return animating or self.busy()

    # ================================================================== input
    def handle_keys(self) -> None:
        io = imgui.get_io()
        if io.want_text_input:
            return
        if imgui.is_key_pressed(imgui.Key.q, False):
            self.panel.zoom = not self.panel.zoom
        if self.session is not None:
            if imgui.is_key_pressed(imgui.Key.e, False) and self.stroke is None:
                self.erase = not self.erase
            if io.key_ctrl and imgui.is_key_pressed(imgui.Key.z, True) and self.stroke is None:
                self.undo()

    def draw_view(self, r: Rect) -> bool:
        imgui.set_next_window_pos((r.x, r.y))
        imgui.set_next_window_size((r.w, r.h))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.begin("##view", None, VIEW_FLAGS)
        imgui.pop_style_var()
        animating = False
        s = self.fb_scale
        vw, vh = max(1, int(r.w * s)), max(1, int(r.h * s))
        if self.orbit is None:
            msg = self.loading_msg or "No mesh loaded"
            imgui.set_cursor_pos((r.w / 2 - 80, r.h / 2))
            imgui.text(msg)
            imgui.end()
            return bool(self.jobs)

        imgui.set_cursor_pos((0, 0))
        imgui.invisible_button("##canvas", (r.w, r.h), imgui.ButtonFlags_.mouse_button_left | imgui.ButtonFlags_.mouse_button_right)
        hovered = imgui.is_item_hovered()
        io = imgui.get_io()
        mx, my = io.mouse_pos.x - r.x, io.mouse_pos.y - r.y
        px, py = mx * s, my * s  # framebuffer pixels of the view

        stroking = self.stroke is not None
        # ---- navigation (not while painting / resizing the brush)
        if not stroking and self.resizing_brush is None:
            if imgui.is_item_active() and imgui.is_mouse_dragging(imgui.MouseButton_.right, 0.0):
                d = io.mouse_delta
                if d.x or d.y:
                    if io.key_shift:
                        self.orbit.pan(d.x * s, d.y * s, vh)
                    else:
                        self.orbit.rotate(d.x, d.y)
                    self.camera_touched = True
                    self.on_camera_changed()
            if hovered and io.mouse_wheel:
                self.orbit.zoom(io.mouse_wheel)
                self.camera_touched = True
                self.on_camera_changed()

        # ---- left button
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            if self.session is not None:
                if io.key_shift:
                    # Blender-style: the current radius is the distance to a virtual centre
                    self.resizing_brush = (mx - self.brush_radius, my, self.brush_radius)
                elif self.view_cam is not None:
                    self.stroke = Stroke((vw, vh), self.brush_radius * s, self.erase)
                    self.ensure_stroke_texture(vw, vh)
                    self.add_stroke_point(px, py)
            else:
                self.left_press = (mx, my)
        if self.resizing_brush is not None:
            cx, cy, _ = self.resizing_brush
            self.brush_radius = float(np.clip(math.hypot(mx - cx, my - cy), 1.0, 500.0))
            if not imgui.is_mouse_down(imgui.MouseButton_.left):
                self.resizing_brush = None
        if self.stroke is not None:
            if imgui.is_mouse_down(imgui.MouseButton_.left):
                self.add_stroke_point(px, py)
            else:
                self.finish_stroke()
        if self.left_press is not None and imgui.is_mouse_released(imgui.MouseButton_.left):
            x0, y0 = self.left_press
            self.left_press = None
            if hovered and math.hypot(mx - x0, my - y0) < 4:
                self.pick(px, py)

        # ---- render the scene only when something changed and no stroke is in progress
        if self.view_dirty and self.stroke is None:
            self.view_cam = self._clip(self.orbit.render_cam(vw, vh))
            self.settings.editing = self.editing_id()
            self.settings.prefer = self.editing_id() or self.selected
            self.sync_store()
            self.view_texture = self.renderer.render_view(self.view_cam, self.store, self.settings)
            self.view_dirty = False
        elif self.view_cam is not None and (self.view_cam.width, self.view_cam.height) != (vw, vh) and self.stroke is None:
            self.view_dirty = True
            animating = True

        dl = imgui.get_window_draw_list()
        if self.view_texture is not None:
            dl.add_image(tex_ref(self.view_texture), (r.x, r.y), (r.x + r.w, r.y + r.h))
        if self.stroke is not None and self.stroke_tex is not None:
            c = ERASE_COLOR if self.stroke.erase else self.store.annotations[self.session.ann_id].color
            dl.add_image(tex_ref(self.stroke_tex), (r.x, r.y), (r.x + r.w, r.y + r.h), None, None, col32(*c, 0.55))

        # ---- brush cursor and mode label
        if self.session is not None and (hovered or stroking or self.resizing_brush):
            if self.resizing_brush is not None:
                cx, cy, _ = self.resizing_brush
                centre = (r.x + cx, r.y + cy)
            else:
                centre = (r.x + mx, r.y + my)
            mode_col = ERASE_COLOR if self.erase else (0.95, 0.95, 0.95)
            dl.add_circle(centre, self.brush_radius, col32(*mode_col, 0.9), 0, 1.0)
            label = "ERASE" if self.erase else "DRAW"
            dl.add_text((centre[0] + self.brush_radius + 4, centre[1] - 8), col32(*mode_col, 1.0), label)
        if self.loading_msg:
            dl.add_text((r.x + 10, r.y + 10), col32(1, 1, 0.6), self.loading_msg)
        imgui.end()
        return animating or self.view_dirty

    def ensure_stroke_texture(self, w: int, h: int) -> None:
        if self.stroke_tex is None or self.stroke_tex.size != (w, h):
            if self.stroke_tex is not None:
                self.stroke_tex.release()
            self.stroke_tex = self.ctx.texture((w, h), 1, alignment=1)
            self.stroke_tex.swizzle = "111R"
            self.stroke_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.stroke_tex.write(np.zeros((h, w), np.uint8).tobytes(), alignment=1)

    def add_stroke_point(self, px: float, py: float) -> None:
        rect = self.stroke.add_point(px, py)
        if rect is None:
            return
        x0, y0, x1, y1 = rect
        sub = np.ascontiguousarray(self.stroke.mask[y0:y1, x0:x1])
        self.stroke_tex.write(sub.tobytes(), viewport=(x0, y0, x1 - x0, y1 - y0), alignment=1)

    def pick(self, px: float, py: float) -> None:
        """Select the annotation under the cursor (ID pass of one pixel)."""
        if self.view_cam is None:
            return
        cam = self.view_cam.region(math.floor(px), math.floor(py), 1, 1)
        ann = int(self.renderer.id_map(cam, self.store, prefer=self.selected)[0, 0, 0])
        if ann != self.selected:
            self.selected = ann
            self.view_dirty = True
            self.invalidate_overlays()

    # ================================================================== menu
    def draw_menu(self, r: Rect) -> None:
        imgui.set_next_window_pos((r.x, r.y))
        imgui.set_next_window_size((r.w, r.h))
        imgui.begin("##menu", None, WINDOW_FLAGS)
        editing = self.session is not None
        busy_export = self.export_iter is not None

        imgui.separator_text("Data")
        imgui.begin_disabled(editing or busy_export)
        if imgui.button("Open project folder...", (-1, 0)):
            self.open_dialog("project")
        w3 = (imgui.get_content_region_avail().x - 2 * imgui.get_style().item_spacing.x) / 3
        if imgui.button("Mesh...", (w3, 0)):
            self.open_dialog("mesh")
        imgui.same_line()
        if imgui.button("SfM...", (w3, 0)):
            self.open_dialog("sfm")
        imgui.same_line()
        if imgui.button("Images...", (w3, 0)):
            self.open_dialog("images")
        if imgui.tree_node("Paths"):
            _, self.path_mesh = imgui.input_text("mesh", self.path_mesh)
            _, self.path_sfm = imgui.input_text("sfm", self.path_sfm)
            _, self.path_images = imgui.input_text("images", self.path_images)
            if imgui.button("Load paths"):
                if self.path_mesh:
                    self.start_mesh_load(Path(self.path_mesh))
                if self.path_sfm:
                    self.start_sfm_load(Path(self.path_sfm), Path(self.path_images) if self.path_images else None)
            imgui.tree_pop()
        imgui.end_disabled()

        imgui.separator_text("View")
        _, self.settings.show_frustums = _checkbox("Camera frustums", self.settings.show_frustums, self)
        labels = [l for l, _ in MSAA_OPTIONS]
        idx = next(i for i, (_, v) in enumerate(MSAA_OPTIONS) if v == self.settings.msaa)
        imgui.set_next_item_width(-1)
        changed, idx = imgui.combo("##aa", idx, labels)
        if changed:
            self.settings.msaa = min(MSAA_OPTIONS[idx][1], self.info.max_samples)
            self.view_dirty = True
        changed, sprites = imgui.checkbox("Voxel sprites instead of tint", self.settings.sprites)
        if changed:
            self.settings.sprites = sprites
            self.sync_store()
            self.view_dirty = True
        if self.settings.sprites:
            imgui.set_next_item_width(-1)
            changed, v = imgui.slider_float("##sprite", self.settings.sprite_scale, 0.1, 4.0, "sprite size %.2f x voxel")
            if changed:
                self.settings.sprite_scale = v
                self.view_dirty = True
        _, self.settings.annotations_on = _checkbox("Show annotations", self.settings.annotations_on, self)
        if imgui.button("Reset camera", (-1, 0)):
            self.reset_camera()

        imgui.separator_text("Voxels")
        if self.store.locked:
            imgui.text(f"Voxel size: {self.store.voxel_size:.5g} (locked)")
        else:
            imgui.set_next_item_width(140)
            changed, v = imgui.input_float("voxel size", self.voxel_size_input, 0.0, 0.0, "%.5g", imgui.InputTextFlags_.enter_returns_true)
            if changed and v > 0:
                self.voxel_size_input = v
                self.store.set_voxel_size(v)
                self.store.rebuild_table()
                self.view_dirty = True
            elif not changed:
                self.voxel_size_input = v if v > 0 else self.voxel_size_input
            _, self.settings.show_grid = _checkbox("Show voxel grid", self.settings.show_grid, self)
        if self.store.locked and self.settings.show_grid:
            self.settings.show_grid = False
            self.view_dirty = True

        imgui.separator_text("Annotation")
        if editing:
            ann = self.store.annotations[self.session.ann_id]
            imgui.color_button("##c", imgui.ImVec4(*ann.color, 1.0), 0, (16, 16))
            imgui.same_line()
            imgui.text(f"Editing #{ann.ann_id}: {ann.n_voxels} voxels")
            mode = "ERASE" if self.erase else "DRAW"
            imgui.text_colored(imgui.ImVec4(*(ERASE_COLOR if self.erase else (0.6, 1, 0.6)), 1), f"Mode: {mode}  (E toggles)")
            imgui.set_next_item_width(-1)
            _, self.brush_radius = imgui.slider_float("##brush", self.brush_radius, 1.0, 300.0, "brush radius %.0f px")
            imgui.text_disabled("Shift + left drag: brush size")
            imgui.begin_disabled(not self.session.undo)
            if imgui.button(f"Undo stroke (Ctrl+Z) [{len(self.session.undo)}]", (-1, 0)):
                self.undo()
            imgui.end_disabled()
            w2 = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
            if imgui.button("Add annotation", (w2, 0)):
                self.finish_annotation(save=True)
            imgui.same_line()
            if imgui.button("Cancel", (w2, 0)):
                self.finish_annotation(save=False)
        else:
            imgui.begin_disabled(self.mesh is None or busy_export)
            if imgui.button("New annotation", (-1, 0)):
                self.new_annotation()
            imgui.end_disabled()
            has_sel = self.selected in self.store.annotations
            imgui.begin_disabled(not has_sel or busy_export)
            w2 = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
            if imgui.button("Edit annotation", (w2, 0)):
                self.edit_annotation()
            imgui.same_line()
            if imgui.button("Delete annotation", (w2, 0)):
                self.delete_selected()
            imgui.end_disabled()

        imgui.separator_text("Image panel")
        _, self.panel.zoom = imgui.checkbox("Zoom on target (Q)", self.panel.zoom)
        imgui.set_next_item_width(-1)
        _, self.panel.zoom_factor = imgui.slider_float("##zf", self.panel.zoom_factor, 1.5, 16.0, "zoom %.1fx")

        imgui.separator_text("Files")
        imgui.begin_disabled(editing or busy_export)
        w2 = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        if imgui.button("Save annotations...", (w2, 0)):
            self.open_dialog("save")
        imgui.same_line()
        if imgui.button("Load annotations...", (w2, 0)):
            self.open_dialog("load")
        imgui.set_next_item_width(120)
        _, self.export_settings.min_area = imgui.input_float("min area (px²)", self.export_settings.min_area, 0, 0, "%.0f")
        imgui.set_next_item_width(-60)
        _, self.path_template = imgui.input_text("##tpl", self.path_template)
        imgui.same_line()
        if imgui.button("tpl..."):
            self.open_dialog("template")
        imgui.text_disabled("COCO template (optional)")
        imgui.begin_disabled(self.sfm is None or self.mesh is None)
        if imgui.button("Export COCO...", (-1, 0)):
            self.open_dialog("export")
        imgui.end_disabled()
        imgui.end_disabled()
        if busy_export:
            d, t = self.export_progress
            imgui.progress_bar(d / max(t, 1), (-1, 0), f"export {d}/{t}")

        imgui.separator_text(f"Annotations ({len(self.store.annotations)})")
        imgui.begin_child("##list", (0, -110))
        for ann_id in sorted(self.store.annotations):
            a = self.store.annotations[ann_id]
            imgui.color_button(f"##c{ann_id}", imgui.ImVec4(*a.color, 1.0), 0, (14, 14))
            imgui.same_line()
            label = f"#{ann_id}   {a.n_voxels} voxels"
            if self.session is not None and self.session.ann_id == ann_id:
                label += "  (editing)"
            clicked, _ = imgui.selectable(f"{label}##{ann_id}", self.selected == ann_id)
            if clicked and self.session is None:
                self.selected = 0 if self.selected == ann_id else ann_id
                self.view_dirty = True
                self.invalidate_overlays()
        imgui.end_child()

        imgui.separator()
        imgui.text_wrapped(self.status)
        imgui.text_disabled(self.info.renderer[:48])
        imgui.end()

    # ================================================================== image panel
    def update_panel_selection(self) -> None:
        """Throttled panel update. The surface point under the view centre is read asynchronously:
        requested in one frame, used in the next, so the UI never waits for a GPU readback."""
        if self.surface_query is not None:
            handle, cam_center, fallback = self.surface_query
            self.surface_query = None
            target = self.renderer.resolve_surface_point(handle)
            self.panel.select(target if target is not None else fallback, cam_center)
            if self.panel.zoom:
                self.invalidate_overlays()
            glfw.post_empty_event()
            return
        if not self.panel.views or self.orbit is None or self.view_cam is None:
            return
        if self.panel.due() > 0:
            return
        cam = self.view_cam
        if self.mesh is None:
            self.panel.select(self.orbit.center.copy(), cam.center)
            return
        self.panel.pending_update = False
        self.panel.last_update = time.perf_counter()
        handle = self.renderer.request_surface_point(cam, cam.width / 2, cam.height / 2)
        self.surface_query = (handle, cam.center.copy(), self.orbit.center.copy())
        glfw.post_empty_event()  # make sure the next frame comes to collect the result

    def draw_panel(self, r: Rect) -> None:
        imgui.set_next_window_pos((r.x, r.y))
        imgui.set_next_window_size((r.w, r.h))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (4, 4))
        imgui.begin("##panel", None, VIEW_FLAGS)
        imgui.pop_style_var()
        dl = imgui.get_window_draw_list()
        if not self.panel.views:
            imgui.text_wrapped("Load an SfM model (with dense/images) to see matching images here.")
            imgui.end()
            return
        pad = 4
        slot_h = (r.h - pad * 4) / 3
        slot_w = r.w - 2 * pad
        s = self.fb_scale
        for k, slot in enumerate(self.panel.slots):
            y = r.y + pad + k * (slot_h + pad)
            box = Rect(r.x + pad, y, slot_w, slot_h)
            dl.add_rect_filled((box.x, box.y), (box.x + box.w, box.y + box.h), col32(0.05, 0.05, 0.06))
            if slot.view is None:
                dl.add_text((box.x + 6, box.y + 6), col32(0.6, 0.6, 0.6), "no image sees the target")
                continue
            view = self.panel.views[slot.view]
            c = view.cam
            aspect = box.w / max(box.h, 1)
            if self.panel.zoom:
                x0, y0, cw, ch = self.panel.crop_rect(view, aspect)
            else:
                x0, y0, cw, ch = 0.0, 0.0, float(c.width), float(c.height)
            # fit (cw x ch) into the box
            fit = min(box.w / cw, box.h / ch)
            dw, dh = cw * fit, ch * fit
            p0 = (box.x + (box.w - dw) / 2, box.y + (box.h - dh) / 2)
            p1 = (p0[0] + dw, p0[1] + dh)
            uv0 = (x0 / c.width, y0 / c.height)
            uv1 = ((x0 + cw) / c.width, (y0 + ch) / c.height)

            tex = None
            if view.path is not None:
                # full view: downscaled to the slot size; zoom: full resolution
                want = 0 if self.panel.zoom else _bucket(max(dw, dh) * s)
                tex = self.cache.get(view.path, want) or self.cache.best_available(view.path)
            if tex is not None:
                dl.add_image(tex_ref(tex), p0, p1, uv0, uv1)
            else:
                dl.add_text((box.x + 6, box.y + 22), col32(0.7, 0.7, 0.7), "loading..." if view.path else "image file not found")

            # annotation overlay rendered with this image's camera at display resolution
            ow, oh = max(1, int(dw * s)), max(1, int(dh * s))
            key = (slot.view, self.store.version, self.selected, self.editing_id(), round(x0, 1), round(y0, 1), round(cw, 1), ow, oh, self.settings.annotations_on)
            if self.settings.annotations_on and self.mesh is not None and self.store.annotations:
                if slot.overlay_key != key:
                    self.sync_store()
                    ocam = c.region(x0, y0, ow, oh, ow / cw)
                    prefer = self.editing_id() or self.selected
                    slot.overlay = self.renderer.render_overlay(ocam, self.store, prefer, self.editing_id(), slot.overlay)
                    slot.overlay_key = key
                if slot.overlay is not None:
                    dl.add_image(tex_ref(slot.overlay), p0, p1)
            if self.panel.target is not None:
                uv, _ = c.project(self.panel.target[None])
                tx = p0[0] + (uv[0, 0] - x0) * fit
                ty = p0[1] + (uv[0, 1] - y0) * fit
                if p0[0] <= tx <= p1[0] and p0[1] <= ty <= p1[1]:
                    dl.add_circle((tx, ty), 5, col32(1, 1, 0.3, 0.9), 0, 1.5)
            dl.add_text((box.x + 6, box.y + 4), col32(1, 1, 1), view.name + ("  [zoom]" if self.panel.zoom else ""))
        imgui.end()


def _bucket(px: float) -> int:
    """Round a display size up to a power of two so small resizes don't trigger reloads."""
    return int(2 ** math.ceil(math.log2(max(px, 256))))


def _checkbox(label: str, value: bool, app: App) -> tuple[bool, bool]:
    changed, v = imgui.checkbox(label, value)
    if changed:
        app.view_dirty = True
        app.invalidate_overlays()
    return changed, v


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3D knot annotation on a COLMAP + OpenMVS reconstruction")
    p.add_argument("--project", help="project folder with mesh/, sparse/, dense/, images/")
    p.add_argument("--mesh", help="textured OBJ (or folder containing it)")
    p.add_argument("--sfm", help="COLMAP project folder (with sparse/ and dense/)")
    p.add_argument("--images", help="processed images folder (default: <sfm>/images)")
    p.add_argument("--annotations", help="annotation file (.npz) to load after the mesh")
    p.add_argument("--coco-template", help="existing COCO file whose categories/info/image ids the export copies")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    app = App(args)
    glfw.maximize_window(app.window)
    app.run()


if __name__ == "__main__":
    main()
