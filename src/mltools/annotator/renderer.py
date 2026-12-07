"""GPU rendering: textured mesh with voxel annotations, frustums, sprites and offscreen passes."""

from __future__ import annotations

from dataclasses import dataclass

import moderngl
import numpy as np

from mltools.annotator import shaders as S
from mltools.annotator.camera import RenderCam
from mltools.annotator.data import Mesh
from mltools.annotator.gl_context import GLInfo
from mltools.annotator.voxels import VoxelStore, voxel_centers


def create_rgb_texture(ctx: moderngl.Context, rgb: np.ndarray, rows: int = 64) -> moderngl.Texture:
    """RGB uint8 image -> mipmapped texture, uploaded in strips of `rows` rows.

    Strip uploads are consistently fast; one big texture.write (or a pixel buffer) of an 8192^2 image
    takes 5-17 s on Mesa's d3d12 driver (WSLg), strips take ~0.4 s.
    """
    h, w = rgb.shape[:2]
    tex = ctx.texture((w, h), 3, alignment=1)
    for y in range(0, h, rows):
        n = min(rows, h - y)
        tex.write(np.ascontiguousarray(rgb[y : y + n]).tobytes(), viewport=(0, y, w, n), alignment=1)
    tex.build_mipmaps()
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    tex.repeat_x = tex.repeat_y = False
    return tex


def _mat(m: np.ndarray) -> bytes:
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()  # GLSL matrices are column-major


def _set(prog: moderngl.Program, name: str, value) -> None:
    u = prog.get(name, None)
    if u is None:
        return
    if isinstance(value, np.ndarray) and value.shape == (4, 4):
        u.write(_mat(value))
    elif isinstance(value, np.ndarray):
        u.value = tuple(float(x) for x in value)
    else:
        u.value = value


@dataclass
class ViewSettings:
    msaa: int = 0  # 0, 2 or 4
    show_frustums: bool = False
    show_grid: bool = False
    sprites: bool = False  # point sprites instead of surface tint
    sprite_scale: float = 0.8  # sprite diameter as a multiple of the voxel size
    annotations_on: bool = True
    prefer: int = 0  # selected annotation
    editing: int = 0  # annotation being edited (others grey)
    background: tuple[float, float, float] = (0.13, 0.14, 0.16)


class ViewTarget:
    """Render target for the interactive view: optional MSAA buffer resolved into a texture."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int], samples: int):
        self.ctx = ctx
        self.size = size
        self.samples = samples
        self.texture = ctx.texture(size, 4)
        self.texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth = ctx.depth_renderbuffer(size)
        self.resolve_fbo = ctx.framebuffer([self.texture], self.depth)
        if samples > 0:
            self.ms_color = ctx.renderbuffer(size, 4, samples=samples)
            self.ms_depth = ctx.depth_renderbuffer(size, samples=samples)
            self.draw_fbo = ctx.framebuffer([self.ms_color], self.ms_depth)
        else:
            self.ms_color = self.ms_depth = None
            self.draw_fbo = self.resolve_fbo

    def resolve(self) -> None:
        if self.samples > 0:
            self.ctx.copy_framebuffer(self.resolve_fbo, self.draw_fbo)

    def release(self) -> None:
        for o in (self.resolve_fbo, self.texture, self.depth):
            o.release()
        if self.samples > 0:
            for o in (self.draw_fbo, self.ms_color, self.ms_depth):
                o.release()


class Renderer:
    def __init__(self, ctx: moderngl.Context, info: GLInfo):
        self.ctx = ctx
        self.info = info
        h = info.glsl_header
        self.mesh_progs = {}
        for mode in (S.MODE_COLOR, S.MODE_POSITION, S.MODE_ID, S.MODE_OVERLAY):
            vs, fs = S.mesh_program_sources(h, mode)
            self.mesh_progs[mode] = ctx.program(vertex_shader=vs, fragment_shader=fs)
        self.sprite_prog = ctx.program(vertex_shader=h + S.SPRITE_VS, fragment_shader=h + S.SPRITE_FS)
        self.lines_prog = ctx.program(vertex_shader=h + S.LINES_VS, fragment_shader=h + S.LINES_FS)

        self.mesh: Mesh | None = None
        self.vaos: dict[int, moderngl.VertexArray] = {}
        self._mesh_buffers: list[moderngl.Buffer] = []
        self.textures: dict[int, moderngl.Texture] = {}  # material index -> texture
        self.frustum_vao = None
        self.sprite_vao = None
        self.sprite_count = 0
        self.sprite_version = -1
        self.colors_buffer = ctx.buffer(reserve=16)
        self.n_colors = 1
        self._targets: dict[tuple, moderngl.Framebuffer] = {}
        self.view_target: ViewTarget | None = None

    # ------------------------------------------------------------------ resources
    def upload_mesh(self, mesh: Mesh) -> None:
        for b in self._mesh_buffers:
            b.release()
        for v in self.vaos.values():
            v.release()
        for t in self.textures.values():
            t.release()
        self.textures.clear()
        self.mesh = mesh
        vbo_pos = self.ctx.buffer(mesh.positions.astype(np.float32).tobytes())
        vbo_uv = self.ctx.buffer(mesh.uvs.astype(np.float32).tobytes())
        ibo = self.ctx.buffer(mesh.indices.astype(np.uint32).tobytes())
        self._mesh_buffers = [vbo_pos, vbo_uv, ibo]
        self.vaos = {}
        for mode, prog in self.mesh_progs.items():
            content = [(vbo_pos, "3f", "in_pos")]
            if prog.get("in_uv", None) is not None:
                content.append((vbo_uv, "2f", "in_uv"))
            self.vaos[mode] = self.ctx.vertex_array(prog, content, index_buffer=ibo, index_element_size=4)

    def upload_texture(self, material_index: int, rgb: np.ndarray) -> None:
        for _ in self.upload_texture_steps(material_index, rgb):
            pass

    def upload_texture_steps(self, material_index: int, rgb: np.ndarray, rows: int = 64):
        """Generator uploading a texture strip by strip (the app runs a few strips per frame)."""
        h, w = rgb.shape[:2]
        tex = self.ctx.texture((w, h), 3, alignment=1)
        for y in range(0, h, rows):
            n = min(rows, h - y)
            tex.write(np.ascontiguousarray(rgb[y : y + n]).tobytes(), viewport=(0, y, w, n), alignment=1)
            yield False
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        tex.anisotropy = 8.0
        old = self.textures.pop(material_index, None)
        if old is not None:
            old.release()
        self.textures[material_index] = tex
        yield True

    def set_frustums(self, cams: list[RenderCam], scale: float) -> None:
        if self.frustum_vao is not None:
            self.frustum_vao.release()
            self.frustum_vao = None
        if not cams:
            return
        segs = []
        for c in cams:
            C = c.center
            corners = []
            for u, v in [(0, 0), (c.width, 0), (c.width, c.height), (0, c.height)]:
                d = np.array([(u - c.cx) / c.fx, (v - c.cy) / c.fy, 1.0])
                corners.append(C + c.R.T @ d * scale)
            for k in range(4):
                segs += [C, corners[k], corners[k], corners[(k + 1) % 4]]
            # mark the image top edge so orientation is visible
            top = (corners[0] + corners[1]) / 2
            up = -c.R[1] * scale * 0.25
            segs += [corners[0], top + up, top + up, corners[1]]
        buf = self.ctx.buffer(np.array(segs, np.float32).tobytes())
        self.frustum_vao = self.ctx.vertex_array(self.lines_prog, [(buf, "3f", "in_pos")])

    def sync_annotations(self, store: VoxelStore, need_sprites: bool) -> None:
        """Incremental hash table upload + colour table + (optionally) sprite buffer."""
        store.table.sync_gpu(self.ctx, self.info.compute_header)
        if store.colors_dirty:
            colors = store.color_array()
            data = colors.tobytes()
            if self.colors_buffer.size < len(data):
                self.colors_buffer.release()
                self.colors_buffer = self.ctx.buffer(reserve=max(len(data), 1024))
            self.colors_buffer.write(data)
            self.n_colors = len(colors)
            store.colors_dirty = False
        if need_sprites and self.sprite_version != store.version:
            self._build_sprites(store)

    def _build_sprites(self, store: VoxelStore) -> None:
        ijk, ids = store.all_pairs()
        if self.sprite_vao is not None:
            self.sprite_vao.release()
            self.sprite_vao = None
        self.sprite_count = len(ids)
        self.sprite_version = store.version
        if not len(ids):
            return
        data = np.empty((len(ids), 4), np.float32)
        data[:, :3] = voxel_centers(ijk, store.voxel_size, store.origin)
        data[:, 3] = ids
        buf = self.ctx.buffer(data.tobytes())
        self.sprite_vao = self.ctx.vertex_array(self.sprite_prog, [(buf, "3f 1f", "in_center", "in_id")])

    # ------------------------------------------------------------------ uniforms
    def _bind_annotations(self, prog, store: VoxelStore, prefer: int, editing: int, only: int = 0, on: bool = True) -> None:
        if store.table.buffer is not None:
            store.table.buffer.bind_to_storage_buffer(0)
        self.colors_buffer.bind_to_storage_buffer(1)
        _set(prog, "u_mask", store.table.mask)
        _set(prog, "u_max_probe", int(store.table.max_probe))
        _set(prog, "u_prefer", int(prefer))
        _set(prog, "u_editing", int(editing))
        _set(prog, "u_only", int(only))
        _set(prog, "u_origin", store.origin.astype(np.float32))
        _set(prog, "u_voxel", float(store.voxel_size))
        _set(prog, "u_n_colors", int(self.n_colors))
        _set(prog, "u_annotations_on", int(on and store.table.buffer is not None))

    def _draw_mesh(self, mode: int, per_material: bool = False) -> None:
        vao = self.vaos[mode]
        if not per_material:
            vao.render(moderngl.TRIANGLES)
            return
        prog = self.mesh_progs[mode]
        for i, m in enumerate(self.mesh.materials):
            tex = self.textures.get(i)
            if tex is not None:
                tex.use(0)
            _set(prog, "u_tex", 0)
            _set(prog, "u_has_tex", int(tex is not None))
            vao.render(moderngl.TRIANGLES, vertices=m.n_faces * 3, first=m.first_face * 3)

    # ------------------------------------------------------------------ interactive view
    def ensure_view_target(self, size: tuple[int, int], samples: int) -> ViewTarget:
        size = (max(1, size[0]), max(1, size[1]))
        vt = self.view_target
        if vt is None or vt.size != size or vt.samples != samples:
            if vt is not None:
                vt.release()
            self.view_target = ViewTarget(self.ctx, size, samples)
        return self.view_target

    def render_view(self, cam: RenderCam, store: VoxelStore, s: ViewSettings) -> moderngl.Texture:
        vt = self.ensure_view_target((cam.width, cam.height), s.msaa)
        ctx = self.ctx
        vt.draw_fbo.use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        ctx.depth_func = "<"
        vt.draw_fbo.clear(*s.background, 1.0, depth=1.0)
        vp = cam.view_proj()
        if self.mesh is not None:
            prog = self.mesh_progs[S.MODE_COLOR]
            _set(prog, "u_vp", vp)
            _set(prog, "u_eye", cam.center.astype(np.float32))
            _set(prog, "u_grid", int(s.show_grid))
            self._bind_annotations(prog, store, s.prefer, s.editing, on=s.annotations_on and not s.sprites)
            self._draw_mesh(S.MODE_COLOR, per_material=True)
        if s.sprites and s.annotations_on and self.sprite_vao is not None and self.sprite_count:
            ctx.enable_only(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
            p = self.sprite_prog
            self.colors_buffer.bind_to_storage_buffer(1)
            _set(p, "u_vp", vp)
            _set(p, "u_eye", cam.center.astype(np.float32))
            _set(p, "u_voxel", float(store.voxel_size))
            _set(p, "u_focal", float(cam.fy))
            _set(p, "u_sprite_scale", float(s.sprite_scale))
            _set(p, "u_editing", int(s.editing))
            _set(p, "u_n_colors", int(self.n_colors))
            self.sprite_vao.render(moderngl.POINTS)
        if s.show_frustums and self.frustum_vao is not None:
            ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            _set(self.lines_prog, "u_vp", vp)
            _set(self.lines_prog, "u_color", (1.0, 0.8, 0.2, 0.8))
            self.frustum_vao.render(moderngl.LINES)
        vt.resolve()
        ctx.enable_only(0)
        return vt.texture

    # ------------------------------------------------------------------ offscreen passes (never MSAA)
    def _target(self, kind: str, size: tuple[int, int]) -> moderngl.Framebuffer:
        key = (kind, size)
        fbo = self._targets.get(key)
        if fbo is None:
            if len(self._targets) > 12:  # keep the cache small
                for k in list(self._targets)[:6]:
                    f = self._targets.pop(k)
                    for a in f.color_attachments:
                        a.release()
                    f.depth_attachment.release()
                    f.release()
            if kind == "pos":
                color = self.ctx.texture(size, 4, dtype="f4")
            elif kind == "id":
                color = self.ctx.texture(size, 2, dtype="f4")
            else:
                color = self.ctx.texture(size, 4)
            color.filter = (moderngl.NEAREST, moderngl.NEAREST)
            depth = self.ctx.depth_renderbuffer(size)
            fbo = self.ctx.framebuffer([color], depth)
            self._targets[key] = fbo
        return fbo

    def _check_size(self, cam: RenderCam) -> None:
        m = self.info.max_texture_size
        if cam.width > m or cam.height > m:
            raise ValueError(f"offscreen pass {cam.width}x{cam.height} exceeds GL_MAX_TEXTURE_SIZE {m}")

    def position_map(self, cam: RenderCam) -> np.ndarray:
        """(H, W, 4) float32: world xyz and validity (1/0) of the visible surface per pixel."""
        self._check_size(cam)
        fbo = self._target("pos", (cam.width, cam.height))
        fbo.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if self.mesh is not None:
            prog = self.mesh_progs[S.MODE_POSITION]
            _set(prog, "u_vp", cam.view_proj())
            self._draw_mesh(S.MODE_POSITION)
        data = fbo.read(components=4, dtype="f4")
        self.ctx.enable_only(0)
        return np.frombuffer(data, np.float32).reshape(cam.height, cam.width, 4)

    def id_map(self, cam: RenderCam, store: VoxelStore, prefer: int = 0, editing: int = 0, only: int = 0) -> np.ndarray:
        """(H, W, 2) float32: (annotation id, number of annotations at that voxel), depth tested."""
        self._check_size(cam)
        fbo = self._target("id", (cam.width, cam.height))
        fbo.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if self.mesh is not None:
            prog = self.mesh_progs[S.MODE_ID]
            _set(prog, "u_vp", cam.view_proj())
            self._bind_annotations(prog, store, prefer, editing, only=only)
            self._draw_mesh(S.MODE_ID)
        data = fbo.read(components=2, dtype="f4")
        self.ctx.enable_only(0)
        return np.frombuffer(data, np.float32).reshape(cam.height, cam.width, 2)

    def render_overlay(self, cam: RenderCam, store: VoxelStore, prefer: int, editing: int, texture: moderngl.Texture | None) -> moderngl.Texture:
        """Annotation colours seen from `cam` into an RGBA8 texture (reused when the size matches)."""
        size = (cam.width, cam.height)
        if texture is None or texture.size != size:
            if texture is not None:
                texture.release()
            texture = self.ctx.texture(size, 4)
            texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        depth = self.ctx.depth_renderbuffer(size)
        fbo = self.ctx.framebuffer([texture], depth)
        fbo.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if self.mesh is not None:
            prog = self.mesh_progs[S.MODE_OVERLAY]
            _set(prog, "u_vp", cam.view_proj())
            self._bind_annotations(prog, store, prefer, editing)
            self._draw_mesh(S.MODE_OVERLAY)
        fbo.release()
        depth.release()
        self.ctx.enable_only(0)
        return texture

    def request_surface_point(self, cam: RenderCam, u: float, v: float, radius: int = 2) -> tuple:
        """Start an asynchronous surface-point query (position pass read into a pixel buffer).

        A direct read stalls until the GPU has finished all queued work (~40 ms on WSLg); reading the
        pixel buffer one frame later does not. Pass the returned handle to resolve_surface_point.
        """
        size = 2 * radius + 1
        sub = cam.region(np.floor(u) - radius, np.floor(v) - radius, size, size)
        fbo = self._target("pos", (size, size))
        fbo.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if self.mesh is not None:
            prog = self.mesh_progs[S.MODE_POSITION]
            _set(prog, "u_vp", sub.view_proj())
            self._draw_mesh(S.MODE_POSITION)
        pbo = self.ctx.buffer(reserve=size * size * 16)
        fbo.read_into(pbo, components=4, dtype="f4")
        self.ctx.enable_only(0)
        return pbo, size, radius

    @staticmethod
    def resolve_surface_point(handle: tuple) -> np.ndarray | None:
        pbo, size, radius = handle
        pm = np.frombuffer(pbo.read(), np.float32).reshape(size, size, 4)
        pbo.release()
        return Renderer._centre_point(pm, radius)

    @staticmethod
    def _centre_point(pm: np.ndarray, radius: int) -> np.ndarray | None:
        valid = pm[..., 3] > 0.5
        if not valid.any():
            return None
        if valid[radius, radius]:
            return pm[radius, radius, :3].astype(np.float64)
        return pm[valid][:, :3].mean(0).astype(np.float64)

    def surface_point(self, cam: RenderCam, u: float, v: float, radius: int = 2) -> np.ndarray | None:
        """World point of the surface near pixel (u, v) (small position-map pass), or None."""
        size = 2 * radius + 1
        sub = cam.region(np.floor(u) - radius, np.floor(v) - radius, size, size)
        return self._centre_point(self.position_map(sub), radius)
