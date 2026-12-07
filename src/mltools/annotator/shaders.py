"""GLSL sources. Every shader is prefixed with GLInfo.glsl_header (#version + optional SSBO extension)."""

MODE_COLOR = 0  # textured mesh + annotation tint (+ voxel grid)
MODE_POSITION = 1  # RGBA32F: world position, alpha = 1 where valid
MODE_ID = 2  # RG32F: (annotation id with priority, number of annotations at the voxel)
MODE_OVERLAY = 3  # RGBA8: annotation colour only, transparent elsewhere (image panel)

MESH_VS = """
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
uniform mat4 u_vp;
out vec3 v_world;
out vec2 v_uv;
void main() {
    v_world = in_pos;
    v_uv = in_uv;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

# Hash table lookup; must match voxels.hash_voxels / VoxelHashTable.lookup.
LOOKUP_GLSL = """
layout(std430, binding = 0) readonly buffer VoxelTable { ivec4 entries[]; };
layout(std430, binding = 1) readonly buffer AnnColors { vec4 colors[]; };
uniform uint u_mask;
uniform int u_max_probe;
uniform int u_prefer;     // selected / edited annotation (0 = none)
uniform int u_editing;    // annotation being edited (0 = not in annotation mode)
uniform int u_only;       // > 0: consider only this annotation (exclusive ID passes)
uniform vec3 u_origin;
uniform float u_voxel;
uniform int u_n_colors;

uint hash3(ivec3 v) {
    uvec3 u = uvec3(v);
    uint h = (u.x * 0x8DA6B343u) ^ (u.y * 0xD8163841u) ^ (u.z * 0xCB1AB31Fu);
    h ^= h >> 16; h *= 0x85EBCA6Bu;
    h ^= h >> 13; h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

ivec3 voxel_of(vec3 p) { return ivec3(floor((p - u_origin) / u_voxel)); }

int lookup(ivec3 v, int prefer, out int count) {
    uint h = hash3(v);
    int found = 0;
    count = 0;
    for (int i = 0; i < u_max_probe; ++i) {
        ivec4 e = entries[(h + uint(i)) & u_mask];
        if (e.w == 0) break;
        if (e.w > 0 && e.xyz == v) {
            if (u_only > 0 && e.w != u_only) continue;
            count += 1;
            if ((found != prefer || prefer == 0) && (found == 0 || e.w == prefer)) found = e.w;
        }
    }
    return found;
}

vec4 annotation_rgba(int id) {
    if (id <= 0 || id >= u_n_colors) return vec4(0.0);
    if (u_editing > 0 && id != u_editing) return vec4(0.62, 0.62, 0.62, 0.40);
    return vec4(colors[id].rgb, 0.5);
}
"""

MESH_FS = """
in vec3 v_world;
in vec2 v_uv;
uniform int u_annotations_on;
#if MODE == 0
uniform sampler2D u_tex;
uniform int u_has_tex;
uniform int u_grid;
uniform vec3 u_eye;
out vec4 frag;
#elif MODE == 1
out vec4 frag;
#elif MODE == 2
out vec2 frag;
#else
out vec4 frag;
#endif

void main() {
#if MODE == 1
    frag = vec4(v_world, 1.0);
#else
    int count = 0;
    int id = 0;
    if (u_annotations_on != 0) id = lookup(voxel_of(v_world), u_prefer, count);
  #if MODE == 2
    frag = vec2(float(id), float(count));
  #elif MODE == 3
    vec4 a = annotation_rgba(id);
    frag = vec4(a.rgb, a.a > 0.0 ? 0.55 : 0.0);
  #else
    vec3 base;
    if (u_has_tex != 0) {
        base = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y)).rgb;
    } else {
        vec3 n = normalize(cross(dFdx(v_world), dFdy(v_world)));
        float l = abs(dot(n, normalize(u_eye - v_world)));
        base = vec3(0.35 + 0.55 * l);
    }
    if (u_grid != 0) {
        vec3 g = (v_world - u_origin) / u_voxel;
        vec3 fw = max(fwidth(g), vec3(1e-6));
        vec3 f = fract(g);
        vec3 d = min(f, 1.0 - f) / fw;
        float line = 1.0 - clamp(min(min(d.x, d.y), d.z), 0.0, 1.0);
        base = mix(base, vec3(1.0, 1.0, 0.2), 0.6 * line);
    }
    vec4 a = annotation_rgba(id);
    frag = vec4(mix(base, a.rgb, a.a), 1.0);
  #endif
#endif
}
"""

SPRITE_VS = """
layout(location = 0) in vec3 in_center;
layout(location = 1) in float in_id;
uniform mat4 u_vp;
uniform vec3 u_eye;
uniform float u_voxel;
uniform float u_focal;
uniform float u_sprite_scale;  // sprite diameter in voxel sizes
uniform int u_editing;
layout(std430, binding = 1) readonly buffer AnnColors { vec4 colors[]; };
uniform int u_n_colors;
out vec4 v_color;
void main() {
    vec3 to_eye = normalize(u_eye - in_center);
    vec3 p = in_center + to_eye * (0.9 * u_voxel);  // keep the sprite in front of the surface
    gl_Position = u_vp * vec4(p, 1.0);
    gl_PointSize = max(1.0, u_sprite_scale * u_voxel * u_focal / max(gl_Position.w, 1e-6));
    int id = int(in_id + 0.5);
    vec4 c = (id > 0 && id < u_n_colors) ? vec4(colors[id].rgb, 1.0) : vec4(1.0);
    if (u_editing > 0 && id != u_editing) c = vec4(0.62, 0.62, 0.62, 1.0);
    v_color = c;
}
"""

SPRITE_FS = """
in vec4 v_color;
out vec4 frag;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    if (dot(d, d) > 1.0) discard;
    frag = vec4(v_color.rgb, 1.0);
}
"""

LINES_VS = """
layout(location = 0) in vec3 in_pos;
uniform mat4 u_vp;
void main() { gl_Position = u_vp * vec4(in_pos, 1.0); }
"""

LINES_FS = """
uniform vec4 u_color;
out vec4 frag;
void main() { frag = u_color; }
"""


def mesh_program_sources(header: str, mode: int) -> tuple[str, str]:
    vs = header + MESH_VS
    lookup = LOOKUP_GLSL if mode != MODE_POSITION else ""
    fs = header + f"#define MODE {mode}\n" + lookup + MESH_FS
    return vs, fs
