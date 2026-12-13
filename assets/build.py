"""Generate the editable AX-01 and bake the same geometry for the Qt application.
Run with Blender in background mode. Coordinates are metres, +X forward, +Y left.
"""

import bpy, math, numpy as np
from mathutils import Vector
from pathlib import Path
from math import sin, cos, pi

here = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
palette = [
    ("Papaya", "ff5523", 0.26, 0.26),
    ("Graphite", "1d2635", 0.28, 0.48),
    ("Rubber", "262831", 0.59, 0),
    ("Alloy", "8392a3", 0.22, 0.78),
    ("Ivory", "f5f5ed", 0.24, 0.18),
    ("Visor", "165572", 0.11, 0.75),
    ("Red", "ff2a25", 0.25, 0.15),
    ("Yellow", "ffd849", 0.32, 0.12),
    ("Inlet", "070a10", 0.6, 0.0),
    ("Spark", "ffad32", 0.22, 0.28),
]
materials = []
for name, h, r, m in palette:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    col = tuple((v / 255.0) ** 2.2 for v in bytes.fromhex(h)) + (1.0,)
    mat.diffuse_color = col
    node = mat.node_tree.nodes.get("Principled BSDF")
    for k, v in [("Base Color", col), ("Roughness", r), ("Metallic", m)]:
        node.inputs[k].default_value = v
    materials.append(mat)
objects = []


def add(name, verts, faces, color, motion=0, smooth=False, bevel=0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    mesh.materials.append(materials[color])
    ob["motion"] = motion
    if smooth:
        for f in mesh.polygons:
            f.use_smooth = True
    if bevel:
        mod = ob.modifiers.new("Edge radius", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    objects.append(ob)
    return ob


def rings(name, rows, color, motion=0, smooth=True, bevel=0):
    n = len(rows[0])
    v = sum(rows, [])
    f = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(rows) - 1)
        for j in range(n)
    ]
    if name not in ("Rim lip", "Compound band"):
        f += [tuple(reversed(range(n))), tuple(range(len(v) - n, len(v)))]
    return add(name, v, f, color, motion, smooth, bevel)


def box(name, pos, dims, color, bevel=0.003, motion=0):
    x, y, z = pos
    a, b, c = [i * 0.5 for i in dims]
    rings(
        name,
        [
            [
                (x + s * a, y + t * b, z + u * c)
                for t, u in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            for s in [-1, 1]
        ],
        color,
        motion,
        False,
        bevel,
    )


def loft(name, sections, color, p=0.68, n=20):
    def powr(t):
        return math.copysign(abs(t) ** p, t)

    rows = []
    for x, y, z, b, h in sections:
        rows.append(
            [
                (x, y + b * powr(cos(a)), z + h * powr(sin(a)))
                for a in [j * 2 * pi / n for j in range(n)]
            ]
        )
    return rings(name, rows, color)


def pipe(name, a, b, r, color, n=10):
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    u = d.orthogonal().normalized() * r
    v = d.cross(u)
    rings(
        name,
        [
            [tuple(k + cos(t) * u + sin(t) * v) for t in np.arange(n) * 2 * pi / n]
            for k in (a, b)
        ],
        color,
    )


def ball(name, x, y, z, a, b, c, color):
    loft(
        name,
        [
            (x + a * sin(t), y, z, b * cos(t), c * cos(t))
            for t in np.linspace(-1.56, 1.56, 15)
        ],
        color,
        1,
    )


# Floor and longitudinal body sections, from gearbox to nose.
loft(
    "Venturi floor",
    [
        (-2.08, 0, 0.17, 0.42, 0.025),
        (-1.42, 0, 0.085, 0.47, 0.036),
        (-1.16, 0, 0.072, 0.74, 0.03),
        (0.62, 0, 0.072, 0.79, 0.028),
        (0.98, 0, 0.12, 0.68, 0.025),
        (1.26, 0, 0.17, 0.22, 0.024),
    ],
    1,
    0.19,
)
loft(
    "Carbon tub",
    [
        (-1.93, 0, 0.31, 0.13, 0.12),
        (-1.35, 0, 0.31, 0.23, 0.21),
        (-0.5, 0, 0.33, 0.35, 0.26),
        (0.48, 0, 0.33, 0.34, 0.26),
        (0.89, 0, 0.38, 0.285, 0.185),
        (1.18, 0, 0.395, 0.24, 0.13),
        (1.76, 0, 0.36, 0.166, 0.09),
        (2.31, 0, 0.27, 0.124, 0.073),
        (2.84, 0, 0.16, 0.084, 0.062),
        (2.91, 0, 0.158, 0.045, 0.038),
    ],
    0,
)
loft(
    "Engine spine",
    [
        (-1.86, 0, 0.45, 0.09, 0.072),
        (-1.39, 0, 0.49, 0.14, 0.154),
        (-0.8, 0, 0.55, 0.19, 0.215),
        (-0.3, 0, 0.625, 0.24, 0.303),
        (-0.16, 0, 0.645, 0.245, 0.315),
        (-0.07, 0, 0.64, 0.19, 0.285),
    ],
    0,
    0.85,
)
loft(
    "Airbox bevel",
    [
        (-0.18, 0, 0.842, 0.137, 0.11),
        (-0.045, 0, 0.843, 0.119, 0.108),
        (-0.024, 0, 0.846, 0.114, 0.097),
    ],
    1,
)
loft(
    "Air intake",
    [(-0.023, 0, 0.846, 0.093, 0.078), (-0.016, 0, 0.846, 0.094, 0.077)],
    8,
)
box("Timing camera", (-0.15, 0, 0.984), (0.062, 0.282, 0.041), 7, 0.01)
loft(
    "Cockpit surround",
    [
        (-0.16, 0, 0.553, 0.255, 0.066),
        (0.16, 0, 0.552, 0.312, 0.064),
        (0.54, 0, 0.552, 0.268, 0.04),
        (0.71, 0, 0.55, 0.163, 0.027),
    ],
    1,
)
ball("Seat", 0.24, 0, 0.588, 0.386, 0.224, 0.057, 8)
ball("Helmet", 0.103, 0, 0.698, 0.151, 0.126, 0.151, 4)
ball("Helmet crown", 0.101, 0, 0.782, 0.128, 0.109, 0.077, 7)
ball("Visor", 0.184, 0, 0.719, 0.092, 0.119, 0.067, 5)
pipe("Halo pillar", (0.635, 0, 0.57), (0.50, 0, 0.812), 0.022, 1)
pipe("Exhaust", (-1.74, 0, 0.493), (-2.015, 0, 0.493), 0.076, 3, 22)
pipe("Exhaust bore", (-2.016, 0, 0.493), (-2.019, 0, 0.493), 0.064, 8, 22)
for side in (-1, 1):

    def pair(x, y, z):
        return (x, y * side, z)

    halo = [
        pair(0.5 * cos(t), 0.27 * sin(t), 0.816 - 0.046 * sin(t) ** 2)
        for t in np.linspace(0, pi / 2, 11)
    ] + [pair(-0.154, 0.26, 0.649)]
    for a, b in zip(halo, halo[1:]):
        pipe("Halo", a, b, 0.025, 1)
    loft(
        "Undercut sidepod",
        [
            (x, side * y, z, w, h)
            for x, y, z, w, h in [
                (-1.46, 0.266, 0.207, 0.064, 0.066),
                (-1.16, 0.345, 0.223, 0.155, 0.093),
                (-0.8, 0.422, 0.276, 0.21, 0.138),
                (-0.34, 0.478, 0.34, 0.237, 0.178),
                (0.11, 0.51, 0.38, 0.234, 0.174),
                (0.4, 0.515, 0.394, 0.225, 0.15),
                (0.545, 0.50, 0.405, 0.196, 0.112),
                (0.57, 0.49, 0.418, 0.178, 0.087),
            ]
        ],
        0,
        0.61,
    )
    loft(
        "Intake throat",
        [
            (0.565, 0.49 * side, 0.421, 0.173, 0.072),
            (0.585, 0.49 * side, 0.421, 0.171, 0.071),
        ],
        8,
        0.55,
    )
    loft(
        "Shoulder flash",
        [
            (x, y * side, z, w, h)
            for x, y, z, w, h in [
                (-1.22, 0.47, 0.187, 0.02, 0.011),
                (-0.8, 0.627, 0.248, 0.022, 0.031),
                (-0.34, 0.704, 0.315, 0.025, 0.045),
                (0.11, 0.736, 0.37, 0.016, 0.054),
                (0.46, 0.722, 0.409, 0.012, 0.017),
            ]
        ],
        1,
        0.55,
    )
    for i in range(7):
        x = -0.05 - 0.061 * i
        box(
            "Cooling louvre",
            pair(x, 0.441, 0.548 - 0.008 * i),
            (0.024, 0.165, 0.012),
            1,
            0.004,
        )
    pipe("Mirror support", (0.62, 0.27 * side, 0.5), pair(0.56, 0.55, 0.607), 0.012, 1)
    ball("Mirror", 0.555, 0.55 * side, 0.611, 0.055, 0.095, 0.044, 0)
    box("Mirror glass", pair(0.507, 0.55, 0.613), (0.006, 0.13, 0.052), 3)
    for j in range(3):
        y = 0.32 + j * 0.165
        box("Floor fence", pair(0.777, y, 0.138), (0.331, 0.013, 0.117), 1)
    for x in [-1.62, 1.93]:
        front = x > 0
        width = 0.36 if front else 0.45
        center = side * (0.983 - width / 2)
        motion = (1 if front else 3) + (side == 1)

        def lathe(name, profile, color):
            rows = [
                [
                    (x + r * cos(t), center + side * y, 0.36 + r * sin(t))
                    for t in np.arange(48) * 2 * pi / 48
                ]
                for y, r in profile
            ]
            if side > 0:
                rows.reverse()
            rings(name, rows, color, motion)

        w = width / 2
        lathe(
            "Front slick" if front else "Rear slick",
            [
                (-w, 0.22),
                (-w, 0.298),
                (-w + 0.006, 0.333),
                (-w + 0.018, 0.351),
                (-w + 0.036, 0.359),
                (0, 0.36),
                (w - 0.036, 0.359),
                (w - 0.018, 0.351),
                (w - 0.006, 0.333),
                (w, 0.298),
                (w, 0.22),
            ],
            2,
        )
        lathe(
            "Wheel cover",
            [
                (w - 0.008, 0.228),
                (w + 0.002, 0.227),
                (w + 0.003, 0.197),
                (w + 0.003, 0.068),
                (w + 0.007, 0.066),
            ],
            1,
        )
        lathe(
            "Rim lip",
            [
                (w + 0.001, 0.225),
                (w + 0.003, 0.23),
                (w + 0.004, 0.237),
                (w + 0.001, 0.238),
            ],
            3,
        )
        lathe("Center lock", [(w, 0.05), (w + 0.012, 0.045), (w + 0.014, 0.034)], 3)
        lathe("Wheel nut", [(w + 0.014, 0.027), (w + 0.017, 0.024)], 0)
        lathe(
            "Compound band",
            [
                (w + 0.001, 0.309),
                (w + 0.002, 0.308),
                (w + 0.002, 0.294),
                (w + 0.001, 0.293),
            ],
            7,
        )
        for j in range(8):
            t = j * pi / 4
            add(
                "Rim accents",
                [
                    (
                        x + r * cos(t + u),
                        center + side * (w + 0.005),
                        0.36 + r * sin(t + u),
                    )
                    for r, u in [
                        (0.081, 0.03),
                        (0.199, 0.24),
                        (0.193, 0.32),
                        (0.088, 0.14),
                    ]
                ],
                [(0, 1, 2, 3)],
                3,
                motion,
            )
        for z in [0.222, 0.438]:
            for offset in [-0.39, 0.39]:
                pipe(
                    "Wishbone",
                    pair(x + offset, 0.145, z + 0.02),
                    pair(x, abs(center) - 0.128, z),
                    0.019,
                    1,
                )
        pipe(
            "Pushrod",
            pair(x - 0.22, 0.117, 0.51),
            pair(x, abs(center) - 0.1, 0.182),
            0.016,
            3,
        )
    # Rear pylons, diffuser and wing end sections.
    pipe("Rear support", pair(-1.65, 0.109, 0.341), pair(-2.01, 0.109, 0.771), 0.025, 1)
    for j in range(3):
        box(
            "Diffuser strake",
            pair(-1.84, 0.09 + 0.135 * j, 0.119),
            (0.524, 0.014, 0.134),
            1,
        )
    box("Tail lamp", pair(-2.198, 0.556, 0.72), (0.024, 0.024, 0.135), 6)
    box("Front wing endplate", pair(2.639, 0.989, 0.16), (0.56, 0.021, 0.209), 0, 0.008)
    box("Front wing tip", pair(2.639, 0.990, 0.063), (0.58, 0.02, 0.031), 1)
box("Rain light", (-2.102, 0, 0.284), (0.044, 0.111, 0.161), 6)
for i in range(4):
    z = 0.103 + 0.041 * i
    x = 2.87 - 0.131 * i
    rows = []
    for y in np.linspace(-0.98, 0.98, 25):
        taper = abs(y) ** 3
        rows.append(
            [
                (x + dx - 0.055 * taper, y, z + dz + 0.05 * sin(pi * y) ** 2)
                for dx, dz in [
                    (-0.084, 0.024),
                    (0.08, -0.022),
                    (0.085, -0.01),
                    (-0.085, 0.043),
                ]
            ]
        )
    rings("Front wing element", rows, 0 if i in (0, 3) else 1)
for i in range(2):
    box("Beam wing", (-1.985 - 0.12 * i, 0, 0.424 + 0.068 * i), (0.135, 1.02, 0.027), 1)
for j in range(2):
    rows = []
    for t in np.linspace(-1, 1, 37):
        z = 0.768 + 0.141 * j + (0.12 if j == 0 else 0.029) * abs(t) ** 6
        x = -1.974 - 0.166 * j + 0.048 * t * t
        rows.append(
            [
                (x + dx, t * 0.56, z + dz)
                for dx, dz in (
                    [(-0.067, 0.089), (0.067, -0.089), (0.086, -0.078), (-0.05, 0.10)]
                    if j
                    else [
                        (-0.109, 0.05),
                        (0.098, -0.057),
                        (0.111, -0.041),
                        (-0.096, 0.074),
                    ]
                )
            ]
        )
    rings("DRS flap" if j else "Swan wing", rows, 0 if j else 1, 5 if j else 0)
for side in [-1, 1]:
    box("Rear endplate", (-2.037, side * 0.551, 0.724), (0.332, 0.026, 0.386), 1, 0.011)
    box("Wing stripe", (-2.04, side * 0.566, 0.809), (0.304, 0.006, 0.044), 0)
box("DRS actuator", (-1.946, 0, 0.901), (0.211, 0.052, 0.056), 1)
# Lettering follows the sloping face of the rear flap.
for char, offset in zip("APEX", [0.276, 0.09, -0.094, -0.275]):
    font = bpy.data.curves.new("Letter", "FONT")
    font.body = char
    font.align_x = "CENTER"
    font.align_y = "CENTER"
    font.size = 0.165
    font.extrude = 0.001
    font.resolution_u = 3
    ob = bpy.data.objects.new("Wing type", font)
    scene.collection.objects.link(ob)
    ob.location = (-2.148 + 0.048 * (offset / 0.56) ** 2, offset, 0.909)
    ob.rotation_euler = (0, 0, -pi / 2)
    ob.rotation_euler.rotate_axis("X", pi - 0.93)
    font.materials.append(materials[4])
    ob["motion"] = 5
    objects.append(ob)


# Nose number, carbon accents and small endplate insignia.
def marking(body, pos, size, angles, color):
    font = bpy.data.curves.new("Marking", "FONT")
    font.body = body
    font.align_x = "CENTER"
    font.align_y = "CENTER"
    font.size = size
    font.extrude = 0.0005
    font.resolution_u = 3
    font.shear = 0.14
    ob = bpy.data.objects.new("Marking", font)
    scene.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_euler = angles
    font.materials.append(materials[color])
    ob["motion"] = 0
    objects.append(ob)


marking("01", (1.99, 0, 0.412), 0.177, (0.19, 0, pi / 2), 1)
for side in (-1, 1):
    marking(
        "AX–01",
        (2.64, side * 0.9994, 0.171),
        0.11,
        (pi / 2, 0, pi if side == 1 else 0),
        1,
    )


# Pack indexed geometry with split normals. Coordinates are stored at 0.1 mm.
def bake(parts):
    graph = bpy.context.evaluated_depsgraph_get()
    packed = []
    indices = []
    seen = {}
    for item in parts:
        obj = item.evaluated_get(graph)
        m = obj.to_mesh()
        m.calc_loop_triangles()
        material = materials.index(item.data.materials[0])
        for face in m.loop_triangles:
            for corner in face.loops:
                loop = m.loops[corner]
                xyz = obj.matrix_world @ m.vertices[loop.vertex_index].co
                normal = obj.matrix_world.to_3x3() @ m.corner_normals[corner].vector
                vertex = (
                    tuple(round(t * 10000) for t in xyz)
                    + tuple(round(t * 127) for t in normal)
                    + (material, item["motion"])
                )
                if vertex not in seen:
                    seen[vertex] = len(packed)
                    packed.append(vertex)
                indices.append(seen[vertex])
        obj.to_mesh_clear()
    assert len(packed) < 65536
    values = np.array(packed, np.int16)
    np.savez_compressed(
        here / "ax01.npz",
        points=values[:, :3],
        normals=values[:, 3:6].astype(np.int8),
        parts=values[:, 6:].astype(np.uint8),
        faces=np.array(indices, np.uint16).reshape(-1, 3),
        colors=np.array([list(bytes.fromhex(t[1])) for t in palette], np.uint8),
    )
    print(len(parts), "objects,", len(indices) // 3, "triangles")


bake(objects)
scene.world = bpy.data.worlds.new("Hangar")
scene.world.color = (0.38, 0.42, 0.5)


def aim(ob, point):
    ob.rotation_euler = (
        (Vector(point) - ob.location).to_track_quat("-Z", "Y").to_euler()
    )


for xyz, energy, size in [
    ((1, -3, 5), 440, 5),
    ((-2, 3, 3), 580, 3),
    ((3, 3, 5), 360, 4),
    ((-5, -3, 2), 170, 3),
]:
    bpy.ops.object.light_add(type="AREA", location=xyz)
    light = bpy.context.object
    light.data.energy = energy
    light.data.shape = "RECTANGLE"
    light.data.size = size
    light.data.size_y = 1.4
    aim(light, (0, 0, 0.28))
bpy.ops.mesh.primitive_plane_add(size=200)
bpy.context.object.data.materials.append(materials[1])
bpy.ops.object.camera_add(location=(6.5, -8.4, 4.1))
cam = scene.camera = bpy.context.object
cam.data.lens = 68
aim(cam, (0.43, 0, 0.35))
scene.render.engine = "CYCLES"
scene.cycles.samples = 40
scene.cycles.use_denoising = False
scene.render.resolution_x = 1400
scene.render.resolution_y = 820
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = "//ax01.png"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(here / "AX01.blend"), compress=True)
