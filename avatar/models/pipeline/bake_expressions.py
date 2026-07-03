"""Stage B: bake VRM expression shape keys onto basemesh + follower assets, clean helpers, green eyes."""
import os
WORK = os.environ.get("KALDERA_AVATAR_WORK", "/tmp/kaldera-avatar-work")
os.makedirs(WORK, exist_ok=True)

import bpy, sys, traceback
import numpy as np

SCRATCH = WORK + ""
IN_BLEND = SCRATCH + "/kaldera_stageA.blend"
OUT_BLEND = SCRATCH + "/kaldera_stageB.blend"

# Weights are what the expression looks like at FULL blend (weight 1.0) — the
# renderer holds `happy` near 1.0 whenever joy/affection run high, so tune for
# "pleasant at maximum", not "maximum smile". (v1 baked mouthSmile .9 / cheekSquint
# .5 and read as an uncanny grin whenever she was genuinely happy.)
PRESETS = {
    "happy":     {"mouthSmileLeft": .5, "mouthSmileRight": .5, "cheekSquintLeft": .28, "cheekSquintRight": .28,
                  "eyeSquintLeft": .18, "eyeSquintRight": .18, "browInnerUp": .05},
    "angry":     {"browDownLeft": .95, "browDownRight": .95, "eyeSquintLeft": .45, "eyeSquintRight": .45,
                  "noseSneerLeft": .35, "noseSneerRight": .35, "mouthFrownLeft": .5, "mouthFrownRight": .5,
                  "mouthPressLeft": .35, "mouthPressRight": .35},
    "sad":       {"browInnerUp": .8, "mouthFrownLeft": .75, "mouthFrownRight": .75, "mouthShrugLower": .35,
                  "eyeSquintLeft": .15, "eyeSquintRight": .15},
    "relaxed":   {"mouthSmileLeft": .28, "mouthSmileRight": .28, "eyeSquintLeft": .2, "eyeSquintRight": .2},
    "surprised": {"browInnerUp": .85, "browOuterUpLeft": .85, "browOuterUpRight": .85, "eyeWideLeft": .9,
                  "eyeWideRight": .9, "jawOpen": .3, "mouthFunnel": .25},
    "aa":        {"jawOpen": .65},
    "blink":     {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
}

def vert_array(obj):
    n = len(obj.data.vertices)
    a = np.empty(n * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", a)
    return a

def key_array(key, n):
    a = np.empty(n * 3, dtype=np.float64)
    key.data.foreach_get("co", a)
    return a

try:
    bpy.ops.wm.open_mainfile(filepath=IN_BLEND)

    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.facesservice import FaceService  # may not exist; fallback below
except Exception:
    pass

try:
    try:
        from bl_ext.blender_org.mpfb.services.faceservice import FaceService
    except Exception:
        FaceService = None
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService
    from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
    from bl_ext.blender_org.mpfb.services.locationservice import LocationService
    from bl_ext.blender_org.mpfb.entities.material.makeskinmaterial import MakeSkinMaterial

    basemesh = bpy.data.objects["Human"]

    # remove leftover default objects
    for name in ("Cube", "Camera", "Light", "PreviewCam", "Key", "Fill"):
        o = bpy.data.objects.get(name)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    FOLLOWERS = ["Human.eyebrow010", "Human.eyelashes02", "Human.teeth_base", "Human.tongue01"]
    followers = [bpy.data.objects[n] for n in FOLLOWERS]

    # ---- 1. load every needed face unit target at weight 1 (creates "!ex-" shape keys) ----
    units = sorted({u for p in PRESETS.values() for u in p})
    for u in units:
        FaceService.set_expression(basemesh, {u: 1.0})
    keyblocks = basemesh.data.shape_keys.key_blocks
    exname = {u: TargetService.expression_name_to_shapekey_name(u) for u in units}
    for u in units:
        assert exname[u] in keyblocks, "missing key " + exname[u]
        keyblocks[exname[u]].value = 0.0

    n_bm = len(basemesh.data.vertices)
    basis_key = basemesh.data.shape_keys.reference_key
    basis = key_array(basis_key, n_bm)

    # neutral mix = basis + sum(value_i * delta_i) over all non-!ex, non-basis keys
    neutral = basis.copy()
    for kb in keyblocks:
        if kb == basis_key or kb.name.startswith("!ex-"):
            continue
        if abs(kb.value) > 1e-6:
            neutral += kb.value * (key_array(kb, n_bm) - basis)

    unit_delta = {u: key_array(keyblocks[exname[u]], n_bm) - basis for u in units}

    vrm_abs = {}
    for pname, comp in PRESETS.items():
        d = neutral.copy()
        for u, w in comp.items():
            d += w * unit_delta[u]
        vrm_abs[pname] = d

    # ---- 2. capture follower refits per preset (before touching basemesh keys/verts) ----
    follower_neutral = {}
    HumanService.refit(basemesh)
    for f in followers:
        follower_neutral[f.name] = vert_array(f)

    follower_abs = {f.name: {} for f in followers}
    for pname, comp in PRESETS.items():
        for u in units:
            keyblocks[exname[u]].value = float(comp.get(u, 0.0))
        HumanService.refit(basemesh)
        for f in followers:
            follower_abs[f.name][pname] = vert_array(f)
        print("captured", pname)
    for u in units:
        keyblocks[exname[u]].value = 0.0
    HumanService.refit(basemesh)
    for f in followers:
        drift = np.abs(vert_array(f) - follower_neutral[f.name]).max()
        print("neutral restore drift", f.name, drift)

    # ---- 3. rebuild basemesh shape keys: clean basis + 7 vrm keys only ----
    bpy.context.view_layer.objects.active = basemesh
    for kb in list(keyblocks)[::-1]:
        basemesh.shape_key_remove(kb)
    basemesh.data.vertices.foreach_set("co", neutral)
    basemesh.data.update()

    nb = basemesh.shape_key_add(name="Basis", from_mix=False)
    for pname in PRESETS:
        k = basemesh.shape_key_add(name="vrm_" + pname, from_mix=False)
        k.data.foreach_set("co", vrm_abs[pname])
    basemesh.data.update()

    # ---- 4. delete masked (helper / hidden-under-clothes) vertices for real ----
    mask_keep = None
    for mod in list(basemesh.modifiers):
        if mod.type == 'MASK':
            vg = basemesh.vertex_groups.get(mod.vertex_group)
            if vg is None:
                basemesh.modifiers.remove(mod)
                continue
            in_group = np.zeros(n_bm, dtype=bool)
            for v in basemesh.data.vertices:
                for g in v.groups:
                    if g.group == vg.index and g.weight > 0:
                        in_group[v.index] = True
                        break
            keep = ~in_group if mod.invert_vertex_group else in_group
            mask_keep = keep if mask_keep is None else (mask_keep & keep)
            basemesh.modifiers.remove(mod)
    if mask_keep is not None:
        delete_idx = [i for i in range(n_bm) if not mask_keep[i]]
        print("deleting", len(delete_idx), "masked verts of", n_bm)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        for i in delete_idx:
            basemesh.data.vertices[i].select = True
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.delete(type='VERT')
        bpy.ops.object.mode_set(mode='OBJECT')

    # ---- 5. follower shape keys ----
    for f in followers:
        if not f.data.shape_keys:
            f.shape_key_add(name="Basis", from_mix=False)
        nf = len(f.data.vertices)
        f.data.vertices.foreach_set("co", follower_neutral[f.name])
        f.data.shape_keys.reference_key.data.foreach_set("co", follower_neutral[f.name])
        for pname in PRESETS:
            k = f.shape_key_add(name="vrm_" + pname, from_mix=False)
            k.data.foreach_set("co", follower_abs[f.name][pname])
        f.data.update()

    # ---- 6. green procedural-ish eyes: apply green.mhmat ----
    eyes = bpy.data.objects["Human.high-poly"]
    green = LocationService.get_user_data("eyes") + "/materials/green.mhmat"
    import os
    if os.path.exists(green):
        MaterialService.delete_all_materials(eyes)
        mat = MaterialService.create_empty_material("green_eyes", eyes)
        msm = MakeSkinMaterial()
        msm.populate_from_mhmat(green)
        msm.apply_node_tree(mat)
        print("eyes -> green")

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # ---- 7. preview renders: neutral, happy, blink, aa ----
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    top = max((basemesh.matrix_world @ v.co).z for v in basemesh.data.vertices)
    cam.location = (0, -1.1, top - 0.11)
    cam.rotation_euler = (1.5708, 0, 0)
    cam_data.lens = 70

    for nm, loc, rot, e, sz in (("K", (0.6, -1.0, top + 0.1), (1.2, 0, 0.5), 40, 1.0),
                                ("F", (-0.7, -0.9, top - 0.1), (1.35, 0, -0.6), 15, 1.5)):
        l = bpy.data.objects.new(nm, bpy.data.lights.new(nm, 'AREA'))
        l.data.energy = e; l.data.size = sz
        l.location = loc; l.rotation_euler = rot
        scene.collection.objects.link(l)

    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 48
    scene.render.resolution_x = 640
    scene.render.resolution_y = 800

    def set_all(pname, v):
        for o in [basemesh] + followers:
            kb = o.data.shape_keys.key_blocks.get("vrm_" + pname)
            if kb:
                kb.value = v

    for shot in ("neutral", "happy", "blink", "aa", "angry", "surprised"):
        for p in PRESETS:
            set_all(p, 0.0)
        if shot != "neutral":
            set_all(shot, 1.0)
        scene.render.filepath = SCRATCH + "/preview_B_" + shot + ".png"
        bpy.ops.render.render(write_still=True)
    for p in PRESETS:
        set_all(p, 0.0)
    print("DONE_OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
