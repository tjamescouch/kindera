"""Stage C: configure VRM1 (humanoid, expressions, lookAt, meta) and export kaldera.vrm."""
import os
WORK = os.environ.get("KALDERA_AVATAR_WORK", "/tmp/kaldera-avatar-work")
os.makedirs(WORK, exist_ok=True)

import bpy, sys, traceback

SCRATCH = WORK + ""
OUT_VRM = SCRATCH + "/kaldera.vrm"

BONE_MAP = {
    "hips": "root", "spine": "spine05", "chest": "spine03", "upper_chest": "spine01",
    "neck": "neck01", "head": "head", "left_eye": "eye.L", "right_eye": "eye.R",
    "left_shoulder": "clavicle.L", "left_upper_arm": "upperarm01.L",
    "left_lower_arm": "lowerarm01.L", "left_hand": "wrist.L",
    "right_shoulder": "clavicle.R", "right_upper_arm": "upperarm01.R",
    "right_lower_arm": "lowerarm01.R", "right_hand": "wrist.R",
    "left_upper_leg": "upperleg01.L", "left_lower_leg": "lowerleg01.L", "left_foot": "foot.L",
    "left_toes": "toe3-1.L",
    "right_upper_leg": "upperleg01.R", "right_lower_leg": "lowerleg01.R", "right_foot": "foot.R",
    "right_toes": "toe3-1.R",
    "left_thumb_metacarpal": "finger1-1.L", "left_thumb_proximal": "finger1-2.L", "left_thumb_distal": "finger1-3.L",
    "left_index_proximal": "finger2-1.L", "left_index_intermediate": "finger2-2.L", "left_index_distal": "finger2-3.L",
    "left_middle_proximal": "finger3-1.L", "left_middle_intermediate": "finger3-2.L", "left_middle_distal": "finger3-3.L",
    "left_ring_proximal": "finger4-1.L", "left_ring_intermediate": "finger4-2.L", "left_ring_distal": "finger4-3.L",
    "left_little_proximal": "finger5-1.L", "left_little_intermediate": "finger5-2.L", "left_little_distal": "finger5-3.L",
    "right_thumb_metacarpal": "finger1-1.R", "right_thumb_proximal": "finger1-2.R", "right_thumb_distal": "finger1-3.R",
    "right_index_proximal": "finger2-1.R", "right_index_intermediate": "finger2-2.R", "right_index_distal": "finger2-3.R",
    "right_middle_proximal": "finger3-1.R", "right_middle_intermediate": "finger3-2.R", "right_middle_distal": "finger3-3.R",
    "right_ring_proximal": "finger4-1.R", "right_ring_intermediate": "finger4-2.R", "right_ring_distal": "finger4-3.R",
    "right_little_proximal": "finger5-1.R", "right_little_intermediate": "finger5-2.R", "right_little_distal": "finger5-3.R",
}

PRESETS = ["happy", "angry", "sad", "relaxed", "surprised", "aa", "blink"]

try:
    bpy.ops.wm.open_mainfile(filepath=SCRATCH + "/kaldera_stageB.blend")
    rig = bpy.data.objects["Human.rig"]

    ext = rig.data.vrm_addon_extension
    ext.spec_version = "1.0"

    # ---- humanoid ----
    hb = ext.vrm1.humanoid.human_bones
    missing = []
    for vrm_name, bone_name in BONE_MAP.items():
        if bone_name not in rig.data.bones:
            missing.append(bone_name)
            continue
        getattr(hb, vrm_name).node.bone_name = bone_name
    print("MISSING_BONES:", missing)

    # ---- expressions ----
    meshes_with_keys = [o for o in bpy.data.objects if o.type == 'MESH'
                        and o.data.shape_keys and o.data.shape_keys.key_blocks.get("vrm_happy")]
    print("EXPR_MESHES:", [o.name for o in meshes_with_keys])
    for p in PRESETS:
        expr = getattr(ext.vrm1.expressions.preset, p)
        for o in meshes_with_keys:
            if not o.data.shape_keys.key_blocks.get("vrm_" + p):
                continue
            bind = expr.morph_target_binds.add()
            bind.node.mesh_object_name = o.name
            bind.index = "vrm_" + p
            bind.weight = 1.0

    # ---- lookAt ----
    la = ext.vrm1.look_at
    la.type = "bone"
    for rm_name in ("range_map_horizontal_inner", "range_map_horizontal_outer",
                    "range_map_vertical_up", "range_map_vertical_down"):
        rm = getattr(la, rm_name)
        rm.input_max_value = 90.0
        rm.output_scale = 10.0

    # ---- meta ----
    meta = ext.vrm1.meta
    meta.vrm_name = "Kaldera"
    meta.version = "1.0.0"
    author = meta.authors.add()
    author.value = "James Couch"
    meta.copyright_information = "(c) 2026 James Couch. Released under the MIT license. Generated with MPFB2/MakeHuman from CC0 assets."
    meta.other_license_url = "https://opensource.org/license/mit"
    try:
        meta.avatar_permission = "everyone"
        meta.commercial_usage = "corporation"
        meta.credit_notation = "unnecessary"
        meta.modification = "allowModificationRedistribution"
        meta.allow_redistribution = True
        meta.allow_excessively_violent_usage = True
        meta.allow_excessively_sexual_usage = False
        meta.allow_political_or_religious_usage = True
        meta.allow_antisocial_or_hate_usage = False
    except Exception as e:
        print("META_ENUM_WARN:", e)

    # ---- normals: clear any custom split normals damaged by the vert deletion ----
    for o in bpy.data.objects:
        if o.type == 'MESH':
            bpy.context.view_layer.objects.active = o
            try:
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
            except Exception as e:
                print("normals clear skip", o.name, e)
            for poly in o.data.polygons:
                poly.use_smooth = True
    print("NORMALS_CLEARED")

    # ---- material alpha modes ----
    # MPFB marks everything BLEND; exported that way, three.js transparency
    # sorting makes the blended hair occlude the blended face. Solids must be
    # OPAQUE; only hair/brows/lashes genuinely need alpha.
    OPAQUE = ("Human.body", "green_eyes", "Human.teeth_base", "Human.tongue01",
              "Human.female_elegantsuit01")
    for mname in OPAQUE:
        m = bpy.data.materials.get(mname)
        if m:
            m.blend_method = 'OPAQUE'
            m.use_backface_culling = True
    print("ALPHA_FIXED:", [m for m in OPAQUE if bpy.data.materials.get(m)])

    bpy.ops.wm.save_as_mainfile(filepath=SCRATCH + "/kaldera_stageC.blend")

    # ---- export ----
    bpy.ops.object.select_all(action='SELECT')
    res = bpy.ops.export_scene.vrm(filepath=OUT_VRM, armature_object_name=rig.name,
                                   export_invisibles=False, export_only_selections=False,
                                   enable_advanced_preferences=True, export_try_sparse_sk=False,
                                   ignore_warning=True)
    print("EXPORT_RESULT:", res)
    import os
    print("VRM_SIZE:", os.path.getsize(OUT_VRM))
    print("DONE_OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
