"""Stage A: generate Kaldera's base character with MPFB2, save .blend, render preview."""
import os
WORK = os.environ.get("KALDERA_AVATAR_WORK", "/tmp/kaldera-avatar-work")
os.makedirs(WORK, exist_ok=True)

import bpy, sys, traceback

OUT_BLEND = WORK + "/kaldera_stageA.blend"
OUT_PREVIEW = WORK + "/preview_stageA.png"

try:
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

    human_info = {
        "phenotype": {
            "gender": 0.0,          # fully female
            "age": 0.42,            # young adult
            "muscle": 0.45,
            "weight": 0.47,
            "proportions": 0.65,    # toward idealized
            "height": 0.55,
            "cupsize": 0.5,
            "firmness": 0.5,
            "race": {"asian": 0.20, "caucasian": 0.65, "african": 0.15},
        },
        "rig": "default",
        "eyes": "high-poly/high-poly.mhclo",
        "eyebrows": "eyebrow010/eyebrow010.mhclo",
        "eyelashes": "eyelashes02/eyelashes02.mhclo",
        "teeth": "teeth_base/teeth_base.mhclo",
        "tongue": "tongue01/tongue01.mhclo",
        "hair": "toigo_blunt_bob_with_bangs/toigo_blunt_bob_with_bangs.mhclo",
        "proxy": "",
        # subtle original-face targets for a distinct character
        "targets": [
            {"target": "cheek/l-cheek-bones-incr", "value": 0.35},
            {"target": "cheek/r-cheek-bones-incr", "value": 0.35},
            {"target": "chin/chin-bones-decr", "value": 0.2},
            {"target": "eyes/l-eye-corner1-up", "value": 0.15},
            {"target": "eyes/r-eye-corner1-up", "value": 0.15},
            {"target": "mouth/mouth-scale-horiz-incr", "value": 0.15},
            {"target": "nose/nose-scale-vert-decr", "value": 0.2},
        ],
        "clothes": ["female_elegantsuit01/female_elegantsuit01.mhclo"],
        "skin_mhmat": "toigo_light_skin_with_natural_makeup/toigo_light_skin_with_natural_makeup.mhmat",
        "skin_material_type": "ENHANCED_SSS",
        "eyes_material_type": "MAKESKIN",
        "skin_material_settings": {},
        "eyes_material_settings": {},
        "expressions": [],
        "alternative_materials": {},
    }

    settings = HumanService.get_default_deserialization_settings()
    settings["subdiv_levels"] = 2

    basemesh = HumanService.deserialize_from_dict(human_info, settings)
    print("BASEMESH:", basemesh.name)

    # Smooth subdivide body suit & hair meshes before VRM bake so body silhouette has zero low-poly facets
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and ("elegantsuit" in obj.name.lower() or "hair" in obj.name.lower() or "bob" in obj.name.lower()):
            sub = obj.modifiers.new(name="SmoothSubdiv", type='SUBSURF')
            sub.levels = 2 if "elegantsuit" in obj.name.lower() else 1
            sub.render_levels = sub.levels
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=sub.name)

    # swap eye material to green (kaldera identity nod)
    # eyes material handled via alternative materials below if needed; list what we got:
    for obj in bpy.data.objects:
        print("OBJ:", obj.name, obj.type)

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # ---- preview render: head & shoulders, front ----
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    # find head height: use basemesh bound box top
    top = max((basemesh.matrix_world @ v.co).z for v in basemesh.data.vertices)
    cam.location = (0, -0.65, top - 0.12)
    cam.rotation_euler = (1.5708, 0, 0)
    cam_data.lens = 85

    key = bpy.data.objects.new("Key", bpy.data.lights.new("Key", 'AREA'))
    key.data.energy = 40; key.data.size = 1.0
    key.location = (0.6, -1.0, top + 0.1); key.rotation_euler = (1.2, 0, 0.5)
    scene.collection.objects.link(key)
    fill = bpy.data.objects.new("Fill", bpy.data.lights.new("Fill", 'AREA'))
    fill.data.energy = 15; fill.data.size = 1.5
    fill.location = (-0.7, -0.9, top - 0.1); fill.rotation_euler = (1.35, 0, -0.6)
    scene.collection.objects.link(fill)

    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 64
    scene.render.resolution_x = 768
    scene.render.resolution_y = 960
    scene.render.filepath = OUT_PREVIEW
    bpy.ops.render.render(write_still=True)
    print("DONE_OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
