#!/usr/bin/env python3
"""Compile Selection Calculus (`.sel`) 3D wind-field ballistics into WebGL2 GLSL GPU shaders & Python helper.

Uses the official `sel` parser & AST (`sel.parse`, `sel.nodes`) so every scalar constant,
3D wind-vector-field function (`wx`, `wy`, `wz`), coupled 6-state recurrence (`px..vz`),
initial velocity map (`vx[0]..vz[0]`), and `@[u: [3]]` `argmin` objective is lowered directly
from the Selection Calculus AST into `#version 300 es` WebGL2 GLSL shaders.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
KINDERA_ROOT = THIS_DIR.parent.parent
SCRATCH_ROOT = KINDERA_ROOT.parent
SEL_SRC = SCRATCH_ROOT / "sel-native" / "src"
if str(SEL_SRC) not in sys.path:
    sys.path.insert(0, str(SEL_SRC))

import sel  # noqa: E402
from sel import nodes as N  # noqa: E402


def _fmt_glsl_float(txt: str) -> str:
    val = float(txt)
    s = f"{val:.8g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _flatten_add_sub_terms(e: object, sign: int = 1) -> List[Tuple[int, object]]:
    """Flatten top-level associative `+` / `-` chains so GLSL never exceeds ANGLE's 256-node expression depth limit."""
    if isinstance(e, N.BinOp) and e.op == "+":
        return _flatten_add_sub_terms(e.left, sign) + _flatten_add_sub_terms(e.right, sign)
    if isinstance(e, N.BinOp) and e.op == "-":
        return _flatten_add_sub_terms(e.left, sign) + _flatten_add_sub_terms(e.right, -sign)
    if isinstance(e, N.Neg):
        return _flatten_add_sub_terms(e.expr, -sign)
    return [(sign, e)]


def expr_to_glsl_stmt_block(e: object, env_map: Dict[str, str]) -> str:
    terms = _flatten_add_sub_terms(e, 1)
    if len(terms) <= 4:
        s = expr_to_glsl(e, env_map).replace("terrain_seeded(", "sel_terrain_seeded(")
        return f"  return {s};"
    lines: List[str] = ["  float acc = 0.0;"]
    for sgn, term in terms:
        t_glsl = expr_to_glsl(term, env_map).replace("terrain_seeded(", "sel_terrain_seeded(")
        op = "+=" if sgn > 0 else "-="
        lines.append(f"  acc {op} {t_glsl};")
    lines.append("  return acc;")
    return "\n".join(lines)


def expr_to_glsl(e: object, env_map: Dict[str, str]) -> str:
    """Lower a `sel.nodes` expression tree to `#version 300 es` GLSL float source."""
    if isinstance(e, N.Num):
        return _fmt_glsl_float(e.text)
    if isinstance(e, N.Name):
        return env_map.get(e.id, e.id)
    if isinstance(e, N.Neg):
        return f"(-{expr_to_glsl(e.expr, env_map)})"
    if isinstance(e, N.BinOp):
        lhs = expr_to_glsl(e.left, env_map)
        rhs = expr_to_glsl(e.right, env_map)
        if e.op in ("^", "**"):
            if isinstance(e.right, N.Num) and float(e.right.text) == 2.0:
                return f"(({lhs}) * ({lhs}))"
            if isinstance(e.right, N.Num) and float(e.right.text) == 3.0:
                return f"(({lhs}) * ({lhs}) * ({lhs}))"
            return f"pow({lhs}, {rhs})"
        if e.op in ("+", "-", "*", "/"):
            return f"({lhs} {e.op} {rhs})"
        raise ValueError(f"Unsupported BinOp in GLSL lowering: {e.op}")
    if isinstance(e, N.Call):
        if not isinstance(e.fn, N.Name):
            raise ValueError(f"Expected named call, got {e.fn!r}")
        fn_name = e.fn.id
        glsl_fn = {
            "wx": "sel_wx",
            "wy": "sel_wy",
            "wz": "sel_wz",
            "terrain_seeded": "sel_terrain_seeded",
            "terrain_grad_x": "sel_terrain_grad_x",
            "terrain_grad_z": "sel_terrain_grad_z",
            "terrain": "sel_terrain",
            "water": "sel_water",
            "water_grad_x": "sel_water_grad_x",
            "water_grad_z": "sel_water_grad_z",
            "pde_c2": "sel_pde_c2",
            "pde_wave_step": "sel_pde_wave_step",
        }.get(fn_name, fn_name)
        args_s = ", ".join(expr_to_glsl(a, env_map) for a in e.args)
        return f"{glsl_fn}({args_s})"
    if isinstance(e, N.Index):
        if isinstance(e.base, N.Name) and len(e.args) == 1:
            base = e.base.id
            idx_e = e.args[0]
            if isinstance(idx_e, N.Num):
                key = f"{base}[{int(float(idx_e.text))}]"
                if key in env_map:
                    return env_map[key]
            idx_s = expr_to_glsl(idx_e, env_map)
            key2 = f"{base}[{idx_s}]"
            if key2 in env_map:
                return env_map[key2]
            if base in env_map:
                return f"{env_map[base]}[{int(float(idx_e.text))}]"
        raise ValueError(f"Unmapped Index node in GLSL lowering: {e!r}")
    raise ValueError(f"Unsupported SEL AST node in GLSL lowering: {e!r}")


def expr_to_py(e: object, env_map: Dict[str, str]) -> str:
    """Lower the exact same `sel.nodes` expression tree to pure Python math expressions."""
    if isinstance(e, N.Num):
        return str(float(e.text))
    if isinstance(e, N.Name):
        return env_map.get(e.id, e.id)
    if isinstance(e, N.Neg):
        return f"(-{expr_to_py(e.expr, env_map)})"
    if isinstance(e, N.BinOp):
        lhs = expr_to_py(e.left, env_map)
        rhs = expr_to_py(e.right, env_map)
        if e.op in ("^", "**"):
            if isinstance(e.right, N.Num) and float(e.right.text) == 2.0:
                return f"(({lhs}) * ({lhs}))"
            return f"(({lhs}) ** ({rhs}))"
        if e.op in ("+", "-", "*", "/"):
            return f"({lhs} {e.op} {rhs})"
        raise ValueError(f"Unsupported BinOp in Python lowering: {e.op}")
    if isinstance(e, N.Call):
        fn_name = e.fn.id
        py_fn = {
            "sin": "math.sin",
            "cos": "math.cos",
            "sqrt": "math.sqrt",
            "exp": "math.exp",
            "wx": "sel_wx",
            "wy": "sel_wy",
            "wz": "sel_wz",
            "terrain_seeded": "sel_terrain_seeded",
            "terrain_grad_x": "sel_terrain_grad_x",
            "terrain_grad_z": "sel_terrain_grad_z",
            "terrain": "sel_terrain",
            "water": "sel_water",
            "water_grad_x": "sel_water_grad_x",
            "water_grad_z": "sel_water_grad_z",
            "pde_c2": "sel_pde_c2",
            "pde_wave_step": "sel_pde_wave_step",
        }.get(fn_name, fn_name)
        args_s = ", ".join(expr_to_py(a, env_map) for a in e.args)
        return f"{py_fn}({args_s})"
    if isinstance(e, N.Index):
        if isinstance(e.base, N.Name) and len(e.args) == 1:
            base = e.base.id
            idx_e = e.args[0]
            if isinstance(idx_e, N.Num):
                key = f"{base}[{int(float(idx_e.text))}]"
                if key in env_map:
                    return env_map[key]
            idx_s = expr_to_py(idx_e, env_map)
            key2 = f"{base}[{idx_s}]"
            if key2 in env_map:
                return env_map[key2]
        raise ValueError(f"Unmapped Index node in Python lowering: {e!r}")
    raise ValueError(f"Unsupported SEL AST node in Python lowering: {e!r}")


def _num_node(v: float) -> N.Num:
    return N.Num(repr(float(v)))


def _is_zero_node(e: object) -> bool:
    return isinstance(e, N.Num) and float(e.text) == 0.0


def _is_one_node(e: object) -> bool:
    return isinstance(e, N.Num) and float(e.text) == 1.0


def _add_node(a: object, b: object) -> object:
    if _is_zero_node(a):
        return b
    if _is_zero_node(b):
        return a
    return N.BinOp("+", a, b)


def _sub_node(a: object, b: object) -> object:
    if _is_zero_node(b):
        return a
    if _is_zero_node(a):
        return N.Neg(b)
    return N.BinOp("-", a, b)


def _mul_node(a: object, b: object) -> object:
    if _is_zero_node(a) or _is_zero_node(b):
        return _num_node(0.0)
    if _is_one_node(a):
        return b
    if _is_one_node(b):
        return a
    return N.BinOp("*", a, b)


def _subst_ast(e: object, mapping: Dict[str, object]) -> object:
    if isinstance(e, N.Num):
        return e
    if isinstance(e, N.Name):
        return mapping.get(e.id, e)
    if isinstance(e, N.Neg):
        return N.Neg(_subst_ast(e.expr, mapping))
    if isinstance(e, N.BinOp):
        return N.BinOp(e.op, _subst_ast(e.left, mapping), _subst_ast(e.right, mapping))
    if isinstance(e, N.Call):
        return N.Call(e.fn, tuple(_subst_ast(a, mapping) for a in e.args))
    if isinstance(e, N.Binder):
        return N.Binder(e.kind, e.binds, _subst_ast(e.body, mapping), e.temp, e.constraints, e.bare)
    return e


def _diff_sel_ast(e: object, var: str, fn_defs: Dict[str, N.Def]) -> object:
    """Symbolic partial differentiation of Selection Calculus `'[var] expr` on `sel.nodes` AST."""
    if isinstance(e, N.Num):
        return _num_node(0.0)
    if isinstance(e, N.Name):
        return _num_node(1.0 if e.id == var else 0.0)
    if isinstance(e, N.Neg):
        d = _diff_sel_ast(e.expr, var, fn_defs)
        return _num_node(0.0) if _is_zero_node(d) else N.Neg(d)
    if isinstance(e, N.BinOp):
        dl = _diff_sel_ast(e.left, var, fn_defs)
        dr = _diff_sel_ast(e.right, var, fn_defs)
        if e.op == "+":
            return _add_node(dl, dr)
        if e.op == "-":
            return _sub_node(dl, dr)
        if e.op == "*":
            return _add_node(_mul_node(dl, e.right), _mul_node(e.left, dr))
        if e.op == "/":
            if _is_zero_node(dr):
                return _num_node(0.0) if _is_zero_node(dl) else N.BinOp("/", dl, e.right)
            return N.BinOp("/", _sub_node(_mul_node(dl, e.right), _mul_node(e.left, dr)), N.BinOp("^", e.right, _num_node(2.0)))
        if e.op in ("^", "**") and isinstance(e.right, N.Num):
            k = float(e.right.text)
            if _is_zero_node(dl) or k == 0.0:
                return _num_node(0.0)
            base_pow = e.left if k == 2.0 else N.BinOp("^", e.left, _num_node(k - 1.0))
            return _mul_node(_mul_node(_num_node(k), base_pow), dl)
        raise ValueError(f"Unsupported power/op in symbolic SEL diff: {e.op}")
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name):
        fname = e.fn.id
        if fname in fn_defs:
            fd = fn_defs[fname]
            pnames = [p.id if isinstance(p, N.Name) else str(p) for p in (fd.params or ())]
            inlined = _subst_ast(fd.body, dict(zip(pnames, e.args)))
            return _diff_sel_ast(inlined, var, fn_defs)
        u = e.args[0]
        du = _diff_sel_ast(u, var, fn_defs)
        if _is_zero_node(du):
            return _num_node(0.0)
        if fname == "sin":
            return _mul_node(N.Call(N.Name("cos"), (u,)), du)
        if fname == "cos":
            return N.Neg(_mul_node(N.Call(N.Name("sin"), (u,)), du))
        if fname == "exp":
            return _mul_node(N.Call(N.Name("exp"), (u,)), du)
        if fname == "sqrt":
            return N.BinOp("/", du, _mul_node(_num_node(2.0), N.Call(N.Name("sqrt"), (u,))))
    if isinstance(e, N.Binder) and e.kind == "grad":
        b0 = e.binds[0]
        inner_var = b0.name if hasattr(b0, "name") else str(b0)
        inner = _expand_grad_binders(e.body, fn_defs)
        return _diff_sel_ast(_diff_sel_ast(inner, inner_var, fn_defs), var, fn_defs)
    raise ValueError(f"Unsupported SEL node in symbolic diff: {e!r}")


def _expand_grad_binders(e: object, fn_defs: Dict[str, N.Def]) -> object:
    if isinstance(e, (N.Num, N.Name)):
        return e
    if isinstance(e, N.Neg):
        return N.Neg(_expand_grad_binders(e.expr, fn_defs))
    if isinstance(e, N.BinOp):
        return N.BinOp(e.op, _expand_grad_binders(e.left, fn_defs), _expand_grad_binders(e.right, fn_defs))
    if isinstance(e, N.Call):
        return N.Call(e.fn, tuple(_expand_grad_binders(a, fn_defs) for a in e.args))
    if isinstance(e, N.Binder) and e.kind == "grad":
        b0 = e.binds[0]
        var = b0.name if hasattr(b0, "name") else str(b0)
        return _diff_sel_ast(_expand_grad_binders(e.body, fn_defs), var, fn_defs)
    return e


def compile_sel_ballistics(sel_path: Path) -> Tuple[str, str]:
    src = sel_path.read_text(encoding="utf-8")
    stmts = sel.parse(src)
    canonical_sel = sel.to_ascii(stmts)

    consts: Dict[str, float] = {}
    fn_defs: Dict[str, N.Def] = {}
    aim_def: N.Def | None = None

    for st in stmts:
        if isinstance(st, N.Def):
            if st.params is None and st.index is None and isinstance(st.body, N.Num):
                consts[st.name] = float(st.body.text)
            elif st.params is not None:
                fn_defs[st.name] = st
            elif st.name == "aim":
                aim_def = st

    if aim_def is None or not isinstance(aim_def.body, N.Binder) or aim_def.body.kind != "argmin":
        raise RuntimeError("Expected `aim = @[u: [3]] ...` argmin selection in SEL source")

    H_steps = int(consts["H"])
    const_glsl_env = {k: _fmt_glsl_float(str(v)) for k, v in consts.items()}
    const_py_env = {k: str(v) for k, v in consts.items()}

    # 1. Lower 3D terrain elevation map & 3D wind vector field functions terrain, wx, wy, wz
    glsl_fns: List[str] = []
    water_glsl_fns: List[str] = []
    water_pde_glsl_fns: List[str] = []
    py_fns: List[str] = []
    js_fns: List[str] = []
    for fname in ("terrain_seeded", "terrain_grad_x", "terrain_grad_z", "terrain", "water", "water_grad_x", "water_grad_z", "pde_c2", "pde_wave_step", "wx", "wy", "wz"):
        if fname not in fn_defs:
            continue
        fd = fn_defs[fname]
        expanded_body = _expand_grad_binders(fd.body, fn_defs)
        pnames = [p.id if isinstance(p, N.Name) else str(p) for p in (fd.params or ())]
        f_env_g = dict(const_glsl_env)
        f_env_p = dict(const_py_env)
        for pn in pnames:
            f_env_g[pn] = pn
            f_env_p[pn] = pn
        sig_g = ", ".join(f"float {pn}" for pn in pnames)
        sig_p = ", ".join(f"{pn}: float" for pn in pnames)
        sig_j = ", ".join(pnames)
        g_expr = expr_to_glsl(expanded_body, f_env_g)
        j_expr = (
            g_expr.replace("sel_terrain_seeded(", "sel_terrain_seeded_js(")
            .replace("terrain_seeded(", "sel_terrain_seeded_js(")
            .replace("sel_terrain_grad_x(", "sel_terrain_grad_x_js(")
            .replace("sel_terrain_grad_z(", "sel_terrain_grad_z_js(")
            .replace("sel_water(", "sel_water_js(")
            .replace("sel_pde_c2(", "sel_pde_c2_js(")
            .replace("sel_pde_wave_step(", "sel_pde_wave_step_js(")
            .replace("exp(", "Math.exp(")
            .replace("sin(", "Math.sin(")
            .replace("cos(", "Math.cos(")
            .replace("sqrt(", "Math.sqrt(")
            .replace("pow(", "Math.pow(")
        )
        g_body_stmts = expr_to_glsl_stmt_block(expanded_body, f_env_g)
        fn_glsl_str = f"float sel_{fname}({sig_g}) {{\n{g_body_stmts}\n}}"
        glsl_fns.append(fn_glsl_str)
        if fname in ("water", "water_grad_x", "water_grad_z"):
            water_glsl_fns.append(fn_glsl_str)
        if fname in ("pde_c2", "pde_wave_step"):
            water_pde_glsl_fns.append(fn_glsl_str)
        py_fns.append(f"def sel_{fname}({sig_p}) -> float:\n    return {expr_to_py(expanded_body, f_env_p)}\n")
        js_fns.append(f"export function sel_{fname}_js({sig_j}) {{\n  return {j_expr};\n}}")

    # 2. Extract recurrence init & step equations from `aim.where`
    init_defs: Dict[str, object] = {}
    step_defs: Dict[str, object] = {}
    for wd in aim_def.where:
        if not isinstance(wd, N.Def) or not wd.index:
            continue
        idx0 = wd.index[0]
        if isinstance(idx0, N.Num) and int(float(idx0.text)) == 0:
            init_defs[wd.name] = wd.body
        else:
            step_defs[wd.name] = wd.body

    init_env_g = {
        **const_glsl_env,
        "u[0]": "u_vec.x",
        "u[1]": "u_vec.y",
        "u[2]": "u_vec.z",
        "x0": "p0.x",
        "y0": "p0.y",
        "z0": "p0.z",
    }
    init_env_p = {
        **const_py_env,
        "u[0]": "el_rad",
        "u[1]": "az_rad",
        "u[2]": "power",
        "x0": "x0",
        "y0": "y0",
        "z0": "z0",
    }

    step_env_g = {
        **const_glsl_env,
        "px[(t - 1.0)]": "p.x",
        "py[(t - 1.0)]": "p.y",
        "pz[(t - 1.0)]": "p.z",
        "vx[(t - 1.0)]": "v.x",
        "vy[(t - 1.0)]": "v.y",
        "vz[(t - 1.0)]": "v.z",
    }
    step_env_p = {
        **const_py_env,
        "px[(t - 1.0)]": "px",
        "py[(t - 1.0)]": "py",
        "pz[(t - 1.0)]": "pz",
        "vx[(t - 1.0)]": "vx",
        "vy[(t - 1.0)]": "vy",
        "vz[(t - 1.0)]": "vz",
    }

    obj_env_g = {
        **const_glsl_env,
        f"px[{_fmt_glsl_float(str(H_steps))}]": "hit.x",
        f"py[{_fmt_glsl_float(str(H_steps))}]": "hit.y",
        f"pz[{_fmt_glsl_float(str(H_steps))}]": "hit.z",
        f"px[{H_steps}]": "hit.x",
        f"py[{H_steps}]": "hit.y",
        f"pz[{H_steps}]": "hit.z",
        "tx": "target.x",
        "ty": "target.y",
        "tz": "target.z",
        "u[0]": "u_vec.x",
        "u[1]": "u_vec.y",
        "u[2]": "u_vec.z",
    }
    obj_env_p = {
        **const_py_env,
        f"px[{float(H_steps)}]": "hit_x",
        f"py[{float(H_steps)}]": "hit_y",
        f"pz[{float(H_steps)}]": "hit_z",
        f"px[{H_steps}]": "hit_x",
        f"py[{H_steps}]": "hit_y",
        f"pz[{H_steps}]": "hit_z",
        "tx": "tx",
        "ty": "ty",
        "tz": "tz",
        "u[0]": "el_rad",
        "u[1]": "az_rad",
        "u[2]": "power",
    }

    glsl_common = "\n\n".join(glsl_fns) + f"""

vec3 sel_wind_field(vec3 p, float w0, float wz0, float swirl) {{
  return vec3(
    sel_wx(p.x, p.y, p.z, w0, wz0, swirl),
    sel_wy(p.x, p.y, p.z, w0, wz0, swirl),
    sel_wz(p.x, p.y, p.z, w0, wz0, swirl)
  );
}}

void sel_init_state(vec3 p0, vec3 u_vec, out vec3 p, out vec3 v) {{
  p = vec3({expr_to_glsl(init_defs["px"], init_env_g)}, {expr_to_glsl(init_defs["py"], init_env_g)}, {expr_to_glsl(init_defs["pz"], init_env_g)});
  v = vec3({expr_to_glsl(init_defs["vx"], init_env_g)}, {expr_to_glsl(init_defs["vy"], init_env_g)}, {expr_to_glsl(init_defs["vz"], init_env_g)});
}}

void sel_step_state(inout vec3 p, inout vec3 v, float w0, float wz0, float swirl) {{
  vec3 p_next = vec3(
    {expr_to_glsl(step_defs["px"], step_env_g)},
    {expr_to_glsl(step_defs["py"], step_env_g)},
    {expr_to_glsl(step_defs["pz"], step_env_g)}
  );
  vec3 v_next = vec3(
    {expr_to_glsl(step_defs["vx"], step_env_g)},
    {expr_to_glsl(step_defs["vy"], step_env_g)},
    {expr_to_glsl(step_defs["vz"], step_env_g)}
  );
  p = p_next;
  v = v_next;
}}

float sel_aim_objective(vec3 hit, vec3 target, vec3 u_vec) {{
  return {expr_to_glsl(aim_def.body.body, obj_env_g)};
}}
"""

    water_glsl_block = "\n\n".join(water_glsl_fns)
    water_pde_glsl_block = "\n\n".join(water_pde_glsl_fns)
    js_fns_block = "\n\n".join(js_fns)
    js_out = f"""// AUTO-GENERATED BY scripts/compile_sel_to_webgl.py FROM sel/hair_trigger_ballistics.sel
// Pure Selection Calculus (.sel) AST lowered directly into WebGL2 (#version 300 es) GPU Shaders!

export const HAIR_TRIGGER_SEL_SOURCE = {canonical_sel!r};
export const SEL_WATER_GLSL = `{water_glsl_block}`;
export const SEL_WATER_PDE_GLSL = `{water_pde_glsl_block}`;
export const SEL_BALLISTICS_STEPS = {H_steps};
export const SEL_BALLISTICS_DT = {consts["dt"]};
export const SEL_MAX_GRAD_TANK = {consts.get("max_grad_tank", 0.44)};
export const SEL_MAX_GRAD_HARVESTER = {consts.get("max_grad_harvester", 0.60)};
export const SEL_MAX_GRAD_TROOP = {consts.get("max_grad_troop", 1.15)};

{js_fns_block}

export const SEL_GLSL_COMMON = `#version 300 es
precision highp float;
{glsl_common}
`;

// WebGL2 Transform Feedback Vertex Shader: executes the compiled .sel 3D wind-field trajectory recurrence on the GPU!
export const SEL_TRAJECTORY_TF_VERT = SEL_GLSL_COMMON + `
uniform vec3 u_origin;
uniform vec3 u_launch;     // (elev_rad, azim_rad, power)
uniform vec3 u_windParams; // (w0, wz0, swirl)
uniform sampler2D u_heightTex;
uniform float u_worldSpan;

out vec4 v_trajPoint;      // (x, y, z, hitFlag)
out vec4 v_velWind;        // (vx, vy, vz, windSpeed)

float sampleHeightGPU(vec2 xz) {{
  vec2 uv = clamp((xz / u_worldSpan) + 0.5, 0.002, 0.998);
  return texture(u_heightTex, uv).r;
}}

void main() {{
  int targetStep = gl_VertexID;
  vec3 p;
  vec3 v;
  sel_init_state(u_origin, u_launch, p, v);
  float collided = 0.0;
  for (int t = 1; t <= {H_steps}; t++) {{
    if (t > targetStep) break;
    if (collided < 0.5) {{
      vec3 prevP = p;
      sel_step_state(p, v, u_windParams.x, u_windParams.y, u_windParams.z);
      float th = sampleHeightGPU(p.xz);
      if (t > 2 && p.y <= th) {{
        float prevTh = sampleHeightGPU(prevP.xz);
        float denom = max(1e-4, (prevP.y - prevTh) - (p.y - th));
        float frac = clamp((prevP.y - prevTh) / denom, 0.0, 1.0);
        p = mix(prevP, p, frac);
        p.y = sampleHeightGPU(p.xz);
        collided = 1.0;
      }}
    }}
  }}
  vec3 wVec = sel_wind_field(p, u_windParams.x, u_windParams.y, u_windParams.z);
  v_trajPoint = vec4(p, collided);
  v_velWind = vec4(v, length(wVec));
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}}
`;

export const SEL_PASSTHROUGH_FRAG = `#version 300 es
precision highp float;
out vec4 fragColor;
void main() {{ fragColor = vec4(0.0); }}
`;

// WebGL2 Parallel GPU @[u: [3]] Argmin Firing Solver Fragment Shader:
// Evaluates 4,096 3D wind-curved trajectories simultaneously across GPU fragments!
export const SEL_ARGMIN_QUAD_VERT = `#version 300 es
precision highp float;
const vec2 QUAD[6] = vec2[6](
  vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
  vec2(-1.0,  1.0), vec2(1.0, -1.0), vec2( 1.0, 1.0)
);
out vec2 v_uv;
void main() {{
  vec2 q = QUAD[gl_VertexID];
  v_uv = q * 0.5 + 0.5;
  gl_Position = vec4(q, 0.0, 1.0);
}}
`;

export const SEL_ARGMIN_SOLVER_FRAG = SEL_GLSL_COMMON + `
in vec2 v_uv;
uniform vec3 u_origin;
uniform vec3 u_target;
uniform vec3 u_windParams;
uniform float u_baseAzim;
uniform sampler2D u_heightTex;
uniform float u_worldSpan;
out vec4 outBest; // (elev_rad, azim_rad, power, objective_cost)

float sampleHeightGPU(vec2 xz) {{
  vec2 uv = clamp((xz / u_worldSpan) + 0.5, 0.002, 0.998);
  return texture(u_heightTex, uv).r;
}}

void main() {{
  // Map 2D fragment coordinate across trans-continental 680m ballistic theatre arcs (elevation in [20..48 deg])
  float el = radians(mix(20.0, 48.0, v_uv.y));
  float az = u_baseAzim + radians(mix(-18.0, 18.0, v_uv.x));
  float bestCost = 1.0e12;
  float bestPw = 118.0;

  for (int pi = 0; pi < 20; pi++) {{
    float pw = 76.0 + float(pi) * 4.8;
    vec3 u_vec = vec3(el, az, pw);
    vec3 p;
    vec3 v;
    sel_init_state(u_origin, u_vec, p, v);
    float ridgePenalty = 0.0;
    for (int t = 1; t <= {H_steps}; t++) {{
      vec3 prevP = p;
      sel_step_state(p, v, u_windParams.x, u_windParams.y, u_windParams.z);
      float th = sampleHeightGPU(p.xz);
      if (t > 2 && p.y <= th) {{
        float prevTh = sampleHeightGPU(prevP.xz);
        float denom = max(1e-4, (prevP.y - prevTh) - (p.y - th));
        float frac = clamp((prevP.y - prevTh) / denom, 0.0, 1.0);
        p = mix(prevP, p, frac);
        p.y = th;
        // Penalize premature ridge collision far short of target
        float dTarget = length(p.xz - u_target.xz);
        if (dTarget > 12.0) ridgePenalty = 160.0;
        break;
      }}
    }}
    float cost = sel_aim_objective(p, u_target, u_vec) + ridgePenalty;
    if (cost < bestCost) {{
      bestCost = cost;
      bestPw = pw;
    }}
  }}
  outBest = vec4(el, az, bestPw, bestCost);
}}
`;

export class SelWebGLBallisticsEngine {{
  constructor(worldSpan = 1800.0, gridN = 288) {{
    this.worldSpan = worldSpan;
    this.gridN = gridN;
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const gl = canvas.getContext("webgl2", {{ antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false }});
    if (!gl) throw new Error("WebGL2 required for compiled SEL ballistics engine");
    this.gl = gl;
    this.extFloat = gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear");
    this._initPrograms();
  }}

  _compileShader(type, src) {{
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("SEL->WebGL2 shader compile error: " + log);
    }}
    return sh;
  }}

  _initPrograms() {{
    const gl = this.gl;
    // 1. Transform Feedback GPU Trajectory Program
    const tfVert = this._compileShader(gl.VERTEX_SHADER, SEL_TRAJECTORY_TF_VERT);
    const tfFrag = this._compileShader(gl.FRAGMENT_SHADER, SEL_PASSTHROUGH_FRAG);
    const tfProg = gl.createProgram();
    gl.attachShader(tfProg, tfVert);
    gl.attachShader(tfProg, tfFrag);
    gl.transformFeedbackVaryings(tfProg, ["v_trajPoint", "v_velWind"], gl.SEPARATE_ATTRIBS);
    gl.linkProgram(tfProg);
    if (!gl.getProgramParameter(tfProg, gl.LINK_STATUS)) {{
      throw new Error("SEL->WebGL2 TF link error: " + gl.getProgramInfoLog(tfProg));
    }}
    this.tfProg = tfProg;
    this.tfVao = gl.createVertexArray();
    this.tfCount = SEL_BALLISTICS_STEPS + 1;
    this.tfBufPos = gl.createBuffer();
    this.tfBufVel = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufPos);
    gl.bufferData(gl.ARRAY_BUFFER, this.tfCount * 4 * 4, gl.DYNAMIC_READ);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufVel);
    gl.bufferData(gl.ARRAY_BUFFER, this.tfCount * 4 * 4, gl.DYNAMIC_READ);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.tfObj = gl.createTransformFeedback();

    // 2. HeightMap R32F GPU Texture
    this.heightTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const zeroH = new Float32Array(this.gridN * this.gridN);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, this.gridN, this.gridN, 0, gl.RED, gl.FLOAT, zeroH);

    // 3. Parallel GPU @[u] Argmin Solver Program + RGBA32F FBO (48 x 48 = 2,304 parallel GPU threads)
    this.solverSize = 48;
    if (this.extFloat) {{
      const qVert = this._compileShader(gl.VERTEX_SHADER, SEL_ARGMIN_QUAD_VERT);
      const sFrag = this._compileShader(gl.FRAGMENT_SHADER, SEL_ARGMIN_SOLVER_FRAG);
      const sProg = gl.createProgram();
      gl.attachShader(sProg, qVert);
      gl.attachShader(sProg, sFrag);
      gl.linkProgram(sProg);
      if (!gl.getProgramParameter(sProg, gl.LINK_STATUS)) {{
        throw new Error("SEL->WebGL2 Argmin link error: " + gl.getProgramInfoLog(sProg));
      }}
      this.solverProg = sProg;
      this.solverVao = gl.createVertexArray();
      this.solverTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.solverTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, this.solverSize, this.solverSize, 0, gl.RGBA, gl.FLOAT, null);
      this.solverFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.solverFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.solverTex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.solverReadBuf = new Float32Array(this.solverSize * this.solverSize * 4);
    }}
  }}

  uploadHeightField(heightsFloat32, gridN, worldSpan) {{
    const gl = this.gl;
    this.gridN = gridN;
    this.worldSpan = worldSpan;
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, gridN, gridN, 0, gl.RED, gl.FLOAT, heightsFloat32);
  }}

  integrateTrajectoryGPU(originXYZ, elevDeg, azimDeg, power, windParams) {{
    const gl = this.gl;
    gl.useProgram(this.tfProg);
    gl.bindVertexArray(this.tfVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.tfProg, "u_heightTex"), 0);
    gl.uniform1f(gl.getUniformLocation(this.tfProg, "u_worldSpan"), this.worldSpan);
    gl.uniform3f(gl.getUniformLocation(this.tfProg, "u_origin"), originXYZ[0], originXYZ[1], originXYZ[2]);
    gl.uniform3f(
      gl.getUniformLocation(this.tfProg, "u_launch"),
      (elevDeg * Math.PI) / 180.0,
      (azimDeg * Math.PI) / 180.0,
      power
    );
    gl.uniform3f(gl.getUniformLocation(this.tfProg, "u_windParams"), windParams[0], windParams[1], windParams[2]);

    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.tfObj);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, this.tfBufPos);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 1, this.tfBufVel);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArrays(gl.POINTS, 0, this.tfCount);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);

    const outPos = new Float32Array(this.tfCount * 4);
    const outVel = new Float32Array(this.tfCount * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufPos);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, outPos);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.tfBufVel);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, outVel);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    const points = [];
    let impactXYZ = [outPos[0], outPos[1], outPos[2]];
    let maxWindSpeed = 0;
    for (let i = 0; i < this.tfCount; i++) {{
      const px = outPos[i * 4], py = outPos[i * 4 + 1], pz = outPos[i * 4 + 2], hit = outPos[i * 4 + 3];
      maxWindSpeed = Math.max(maxWindSpeed, outVel[i * 4 + 3]);
      points.push([px, py, pz]);
      impactXYZ = [px, py, pz];
      if (hit > 0.5) break;
    }}
    return {{ points, impactXYZ, maxWindSpeed, gpuSteps: points.length }};
  }}

  solveOptimalAimGPU(originXYZ, targetXYZ, windParams) {{
    const baseAz = Math.atan2(targetXYZ[2] - originXYZ[2], targetXYZ[0] - originXYZ[0]);
    if (!this.solverProg || !this.extFloat) {{
      return {{ elevDeg: 45, azimDeg: Math.round((baseAz * 180) / Math.PI), power: 22, cost: 0 }};
    }}
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solverFbo);
    gl.viewport(0, 0, this.solverSize, this.solverSize);
    gl.useProgram(this.solverProg);
    gl.bindVertexArray(this.solverVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.uniform1i(gl.getUniformLocation(this.solverProg, "u_heightTex"), 0);
    gl.uniform1f(gl.getUniformLocation(this.solverProg, "u_worldSpan"), this.worldSpan);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_origin"), originXYZ[0], originXYZ[1], originXYZ[2]);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_target"), targetXYZ[0], targetXYZ[1], targetXYZ[2]);
    gl.uniform3f(gl.getUniformLocation(this.solverProg, "u_windParams"), windParams[0], windParams[1], windParams[2]);
    gl.uniform1f(gl.getUniformLocation(this.solverProg, "u_baseAzim"), baseAz);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.readPixels(0, 0, this.solverSize, this.solverSize, gl.RGBA, gl.FLOAT, this.solverReadBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    let bestIdx = 0;
    let bestCost = Infinity;
    const buf = this.solverReadBuf;
    for (let i = 0; i < buf.length; i += 4) {{
      if (buf[i + 3] < bestCost) {{
        bestCost = buf[i + 3];
        bestIdx = i;
      }}
    }}
    return {{
      elevDeg: Math.round((buf[bestIdx] * 180.0) / Math.PI),
      azimDeg: Math.round((buf[bestIdx + 1] * 180.0) / Math.PI),
      power: Math.round(buf[bestIdx + 2]),
      cost: Number(bestCost.toFixed(3)),
    }};
  }}
}}
"""

    py_out = f'''"""AUTO-GENERATED BY scripts/compile_sel_to_webgl.py FROM sel/hair_trigger_ballistics.sel.
Exact AST-lowered Python companion matching the WebGL2 GLSL 3D wind-field ballistics shaders.
"""
from __future__ import annotations
import math
from typing import Callable, List, Tuple

HAIR_TRIGGER_SEL_SOURCE = {canonical_sel!r}
SEL_H = {H_steps}
SEL_DT = {consts["dt"]}

{"".join(py_fns)}

def sel_wind_vec3(x: float, y: float, z: float, w0: float, wz0: float, swirl: float) -> Tuple[float, float, float]:
    return (
        sel_wx(x, y, z, w0, wz0, swirl),
        sel_wy(x, y, z, w0, wz0, swirl),
        sel_wz(x, y, z, w0, wz0, swirl),
    )


def sel_integrate_3d(
    x0: float,
    y0: float,
    z0: float,
    elev_deg: float,
    azim_deg: float,
    power: float,
    w0: float,
    wz0: float,
    swirl: float,
    height_fn: Callable[[float, float], float],
) -> Tuple[List[List[float]], Tuple[float, float, float]]:
    el_rad = math.radians(elev_deg)
    az_rad = math.radians(azim_deg)
    px = {expr_to_py(init_defs["px"], init_env_p)}
    py = {expr_to_py(init_defs["py"], init_env_p)}
    pz = {expr_to_py(init_defs["pz"], init_env_p)}
    vx = {expr_to_py(init_defs["vx"], init_env_p)}
    vy = {expr_to_py(init_defs["vy"], init_env_p)}
    vz = {expr_to_py(init_defs["vz"], init_env_p)}
    arc: List[List[float]] = [[round(px, 2), round(py, 2), round(pz, 2)]]
    hit = (px, py, pz)
    for t in range(1, SEL_H + 1):
        prev_x, prev_y, prev_z = px, py, pz
        nx = {expr_to_py(step_defs["px"], step_env_p)}
        ny = {expr_to_py(step_defs["py"], step_env_p)}
        nz = {expr_to_py(step_defs["pz"], step_env_p)}
        nvx = {expr_to_py(step_defs["vx"], step_env_p)}
        nvy = {expr_to_py(step_defs["vy"], step_env_p)}
        nvz = {expr_to_py(step_defs["vz"], step_env_p)}
        px, py, pz, vx, vy, vz = nx, ny, nz, nvx, nvy, nvz
        th = height_fn(px, pz)
        if t > 2 and py <= th:
            prev_th = height_fn(prev_x, prev_z)
            denom = max(1e-4, (prev_y - prev_th) - (py - th))
            frac = max(0.0, min(1.0, (prev_y - prev_th) / denom))
            hx = prev_x + (px - prev_x) * frac
            hz = prev_z + (pz - prev_z) * frac
            hy = height_fn(hx, hz)
            arc.append([round(hx, 2), round(hy, 2), round(hz, 2)])
            hit = (hx, hy, hz)
            break
        if t % 3 == 0:
            arc.append([round(px, 2), round(py, 2), round(pz, 2)])
        hit = (px, py, pz)
        if abs(px) > 860.0 or abs(pz) > 860.0:
            break
    return arc, hit


def sel_solve_argmin_aim(
    x0: float,
    y0: float,
    z0: float,
    tx: float,
    ty: float,
    tz: float,
    w0: float,
    wz0: float,
    swirl: float,
    height_fn: Callable[[float, float], float],
) -> Tuple[int, int, int]:
    base_az_deg = math.degrees(math.atan2(tz - z0, tx - x0))
    best_cost = 1e18
    best_sol = (32, int(round(base_az_deg)), 118)
    for elev_deg in (22, 28, 34, 40, 46):
        for az_off in (-14, -6, 0, 6, 14):
            azim_deg = base_az_deg + az_off
            for power in (82, 98, 114, 130, 146, 162):
                _, (hit_x, hit_y, hit_z) = sel_integrate_3d(
                    x0, y0, z0, elev_deg, azim_deg, power, w0, wz0, swirl, height_fn
                )
                el_rad = math.radians(elev_deg)
                az_rad = math.radians(azim_deg)
                d_horiz = math.hypot(hit_x - tx, hit_z - tz)
                ridge_pen = 160.0 if d_horiz > 12.0 and hit_y > ty + 2.5 else 0.0
                cost = {expr_to_py(aim_def.body.body, obj_env_p)} + ridge_pen
                if cost < best_cost:
                    best_cost = cost
                    best_sol = (int(elev_deg), int(round(azim_deg)), int(power))
    c_el, c_az, c_pw = best_sol
    for elev_deg in (c_el - 3, c_el, c_el + 3):
        for azim_deg in (c_az - 2, c_az, c_az + 2):
            for power in (c_pw - 6, c_pw, c_pw + 6):
                _, (hit_x, hit_y, hit_z) = sel_integrate_3d(
                    x0, y0, z0, elev_deg, azim_deg, power, w0, wz0, swirl, height_fn
                )
                el_rad = math.radians(elev_deg)
                az_rad = math.radians(azim_deg)
                d_horiz = math.hypot(hit_x - tx, hit_z - tz)
                ridge_pen = 160.0 if d_horiz > 12.0 and hit_y > ty + 2.5 else 0.0
                cost = {expr_to_py(aim_def.body.body, obj_env_p)} + ridge_pen
                if cost < best_cost:
                    best_cost = cost
                    best_sol = (int(elev_deg), int(round(azim_deg)), int(power))
    return best_sol
'''
    return js_out, py_out


def main() -> int:
    sel_path = KINDERA_ROOT / "src" / "sel" / "hair_trigger_ballistics.sel"
    out_js = KINDERA_ROOT / "files" / "avatar" / "sel_ballistics_webgl.js"
    out_py = KINDERA_ROOT / "src" / "python" / "textarena" / "sel_ballistics_compiled.py"
    js_code, py_code = compile_sel_ballistics(sel_path)
    out_js.write_text(js_code, encoding="utf-8")
    out_py.write_text(py_code, encoding="utf-8")
    print(f"[sel2webgl] Compiled {sel_path.name} -> {out_js.name} ({len(js_code)} bytes) & {out_py.name} ({len(py_code)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
