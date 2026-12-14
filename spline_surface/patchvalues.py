"""Active Patch: the recipe values of the active patch, editable in the sidebar.

A Flange (its wall or its rounded fold) shows Radius, Angle and Length; a Fillet
bridge its Radius; an Extend patch its Length; an Offset patch its Distance.
The values are properties of the object with get / set: setting one rewrites the
recipe and rebuilds, and what is built on the patch follows (as the arrows do).
A value that can't be used (a radius too large for the wall...) is not taken; the
panel says why.
"""
import json

import bpy

from . import live
from .filleting import fillet_members, flange_recipe, set_fillet_radius, set_flange
from .recipe import META_KEY, hand_edited

ERRORS = {}          # object name -> why the last value was not taken
MIN_LENGTH = 0.001
MIN_RADIUS = 1e-4
MIN_DISTANCE = 1e-4


def _meta(ob):
    if ob is None or ob.type != 'SURFACE' or META_KEY not in ob:
        return None
    try:
        return json.loads(ob[META_KEY])
    except ValueError:
        return None


def flange_parts(ob):
    """{"wall": wall object, "fillet": fillet id or None} for a flange wall or its rounded
    fold (Fillet inside, or the Bridge an Outside flange makes), else None."""
    meta = _meta(ob)
    if meta is None:
        return None
    if flange_recipe(meta) is not None:
        return {"wall": ob, "fillet": meta["fillet"]["id"] if meta.get("method") == "fillet_trim"
                else None}
    if meta.get("method") != "blend":
        return None
    if "fillet" in meta:
        members = fillet_members(meta["fillet"])
        names = {m.name for m, _ in members}
        for m, mm in members:
            base = mm.get("base", {})
            # the wall is the member folded off another member (not off something else)
            if base.get("method") == "flange" and base["sources"][0] in names:
                return {"wall": m, "fillet": meta["fillet"]}
        return None
    sources = meta.get("sources", [])
    for name in sources:
        wall = bpy.data.objects.get(name)
        wm = _meta(wall)
        if wm and wm.get("method") == "flange" and "offset" in wm and wm["sources"][0] in sources:
            return {"wall": wall, "fillet": None}
    return None


def fillet_of(ob):
    """Fillet id of a plain fillet bridge (not a flange's fold), else None."""
    meta = _meta(ob)
    if meta is None or meta.get("method") != "blend" or "fillet" not in meta:
        return None
    return meta["fillet"] if fillet_members(meta["fillet"]) else None


def kind(ob):
    """'FLANGE', 'FILLET', 'EXTEND', 'OFFSET' or None: which values the panel shows."""
    if flange_parts(ob):
        return 'FLANGE'
    if fillet_of(ob) is not None:
        return 'FILLET'
    meta = _meta(ob)
    if meta and meta.get("method") in ("extend", "offset"):
        return meta["method"].upper()
    return None


def blocked(ob):
    """Why the values can't be changed now (edited by hand), or None."""
    k = kind(ob)
    if k is None:
        return None
    if k == 'FLANGE':
        p = flange_parts(ob)
        obs = [p["wall"]] + ([m for m, _ in fillet_members(p["fillet"])] if p["fillet"] else [])
    elif k == 'FILLET':
        obs = [m for m, _ in fillet_members(fillet_of(ob))]
    else:
        obs = [ob]
    edited = [o.name for o in obs if hand_edited(o, _meta(o))]
    return ("edited by hand: " + ", ".join(edited) + " (Regenerate first)") if edited else None


def _try(ob, fn):
    try:
        fn()
        ERRORS.pop(ob.name, None)
    except ValueError as e:
        ERRORS[ob.name] = str(e)


# ---------------------------------------------------------------- flange
def _flange(ob):
    p = flange_parts(ob)
    return (p, flange_recipe(_meta(p["wall"]))) if p else (None, None)


def _get_radius(self):
    k = kind(self)
    if k == 'FILLET':
        return fillet_members(fillet_of(self))[0][1]["fillet"]["radius"]
    p, rec = _flange(self)
    if p is None:
        return 0.0
    if p["fillet"]:
        return _meta(p["wall"])["fillet"]["radius"]
    return rec.get("offset", 0.0)


def _set_radius(self, value):
    value = max(MIN_RADIUS, value)
    if kind(self) == 'FILLET':
        _try(self, lambda: set_fillet_radius(bpy.context, fillet_of(self), value))
        return
    p, rec = _flange(self)
    if p is None:
        return
    if p["fillet"]:
        _try(self, lambda: set_fillet_radius(bpy.context, p["fillet"], value))
    elif "offset" in rec:
        _try(self, lambda: set_flange(bpy.context, p["wall"], offset=value))


def _get_angle(self):
    rec = _flange(self)[1]
    return rec["angle"] if rec else 0.0


def _set_angle(self, value):
    p = _flange(self)[0]
    if p:
        _try(self, lambda: set_flange(bpy.context, p["wall"], angle=value))


def _get_length(self):
    rec = _flange(self)[1]
    if rec:
        return rec["length"]
    meta = _meta(self)
    return meta["length"] if meta and meta.get("method") == "extend" else 0.0


def _set_length(self, value):
    p = _flange(self)[0]
    if p:
        _try(self, lambda: set_flange(bpy.context, p["wall"], length=max(MIN_LENGTH, value)))
    else:
        _set_own(self, "extend", "length", max(MIN_LENGTH, value))


# ---------------------------------------------------------------- extend, offset
def _set_own(ob, method, key, value):
    """Rewrite one value of ob's own recipe and rebuild it and what is built on it."""
    meta = _meta(ob)
    if meta is None or meta.get("method") != method:
        return

    def run():
        if hand_edited(ob, meta):
            raise ValueError("%s was edited by hand (Regenerate first)" % ob.name)
        ob[META_KEY] = json.dumps(dict(meta, **{key: value}))
        live._state["busy"] = True
        try:
            status, msg = live.rebuild(ob, bpy.context)
            if status != "ok":
                ob[META_KEY] = json.dumps(meta)
                live.rebuild(ob, bpy.context)
                raise ValueError(msg)
            live.update_chain([ob.name], bpy.context)
        finally:
            live._state["busy"] = False
            live._reset()
    _try(ob, run)


def _get_distance(self):
    meta = _meta(self)
    return meta["distance"] if meta and meta.get("method") == "offset" else 0.0


def _set_distance(self, value):
    if abs(value) < MIN_DISTANCE:
        value = MIN_DISTANCE if value >= 0 else -MIN_DISTANCE
    _set_own(self, "offset", "distance", value)


# ---------------------------------------------------------------- panel
def draw(layout, ob):
    """The Active Patch values of `ob` (nothing if it has none)."""
    k = kind(ob)
    if k is None:
        return False
    why = blocked(ob)
    col = layout.column(align=True)
    if k == 'FLANGE':
        p, rec = _flange(ob)
        col.label(text="Flange: " + p["wall"].name, icon='MOD_SKIN')
        sub = col.column(align=True)
        sub.enabled = why is None
        if p["fillet"] or "offset" in rec:
            sub.prop(ob, "ss_radius")
        sub.prop(ob, "ss_angle")
        sub.prop(ob, "ss_length")
        if not p["fillet"] and "offset" not in rec:
            col.label(text="The fold is sharp (made with Radius 0)")
    else:
        col.label(text={'FILLET': "Fillet", 'EXTEND': "Extend", 'OFFSET': "Offset"}[k] + ": " + ob.name,
                  icon={'FILLET': 'MOD_BEVEL', 'EXTEND': 'MOD_SOLIDIFY', 'OFFSET': 'MOD_OFFSET'}[k])
        sub = col.column(align=True)
        sub.enabled = why is None
        sub.prop(ob, {'FILLET': "ss_radius", 'EXTEND': "ss_length", 'OFFSET': "ss_distance"}[k])
    if why:
        col.label(text=why, icon='ERROR')
    elif ob.name in ERRORS:
        col.label(text="Not taken: " + ERRORS[ob.name], icon='ERROR')
    return True


PROPS = {
    "ss_radius": bpy.props.FloatProperty(
        name="Radius", unit='LENGTH', min=MIN_RADIUS, soft_max=10.0, precision=4,
        get=_get_radius, set=_set_radius, options=set(),
        description="Rounding of the fold (Flange) or the fillet's radius"),
    "ss_angle": bpy.props.FloatProperty(
        name="Angle", min=5.0, max=175.0, get=_get_angle, set=_set_angle, options=set(),
        description="Fold angle in degrees: 90 is square to the patch, 175 nearly folds back"),
    "ss_length": bpy.props.FloatProperty(
        name="Length", unit='LENGTH', min=MIN_LENGTH, soft_max=100.0, precision=4,
        get=_get_length, set=_set_length, options=set(),
        description="Depth of the flange wall, or how far the Extend patch reaches"),
    "ss_distance": bpy.props.FloatProperty(
        name="Distance", unit='LENGTH', soft_min=-100.0, soft_max=100.0, precision=4,
        get=_get_distance, set=_set_distance, options=set(),
        description="Offset distance from the source patch (negative: the other side)"),
}


def register():
    for name, prop in PROPS.items():
        setattr(bpy.types.Object, name, prop)


def unregister():
    for name in PROPS:
        if hasattr(bpy.types.Object, name):
            delattr(bpy.types.Object, name)


from .ui import _SubPanel  # noqa: E402


class SS_PT_active(_SubPanel, bpy.types.Panel):
    bl_label = "Active Patch"
    bl_order = -1                 # first: it is only there when the active patch has values

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and kind(context.active_object) is not None

    def draw_header(self, context):
        self.layout.label(icon='PROPERTIES')

    def draw(self, context):
        draw(self.layout, context.active_object)


classes = (SS_PT_active,)
