bl_info = {
    "name": "Spline Surface",
    "author": "hinata",
    "version": (0, 95, 25),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Spline Surface",
    "description": "Build smooth NURBS patches from boundary curves",
    "category": "Add Curve",
}

import bpy  # noqa: E402

from . import finish  # noqa: E402
from . import blueprints, bugreport, cage, controlmesh, ctrlpoints, curvature, curveattach, curveediting, curvemaking, curvemarks, curveshaping, curvetools, filleting, flanging, followmap, gizmos, linked, links, live, netcheck, bridging, operators, orienting, panelgap, patchvalues, presetting, projecting, pulling, seams, shaping, splitting, trimming, symmetry, tomesh, ui, zebra  # noqa: E402

classes = (ui.classes + patchvalues.classes + blueprints.classes + bugreport.classes + operators.classes + bridging.classes + tomesh.classes + orienting.classes + filleting.classes + flanging.classes + live.classes + links.classes + linked.classes
           + cage.classes + symmetry.classes + splitting.classes + seams.classes + ctrlpoints.classes
           + curvature.classes + netcheck.classes + curvetools.classes + curveediting.classes + curveshaping.classes + curveattach.classes + curvemarks.classes + curvemaking.classes + pulling.classes + controlmesh.classes
           + followmap.classes + panelgap.classes + presetting.classes + projecting.classes + trimming.classes + shaping.classes + zebra.classes + gizmos.classes)


def _add_menu(self, context):
    self.layout.separator()
    self.layout.operator("spline_surface.add_patch", icon='SURFACE_NSURFACE')
    self.layout.operator("spline_surface.add_curve_grid", icon='MESH_GRID')


def register():
    finish.wrap_operators(classes)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.spline_surface = bpy.props.PointerProperty(type=ui.SS_Settings)
    bpy.types.VIEW3D_MT_surface_add.append(_add_menu)
    live.register()
    seams.register()
    followmap.register()
    panelgap.register()
    ctrlpoints.register()
    curvature.register()
    netcheck.register()
    controlmesh.register()
    zebra.register()
    curveediting.register()
    curvemarks.register()
    links.register()
    patchvalues.register()


def unregister():
    patchvalues.unregister()
    links.unregister()
    curvemarks.unregister()
    curveediting.unregister()
    zebra.unregister()
    controlmesh.unregister()
    netcheck.unregister()
    curvature.unregister()
    ctrlpoints.unregister()
    seams.unregister()
    followmap.unregister()
    panelgap.unregister()
    live.unregister()
    bpy.types.VIEW3D_MT_surface_add.remove(_add_menu)
    del bpy.types.Scene.spline_surface
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
