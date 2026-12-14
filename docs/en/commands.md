---
title: Command list
---

# Command list

Every button of the sidebar (press N in the 3D Viewport → **Spline Surface** tab) and the menus, in the order they appear. [Back to the documentation](index.md)

- **Button**: the name on screen. Text in brackets: the name changes with the situation
- **Mode**: where it can be pressed. Object / Edit = Object Mode and Curve Edit Mode. Any = no limit (display toggles)
- **Type**: **Viewport** - you click or drag in the 3D Viewport afterwards (Esc cancels). **Instant** - runs at once; most can be tweaked in the Adjust Last Operation panel at the bottom left
- **Shown**: always, or only in some situations
- **Description**: the tooltip you see when hovering the button

This page is generated from the add-on's source, so it always matches the current version.

## Create

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Add Patch | `add_patch` | Object | Instant | Always | Add a starter NURBS patch at the 3D cursor, ready to Extend and Match |
| Body panel presets | Hood / Roof / Door / Hood + Fender / Trunk / Roof + Side / Bumper | `add_preset` | Object | Instant | Always | Add a starting shape for a body panel at the 3D cursor |
| Body panel presets | Add Blueprint | `add_blueprint` | Object | Instant | Always | Place a reference drawing (side, front or top view) at its real size, ground at z = 0, centre line at x = 0, front of the car towards +y |
| Boundary curves | Line | `add_boundary_curve` | Object | Instant | Always | Add a straight line or circular arc at the 3D cursor, sized for use as a patch boundary (Coons, Loft, Curve Network...) |
| Boundary curves | Arc | `add_boundary_curve` | Object | Instant | Always | Add a straight line or circular arc at the 3D cursor, sized for use as a patch boundary (Coons, Loft, Curve Network...) |
| From curves | Coons | `coons` | Object | Instant | Always | Fill 3 or 4 selected boundary curves with a Bezier NURBS patch |
| From curves | Loft | `loft` | Object | Viewport | Always | Loft a patch through 2 or more section curves. Click the curves in the order the patch should pass through them, then Enter (curves selected beforehand start out picked). Up to Degree+1 sections are hit exactly |
| From curves | Curve Network | `curve_network` | Object | Instant | Always | Skin a grid of crossing curves: select curves running in two directions (each crossing every curve of the other direction). One patch per cell, joined smoothly across the inner curves |
| From curves | (icon only) Add Curve Grid | `add_curve_grid` | Object | Instant | Always | Add a ready-made grid of crossing Bezier curves at the 3D cursor, selected and ready for Curve Network. Edit the curves to taste |
| From curves | Network Check ("Network Check: On" while on) | `network_check` | Any | Instant | Always | Show how Curve Network sees the selected (else visible) curves: directions in blue / green, crossings marked; missing crossings red lines, same-direction crossings red marks, lone curves grey, out-of-order curves orange. Updates as you edit |
| From curves | Project Curve | `project_curve` | Object | Instant | Always | Lay the selected curve onto the selected patch (nearest point, along an axis or along the view) as a new curve lying on its surface |
| From curves | Trim to Mesh | `trim_mesh` | Object | Instant | Always | Prototype: mesh the selected patch with holes cut out along the selected closed curves (window, lamp). The patch itself is not changed |
| From curves | Move Crossing | `move_crossing` | Object | Viewport | Always | Drag a crossing of a curve network: both curves through it follow, their other crossings stay. Bezier curves only. X/Y/Z: along that axis, V: view plane, Ctrl+Z: undo a stroke, Enter: done, Esc: cancel all |
| From curves | Fair Curves | `fair_curves` | Object | Instant | Always | Iron the wiggles out of the selected Bezier curves, keeping their ends, end tangents and where they cross the other visible curves |
| From curves | (icon only) Snap Ends | `snap_ends` | Object | Instant | Always | Move the nearest end points of the selected curves together (within Gap Tolerance) so they form a closed boundary |
| From curves | Regenerate | `regenerate` | Object | Instant | Always | Rebuild the active patch from its source curves with the current settings |

## Curves

Curve editing. In Edit Mode, Slide, Dissolve, Split and Constrained Move are added

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
| Points (shape kept) | Curve Pull | `curve_pull` | Object / Edit | Viewport | Always | Grab anywhere on a curve and drag: that spot follows the mouse and the curve bends smoothly around it (a point is added there first if none is free nearby). Wheel: range, F: falloff, E: pin the ends, N: crossing curves follow, V / P / X / Y / Z: view plane / the curve's own plane / an axis. Dragging a point pulls too (Shift+drag slides it along the curve, Ctrl+drag moves just that point). Drag a shown handle's tip to turn and stretch it (Shift: one side only / both in line). Also adds and removes points like Curve Points. Ctrl+Z takes back one pull, Enter keeps, Esc drops all |
| Points (shape kept) | Curve Points | `curve_points` | Object / Edit | Viewport | Always | Edit Bezier curves in the viewport. Click on a curve: add a point (the shape does not change). Drag on a curve: pull it, the rest follows softly (Wheel: range, F: falloff, E: pin the ends, N: crossing curves follow, V / P / X / Y / Z: view plane / the curve's own plane / an axis). Drag a point: slide it along the curve (Shift+drag: pull it; Ctrl+drag: move just that point with its handles). The point under or last near the mouse shows its handles: drag a handle's tip to turn and stretch it (a smooth point keeps both in line, a corner moves one; Shift+drag the other way round). Ctrl+click a point: remove it, keeping the shape. K over a curve or a point: cut the curve there (into separate curves on Enter). While dragging (not sliding), type a distance as with G: it moves exactly that far (- flips, Enter or a click keeps it). Ctrl+Z takes back one edit, Enter keeps them, Esc drops all |
| Points (shape kept) | Slide | `slide_curve_points` | Curve Edit | Viewport | In Curve Edit Mode | Slide the selected curve points along the curve, keeping its shape (like Vertex Slide on a mesh). Move the mouse, click or Enter to keep, right-click or Esc to cancel |
| Points (shape kept) | Dissolve | `dissolve_curve_points` | Curve Edit | Instant | In Curve Edit Mode | Remove the selected curve points and refit the curve to keep its shape; the neighbouring points keep their tangents (stays G1) |
| Points (shape kept) | Split | `split_curve_points` | Curve Edit | Instant | In Curve Edit Mode | Cut the curve at the selected points into separate curve objects; the shape does not change (the points become the pieces' ends). A closed curve cut at one point opens there. Patches made from the curve are kept as they are (frozen), as Split Patch does |
| Points (shape kept) | Constrained Move | `constrained_move` | Curve Edit | Viewport | In Curve Edit Mode | Move the selected curve points along their own tangent (T), normal towards the bend (N) or binormal (B), or change only their handle lengths (H). K keeps G2 where the curve was G2. Shift: finer |
| Smooth | Make G2 | `make_g2` | Object / Edit | Instant | Always | Make curve points G2 (the same curvature on both sides) by changing only their handle lengths; directions and positions stay. Edit mode: the selected points; object mode: every point of the selected curves. Corners, inflections and points next to a straight side are left (reported) |
| Smooth | Refit Curve | `refit_curve` | Object / Edit | Instant | Always | Rebuild curves with fewer (or more) points along the same shape: the fewest points within a tolerance, or a given count. Corners and ends stay. Edit mode: the splines with a selected point; object mode: the selected curves |
| Smooth | Fair Curves | `fair_curves` | Object | Instant | Always | Iron the wiggles out of the selected Bezier curves, keeping their ends, end tangents and where they cross the other visible curves |
| Connect | Attach Curve Ends | `attach_curve_ends` | Object / Edit | Instant | Always | Put curve ends on what they should meet: another curve's end (G0 / G1 / G2 continuing it), a patch (onto the surface; G1: tangent in its tangent plane, or straight off it), or another curve (onto it). Object mode: both ends of the selected curves; edit mode: the selected end points |
| Make | Two-View Curve | `two_view_curve` | Object | Instant | Always | Make one 3D curve from two flat curves drawn in two views (side and top, or side and front): along the axis both run along, each view gives the coordinate the other cannot see. Select the two curves |
| Make | Fillet | `curve_fillet` | Object / Edit | Instant | Always | Round the corner points of curves with a radius: the curve is cut that far along it on both sides and joined by an arc-like span (G1). Edit mode: the selected corner points; object mode: every corner of the selected curves |
| Make | Offset | `offset_curve` | Object | Instant | Always | A parallel copy of each selected flat curve, in its own plane (a panel line, a trim's inner edge). Negative Distance offsets to the other side |
| Make | Extend | `extend_curve` | Object / Edit | Instant | Always | Lengthen curve ends: Natural continues the end's own bend (perfectly smooth), Straight goes straight on along the end tangent. Edit mode: the selected end points; object mode: the chosen ends of the selected curves |
| See | Point Continuity ("Point Continuity: On" while on) | `point_continuity` | Any | Instant | Always | Colour every point of the shown curves by how smoothly the curve goes through it: green G2, yellow G1, red corner, grey end. Follows edits, in edit mode too. Press again to hide |
| See | Curvature Comb ("Curvature Comb: On" while on) | `curvature_comb` | Any | Instant | Always | Show curvature combs along patch iso-curves and along curves: the teeth point away from the centre of curvature, longer means more curved. A smooth envelope means smooth curvature; a jump at a seam or a curve's control point means G1 or worse there |

## Grow & Connect

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Extend Edge | `extend_edge` | Object | Viewport | Always | Grow a new patch off an open edge of any visible patch (click it), matching its tangent (G1) or tangent and curvature (G2). Then click a second edge to stretch the extension until it reaches it |
|  | Bridge Edges | `bridge_edges` | Object | Viewport | Always | Bridge the gap between two separate patch edges, or from a patch edge to a curve, with a smooth blend. Click the two in the viewport. V: via curves. Click the start edge, the curves the bridge passes through on the way in order, then the end edge |
|  | spline_surface.insert_via_curve | `insert_via_curve` | ? | Instant | Always |  |
|  | Sweep | `sweep` | Object | Viewport | Always | Carry the shape of one patch edge (the profile) along another patch edge (the rail). Click the profile edge, then the rail edge. F in the viewport: start from the rail's other end; S: let the profile's other end run straight out of its patch instead of following the rail; R: turn the profile with the rail |
|  | Match Edge | `match_edge` | Object | Instant | Always | Make the active patch meet the other selected patch along their closest edges with G0/G1/G2 continuity (the other patch is not changed) |
|  | Corner Fill | `corner_fill` | Object | Viewport | Always | Fill the notch between two patch edges that meet at a corner. Click the two edges in the viewport |
|  | Fill Hole | `fill_hole` | Object | Viewport | Always | Fill a hole bounded by patch edges (and curves). Click the edges around it, then Enter. Four sides give one patch, other counts one patch per side around a centre, a smooth outline (a tube end) five patches (more where straight runs meet arcs). Gaps between the picked edges are joined by curves (the crotches between pipes). Picking the whole ends of three or more tubes (a branching) fills it front and back at once. L: layout (Auto, Grid, Radial, Quad Cap), G: close gaps |
|  | Fillet | `fillet` | Object | Viewport | Always | Round the creases at seams where two patch edges already coincide (e.g. after Match Edge): the patches are trimmed back and bridged. Click one or more seams, Enter, then set the radius |
|  | Flange | `flange` | Object | Viewport | Always | Fold a wall off an open patch edge (click the edge) and round the fold. Use it for the lip around a panel: a hem, a return, a wheel-arch lip |
|  | Edit | `flange_edit` | Object | Instant | Always | Change the angle or depth of the active flange wall afterwards (the rounded fold and anything built on it follow). Tweak in the panel that opens at the bottom left |
|  | Split Patch | `split_patch` | Object | Viewport | Always | Cut a patch in two along an iso-line. Click on the patch where to cut; the pieces join with G2 and the group's links follow |
|  | Duplicate Edge as Curve | `duplicate_edge_curve` | Object | Viewport | Always | Copy an iso-line of a patch out as its own curve, usable like any boundary curve (Coons, Network, Fill Hole, Project Curve). Click on the patch where to cut; Shift+click to pick several edges (across any visible patches) before finishing with Enter. The patch itself is left untouched |
|  | Offset Surface | `offset_surface` | Object | Instant | Always | Create a copy of each selected patch at a constant distance along its normal (panel thickness, inner skins). The copies follow the source |
|  | G0 / G1 / G2 | `edit_continuity` | Object | Instant | An Extend, Bridge Edges or Corner Fill patch is active | Change the continuity (G0/G1/G2) or tension of the active Extend, Bridge or Corner Fill patch without picking the edges again. Patches built on it follow |
|  | G0 / G1 / G2 | `match_link_edit` | Object | Instant | The active patch follows a neighbour by Match Edge (one row per link) | Change how the active patch follows a patch it was matched to (continuity, Spread). Patches built on it follow |
|  | (icon only) Edit Match Link | `match_link_edit` | Object | Instant | The active patch follows a neighbour by Match Edge (one row per link) | Change how the active patch follows a patch it was matched to (continuity, Spread). Patches built on it follow |
|  | (icon only) Unlink Match | `match_link_remove` | Object | Instant | The active patch follows a neighbour by Match Edge (one row per link) | Stop the active patch following a patch it was matched to. A free or hand-edited patch stays where it is; a generated patch goes back to the shape its own recipe gives |

## Group

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Edge Chain | `edge_chain` | Object | Viewport | Always | Click an open edge: the run of open edges joined to it becomes one curve. Edit that curve and all of those edges follow, regardless of the Linked Edit toggle |
|  | Merge | `merge_patches` | Object | Instant | Always | Refit the selected patches, laid edge to edge on a rectangular grid, as one patch. The originals are hidden (or deleted) |
|  | Select | `select_group` | Object | Instant | Always | Select every patch and source connected to the selection |
|  | Regenerate | `regenerate_all` | Object | Instant | Always | Rebuild every patch connected to the selection, sources first. Hand-edited patches are skipped unless Force is on |
|  | Use This Scene's Copies | `relink_scene_copies` | Object | Instant | After Scene > Full Copy, while patches still read the original scene's curves | Patches here were copied from another scene (Scene > Full Copy, shot managers) and still follow that scene's curves and patches. Make them follow the copies in this scene instead |
|  | Follow Arrows | `follow_map` | Any | Instant | Always | Show who follows whom: Match Edge links as chevrons on the seam, patches built from sources as arcs. Grey dashed: edited by hand, red: last rebuild failed, magenta: source missing |
|  | (icon only) Go to Link | `follow_jump` | Object | Instant | One per row of results | Select the follower (active) and what it follows, and bring them into view |
|  | Mirror Group | `mirror_group` | Object | Instant | Always | Mirror the selected patch groups across a symmetry plane. Edges on the plane are squared to it so both halves join with G2; the mirrored half follows the original through Live Update |
|  | Unlink Mirror | `mirror_unlink` | Object | Instant | Always | Cut the mirrored patches (selected, or made from the selected patches) loose from their originals. They keep their shape and no longer follow the original, so the two sides can differ |
|  | Remove Mirror | `mirror_remove` | Object | Instant | Always | Delete the mirrored patches (selected, or made from the selected patches). Patches built from a deleted mirror keep their shape and are cut loose |
|  | Add Cage | `cage_add` | Object | Instant | Always | Wrap the selected patch groups (and their curves) in a lattice cage. Edit the lattice, then Apply Cage |
|  | Apply | `cage_apply` | Object | Instant | Always | Bake the cage deformation into the source patches and curves, rebuild everything generated from them and remove the cage |
|  | (icon only) Remove Cage | `cage_cancel` | Object | Instant | Always | Remove the cage without changing anything |

## Shape

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Soft Pull | `soft_pull` | Object | Viewport | Always | Click a point on a patch and drag: the free control points around it follow. Rows pinned by seams stay put, so G0/G1/G2 are kept. Wheel: radius, N: surface normal, X/Y/Z: that axis, V: view plane, L: origin point / line (D: direction, T: taper) / control point (Wheel / Shift+Wheel: rows along U / V), F: falloff shape. While dragging, type a distance as with G (- flips, Enter or a click keeps it) |
|  | Control Mesh | `control_mesh` | Object | Instant | Always | Edit the active patch through its control points as a mesh (Edit Mode, G/R/S). Points pinned by seams (vertex group Pinned) snap back, so G0/G1/G2 are kept. Use Done to remove the mesh |
|  | Done | `control_mesh_done` | Any | Instant | Always | Remove the control mesh and go back to the patch |
|  | Fair | `fair` | Object | Instant | Always | Smooth the interior of the selected patches. Points pinned by seams stay, so G0/G1/G2 are kept |
|  | Refine | `refine` | Object | Instant | Always | Add control points without changing the shape (every span is split in two). More points to shape with; seams keep their continuity, and a patch built by the add-on keeps following its sources and Match Edge / Even Gap links |
|  | Origin to Center | `origin_to_center` | Object | Instant | Always | Move the origin of the selected patches (or all) to the centre of their control points. The surface does not move; rotating and scaling then pivot around the patch, the origin stays there when the patch is rebuilt, and a patch far from the world origin is stored precisely (Blender keeps points in float32: far out, seams could read a grade too low) |
|  | All | `origin_to_center` | Object | Instant | Always | Move the origin of the selected patches (or all) to the centre of their control points. The surface does not move; rotating and scaling then pivot around the patch, the origin stays there when the patch is rebuilt, and a patch far from the world origin is stored precisely (Blender keeps points in float32: far out, seams could read a grade too low) |
|  | Flip Normals | `flip_normals` | Object | Instant | Always | Turn the selected patches over (same surface, the other side faces out). The flip is part of the patch's recipe, so Live Update keeps it. Patches that others are built from are left as they are, unless only bridges read them (a Flange wall and its rounded fold) |
|  | Align Normals | `align_normals` | Object | Instant | Always | Turn patches over where needed so that patches sharing an edge all face the same way (the selected patches, or all visible ones if fewer than two are selected). Patches that others are built from are left as they are |
|  | Add Row U / Add Row V | `insert_line` | Object | Instant | Always | Add one row or column of control points to the patch, in Object or Edit Mode. Exact when the direction is a single span; otherwise the net is refitted and the shape moves slightly (the change is reported) |

## Inspect

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Zebra ("Zebra: On" while on) | `zebra_toggle` | Any | Instant | Always | Toggle zebra stripes on all visible patches at once (and selected meshes). New patches get stripes too while it is on |
|  | Seam Colors ("Seam Colors: On" while on) | `seam_colors` | Any | Instant | Always | Colour every seam between visible patches by continuity: G2 green, G1 yellow, G0 red, open magenta. Updates as you edit |
|  | Curvature Comb ("Curvature Comb: On" while on) | `curvature_comb` | Any | Instant | Always | Show curvature combs along patch iso-curves and along curves: the teeth point away from the centre of curvature, longer means more curved. A smooth envelope means smooth curvature; a jump at a seam or a curve's control point means G1 or worse there |
|  | Curvature Map ("Curvature Map: On" while on) | `curvature_map` | Any | Instant | Always | Colour the patches by curvature. Gaussian: red dome, green flat or cylindrical, blue saddle. Mean: red bends towards the patch normal, blue away |
|  | Control Points ("Control Points: On" while on) | `control_points` | Any | Instant | Always | Show a patch's control points: orange are pinned by its seams (G0 one row, G1 two, G2 three from the edge), cyan are free to edit |
|  | Panel Gap ("Panel Gap: On" while on) | `panel_gap` | Any | Instant | Always | Show the clearance between facing edges of neighbouring panels: green where the gap is within tolerance of the target, orange where it is off |
|  | Even Gap | `even_gap` | Object | Instant | Panel Gap is on | Move the active panel's edge so the gap to the other selected panel is the Target all along (and the two sit level). The active panel keeps following the other one when it moves |
|  | (icon only) Even Gap | `even_gap` | Object | Instant | Panel Gap is on | Move the active panel's edge so the gap to the other selected panel is the Target all along (and the two sit level). The active panel keeps following the other one when it moves |
|  | Check Continuity | `check_continuity` | Object | Instant | Always | Measure gap, normal angle and curvature jump on seams between the selected patches (all visible patches when fewer than two are selected). The worst seams come first; the arrow button next to one jumps to it |
|  | (icon only) Go to Seam | `seam_jump` | Object | Instant | One per row of results | Select the two patches of this seam and bring them into view |
|  | Diagnose | `diagnose` | Object | Instant | Always | Look for quality problems among the selected patches (all visible ones when fewer than two are selected): seams weaker than their recipe asks for, kinks, and wavy patches whose curvature changes sign or bumps. Worst first, each with a suggestion |
|  | (icon only) Intended | `diagnose_accept` | Any | Instant | One per row of results | Mark this finding as intended (a crease, a tumblehome): Diagnose stops listing it. The mark is kept on the patch |
|  | (icon only) Clear Intended Marks | `diagnose_reset` | Any | Instant | Some Diagnose findings are marked as intended | Forget the findings marked as intended on the selected patches (all visible patches when none are selected), so Diagnose lists them again |

## Output

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | To Mesh | `to_mesh` | Object | Instant | Always | Create a mesh of the selected surfaces at the given resolution, welded into one object by default |

## Help

| Group | Button | Operator | Mode | Type | Shown | Description |
|---|---|---|---|---|---|---|
|  | Copy Bug Report | `copy_report` | Any | Instant | Always | Copy versions, settings and the selected patches' recipes and seams to the clipboard, to paste into a bug report |

## Menus

| Where | Button | Operator | Mode | Type |
|---|---|---|---|---|
| 3D Viewport → Add → Surface (Object Mode) | Add Patch | `add_patch` | Object | Instant |
| 3D Viewport → Add → Surface (Object Mode) | Add Curve Grid | `add_curve_grid` | Object | Instant |
| Curve Edit Mode → right-click menu | Slide Points | `slide_curve_points` | Curve Edit | Viewport |
| Curve Edit Mode → right-click menu | Dissolve Points | `dissolve_curve_points` | Curve Edit | Instant |
| Curve Edit Mode → right-click menu | Split Points | `split_curve_points` | Curve Edit | Instant |
| Curve Edit Mode → right-click menu | Constrained Move | `constrained_move` | Curve Edit | Viewport |
| Curve Edit Mode → right-click menu | Make G2 | `make_g2` | Object / Edit | Instant |
| Curve Edit Mode → right-click menu | Refit Curve | `refit_curve` | Object / Edit | Instant |
| Curve Edit Mode → right-click menu | Attach Curve Ends | `attach_curve_ends` | Object / Edit | Instant |
| Curve Edit Mode → right-click menu | Curve Fillet | `curve_fillet` | Object / Edit | Instant |
| Curve Edit Mode → right-click menu | Extend Curve | `extend_curve` | Object / Edit | Instant |
| Curve Edit Mode → right-click menu | Curve Pull | `curve_pull` | Object / Edit | Viewport |
| Curve Edit Mode → right-click menu | Curve Points | `curve_points` | Object / Edit | Viewport |

## Not in a panel or menu

Called from inside other tools, or shown as a button within a row of results.

| Operator | Name | Description |
|---|---|---|
| (none: every operator is in a panel or menu) | | |

Total: 80 operators (80 in panels and menus)
