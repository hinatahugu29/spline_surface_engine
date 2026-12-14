---
title: User guide
---

# User guide

[Home](../index.md) · [Command list](commands.md)


<p>The same guide, and a list of every button with its tooltip, is on the <a href="https://hinatahugu29.github.io/spline_surface_engine/">documentation site</a>.</p>

<h2>Install</h2>
<ol>
  <li>Download <code>spline_surface-x.y.z.zip</code>. Do not unpack it.</li>
  <li>In Blender: <strong>Edit &gt; Preferences &gt; Add-ons</strong>, open the menu at the top right, choose <strong>Install from Disk</strong> and pick the ZIP.</li>
  <li>In the 3D Viewport press <strong>N</strong>. A <strong>Spline Surface</strong> tab appears in the sidebar.</li>
</ol>
<p>Requires Blender 5.0 or later. Tested with 5.0 and 5.3.</p>

<h2>Key ideas</h2>
<h3>Patches and edges</h3>
<p>Each surface is a <strong>patch</strong>: a Blender NURBS surface shaped by a grid of control points. Its two directions are <strong>U</strong> and <strong>V</strong>, and its four edges are <strong>U0, U1, V0, V1</strong>. When a tool asks you to pick an edge, the edge name is shown as you hover.</p>

<h3>Continuity: G0, G1, G2</h3>
<table>
  <tr><th>Grade</th><th>What matches</th><th>What you see</th></tr>
  <tr><td><strong>G0</strong></td><td>Position</td><td>A visible crease</td></tr>
  <tr><td><strong>G1</strong></td><td>Tangent</td><td>No crease, but reflections change width at the seam</td></tr>
  <tr><td><strong>G2</strong></td><td>Curvature</td><td>Reflections flow through the seam. The target for car body panels</td></tr>
</table>

<h3>Recipes and Live Update</h3>
<ul>
  <li>Every patch the add-on makes remembers how it was made (its <strong>recipe</strong>): which patch, which edge, which settings.</li>
  <li>Move a source patch or curve and everything built from it is rebuilt (<strong>Live Update</strong>, Group panel).</li>
  <li><strong>Regenerate</strong> rebuilds from the recipe at any time. Renaming a source is fine; the recipe follows the new name.</li>
  <li>Some recipe values can be changed afterwards in the <strong>Active Patch</strong> panel at the top of the sidebar (since 0.95.25): make the patch active and type or drag the value. A Flange (its wall or its rounded fold) shows Radius, Angle and Length; a Fillet its Radius; an Extend its Length; an Offset its Distance. What is built on the patch follows. A value that does not fit (a radius too large for the wall) is not taken, and the panel says why.</li>
  <li>One Ctrl+Z undoes a tool together with everything it rebuilt.</li>
</ul>

<h3>Hand-edited patches</h3>
<p>If you move a patch's control points yourself (Edit Mode, or G in Object Mode), the patch is marked <strong>hand-edited</strong> and Live Update never overwrites it. Press Regenerate to go back to the recipe's shape. <strong>Refine</strong> and <strong>Add Row</strong> are kept in the recipe instead, so a patch keeps following its sources and Match Edge / Even Gap links with its new points.</p>

<h3>Locked points</h3>
<p>Tools that shape a patch's inside (Soft Pull, Fair, Control Mesh) never move the control points that hold a seam: 1 row for G0, 2 rows for G1, 3 rows for G2. <strong>Control Points</strong> (Inspect panel) shows them: orange is locked, light blue is free.</p>

<h2>Getting started</h2>
<h3>Example A: join two patches and round the corner</h3>
<ol>
  <li><strong>Add Patch</strong> (Create). In the redo panel at the bottom left, set Shape to <em>Dome</em>.</li>
  <li><strong>Extend Edge</strong> (Grow &amp; Connect), then click an edge. Mouse wheel sets the length, C switches G1 / G2.</li>
  <li>Add a second patch, rotate it and place it near the first patch's edge.</li>
  <li>Select both, with the patch that should move as the active one, and run <strong>Match Edge</strong> at G0. The edges meet with a crease.</li>
  <li><strong>Fillet</strong>: click the seam, press Enter, set the radius with the wheel and click. Both patches are trimmed and a rounded patch fills the gap.</li>
  <li>Turn on <strong>Seam Colors</strong> and <strong>Zebra</strong> (Inspect). Seams should be green (G2) and stripes unbroken.</li>
  <li>Select all patches and press <strong>To Mesh</strong> (Output).</li>
</ol>

<h3>Example B: a surface from a curve network</h3>
<ol>
  <li>Press <strong>+</strong> next to <strong>Curve Network</strong> (Create). A grid of crossing curves appears.</li>
  <li>Turn on <strong>Network Check</strong>. When the panel says <em>ready</em>, the grid can become a surface.</li>
  <li>Shape the curves. <strong>Move Crossing</strong> moves a crossing point with both curves; <strong>Fair Curves</strong> removes wobbles.</li>
  <li>Select all the curves and press <strong>Curve Network</strong>. Each cell becomes a patch, joined at G2 inside.</li>
  <li>From now on, move a curve and the surface follows.</li>
</ol>

<h3>Openings (windows, lights)</h3>
<p>The add-on does not cut holes into a patch. Instead, surround the opening with several patches: draw the panel outline and the opening outline, connect their corners with curves, and build one <strong>Coons</strong> patch per side. <strong>Project Curve</strong> lays a flat outline onto an existing surface. Round the opening's edge with <strong>Flange</strong> or <strong>Fillet</strong>.</p>

<h3>Joining two tube ends (extending a pipe)</h3>
<p>Bridge each half of one end to the matching half of the other: <strong>Bridge Edges</strong> twice, at G2 if you like. The two bridges share the edges between them exactly (since 0.92.2), so the pipe closes and To Mesh welds it. Since 0.95.18 each row of a new bridge reaches as far as a circular arc needs, so the outside of a bend comes out round too (it used to be flat in the middle and sharply bent next to the pipes; a U-turn no longer collapses). Bridges made before keep their shape.</p>
<p>If the pipe bends and its inside corner pinches, give the bridges sections to pass through (since 0.93.0). Duplicate the tube end's two half edges as curves (<strong>Duplicate Edge as Curve</strong>), then move and turn them to the middle of the bend. In <strong>Bridge Edges</strong>, press <strong>V</strong>, then click along the pipe: the start edge, the via curves in order, and the end edge, which finishes the bridge. For each half, use the matching half curve. The bridge stays G1/G2 at both tube ends and passes through the curves in one piece. Move a curve and the bridge follows.</p>
<p>Or start from a bridge you already have: <strong>Insert Via Curve</strong> (since 0.94.0) puts a curve on it where you click, matching the bridge as it is, so nothing moves. Then move, turn, scale or edit the curve and the bridge follows it. On a pipe joined half by half, the other half gets a curve at the same place, with the same origin, so you can turn or scale the two together.</p>
<h3>Closing a tube end</h3>
<p>Click every edge around the open end and press Enter (<strong>Fill Hole</strong>). A smooth outline is closed with a <strong>Quad Cap</strong>: a middle patch and four around it, G2 to the tube all round, with no centre point where the patches pinch together (so To Mesh gives clean quads). Where the outline turns from straight to round (a rounded rectangle, as Curve Fillet makes it), the outer ring is split at each such change, so a rounded rectangle gets 8 around a middle of 2 &times; 2. Tension sets how far the dome bulges; Continuity G0 gives a flat lid. An outline with a real corner, or one that mixes curves and patch edges, is filled with <strong>Radial</strong> instead (one patch per side, meeting at a centre point). To choose the layout yourself, press <strong>L</strong> while picking (Auto, Grid, Radial, Quad Cap; the header shows which). The last one used is remembered, so if a hole won&rsquo;t fill, press L until it says Auto. Where two patch edges are joined by a curve, the fill leaves the curve at the angle those edges give it, so two fills sharing a curve meet smoothly: for pipes crossing, fill the upper and lower half separately. You need not draw those crotch curves (since 0.95.0): click only the pipes&rsquo; end edges and Fill Hole joins the gaps between them with curves that run on from the pipes; the other half finds the same curves, and they follow when a pipe moves. G turns this off. The order you click the edges in does not matter. <strong>Branching tubes</strong> (since 0.95.17): pick the whole ends of three or more tubes (a trunk splitting into two or three, a pipe cross) and Enter fills front and back at once; each end is cut towards its neighbours, wherever the tube's own halves happen to be split (a Y picked half by half as they lay folded up to 89&deg;, now within a degree). Since 0.95.19 a Y whose arms both lie to one side of an arm's end is filled too (one arm's end cut slanting, past the crotch), where it used to be refused; and its half picked by hand no longer folds 90&deg;. A hole with a concave corner (an L) is cut in two from that corner and each half filled on its own, so it does not fold over there.</p>

<h3>Splitting a curve</h3>
<p>To cut a curve into separate curves without changing its shape, use <strong>Split</strong> (Curves panel, Edit Mode; also <strong>Split Points</strong> in the right-click menu): select the points to cut at and press it. Each selected point becomes the end of one piece and the start of the next, and every piece is its own curve object, ready to be an edge for Coons, Curve Network or Fill Hole. The piece with the curve's start keeps its name; the others are copies of it (location, material, bevel, modifiers). A closed curve cut at one point opens there.</p>
<p>Where there is no point yet, run <strong>Curve Points</strong>, hover where to cut and press <strong>K</strong>: a point is added there without changing the shape, and marked. K on a marked point unmarks it. <strong>Enter</strong> makes the cuts; Esc cuts nothing.</p>
<p>Patches made from that curve (Coons, Loft, Curve Network, Fill Hole) are kept exactly as they are (frozen), so they are not rebuilt from the shorter piece. Their names are shown in the status bar; Ctrl+Z brings everything back.</p>

<h2>Checking the result</h2>
<ol>
  <li><strong>Diagnose</strong> with nothing selected: problems worst first, each with a suggested fix. Tick the ones you meant (a deliberate crease) and they stay hidden.</li>
  <li><strong>Seam Colors</strong>: every seam in its grade (G2 green, G1 yellow, G0 red). While you move patches it keeps the last colours and measures again about 0.3 seconds after you stop; only seams of patches that changed are measured again.</li>
  <li><strong>Zebra</strong>: stripes should not break or suddenly change width at a seam.</li>
  <li><strong>Curvature Comb</strong>: the outline of the comb should be smooth. Check curves before building surfaces; it is easier to fix there.</li>
  <li><strong>Check Continuity</strong>: the numbers for each seam, with a button that jumps to it.</li>
  <li>Smooth a patch's inside with <strong>Fair</strong>, shape it locally with <strong>Soft Pull</strong>.</li>
  <li>Measure panel gaps with <strong>Panel Gap</strong> and even them out with <strong>Even Gap</strong>.</li>
</ol>

<h2>Keys in the click tools</h2>
<table>
  <tr><th>Where</th><th>Key</th><th>Does</th></tr>
  <tr><td>Any edge-picking tool</td><td>Wheel</td><td>Length, tension, radius</td></tr>
  <tr><td></td><td>C</td><td>G0 / G1 / G2</td></tr>
  <tr><td></td><td>Esc / right click</td><td>Cancel</td></tr>
  <tr><td>Bridge Edges</td><td>F</td><td>Flip which ends are paired</td></tr>
  <tr><td></td><td>V</td><td>Via curves on or off: then click the start edge, the curves in order, and the end edge</td></tr>
  <tr><td>Sweep</td><td>F / R / S / T</td><td>Start from the other end / rotate with the rail / straight end / where the straight end stops</td></tr>
  <tr><td>Fill Hole</td><td>Enter / L / G</td><td>Fill with the picked edges / layout: Auto, Grid, Radial, Quad Cap (the last one used stays: L back to Auto if a hole won&rsquo;t fill) / close the gaps between the picked edges with curves, on or off</td></tr>
  <tr><td>Loft</td><td>Click / Backspace / Enter</td><td>Pick in order / drop the last / build</td></tr>
  <tr><td>Fillet</td><td>Enter / V / Backspace</td><td>Go to radius / corner patches on or off / back to picking</td></tr>
  <tr><td>Soft Pull</td><td>L / D / T / F</td><td>Point, line or control point / line direction / taper / falloff shape</td></tr>
  <tr><td></td><td>N / X / Y / Z / V</td><td>Pull along normal / an axis / the screen</td></tr>
  <tr><td></td><td>Ctrl+Z / Enter / Esc</td><td>Undo one stroke / confirm / cancel all</td></tr>
  <tr><td>Curve Points</td><td>Click / drag / Ctrl+drag / Ctrl+click</td><td>Add a point / pull or slide / move just that point (with its handles) / remove a point</td></tr>
  <tr><td>Curve Points</td><td>Drag a handle tip / Shift+drag</td><td>Turn and stretch the handle (a smooth point keeps the other in line, a corner moves one) / the other way round</td></tr>
  <tr><td>Curve Points, Soft Pull</td><td>Type a number while dragging / - / Enter</td><td>Move exactly that far (the way you were dragging, or along X / Y / Z) / the other way / keep it (you can let go of the mouse while typing). Not for sliding a point</td></tr>
  <tr><td></td><td>Wheel / F / E / N</td><td>Range / falloff / pin ends / crossing curves follow</td></tr>
  <tr><td></td><td>K / Enter</td><td>Mark a cut under the mouse (again: unmark) / make the cuts and keep the edits</td></tr>
  <tr><td>Constrained Move (Edit Mode)</td><td>N / T / B / H / K</td><td>Normal / tangent / binormal / handle length only / keep G2</td></tr>
</table>

<h2>Troubleshooting</h2>
<table>
  <tr><th>Message or symptom</th><th>What to do</th></tr>
  <tr><td><em>no edge lies close to the reference patch</em></td><td>Match Edge: the edges are too far apart. Move the patches closer or raise Gap Tolerance (Create) for a moment.</td></tr>
  <tr><td>Fillet finds no seam</td><td>The two edges must touch exactly. Run Match Edge at G0 first.</td></tr>
  <tr><td><em>the radius is too large</em></td><td>The radius does not fit the patch. Make it smaller.</td></tr>
  <tr><td><em>boundary loop is not closed</em></td><td>Coons: curve ends do not meet. Use Snap Ends, or raise Gap Tolerance. Blender's own Nurbs Path has Endpoint off by default; use Line / Arc (Create) instead.</td></tr>
  <tr><td>Curve Network: curves do not cross</td><td>Turn on Network Check; missing crossings are drawn in red.</td></tr>
  <tr><td>A patch does not follow Live Update</td><td>It is hand-edited (the panel says so). Regenerate it; your hand edits are lost.</td></tr>
  <tr><td>A patch faces the wrong way (dark with backface culling)</td><td>Select it and press <strong>Flip Normals</strong> (Shape). The flip is kept when the patch is rebuilt. Since 0.95.21 this works on a patch that only bridges are built from too, such as a Flange wall and its rounded fold (a wall made with Outside before 0.95.21 could face away from its patch). For patches that share an edge, <strong>Align Normals</strong> turns them all to match. A new Loft, Coons or Network that touches nothing faces the viewer when it is made.</td></tr>
  <tr><td>Small round patches look faceted after To Mesh</td><td>Raise Curve Detail. For everything else raise Mesh Resolution.</td></tr>
  <tr><td>To Mesh warns <em>not manifold</em></td><td>Three or more patches share one edge (a moulding on a seam). The vertices are in the vertex group <em>non_manifold</em>. Turn on <strong>Separate Extras</strong> (Adjust Last Operation panel) to put the smallest of those patches into a second mesh, so the main one is manifold.</td></tr>
  <tr><td>After Split, <em>Frozen ... patch(es)</em></td><td>Those patches were made from the curve you split. They keep their shape but no longer follow the curve. To rebuild one from curves again, select the curves (all pieces) and make it anew, or undo the split.</td></tr>
  <tr><td><em>the hole now fills with N patches, not M</em></td><td>A Fill Hole made with an older version, or around a hole whose outline changed, now comes out in another number of patches; Regenerate and Live Update leave those patches as they are. Delete them and run Fill Hole on the hole again.</td></tr>
  <tr><td><em>not rebuilt after undo (point count changed)</em></td><td>Select the named patches and press Regenerate.</td></tr>
  <tr><td>Far from the world origin, a G2 seam reads G1 (files made before 0.89.1)</td><td>Press <strong>All</strong> next to <strong>Origin to Center</strong> (Shape). Each patch gets its origin at its centre and is stored precisely again; nothing moves.</td></tr>
</table>

<h2>Limits</h2>
<ul>
  <li>No trimming (cutting holes into a patch). Build openings from separate patches.</li>
  <li>No IGES / STEP export. The output is Blender NURBS surfaces and meshes.</li>
  <li>Fill Hole and corner patches are G1 (not G2) near their corners and centre. Since 0.95.20 the seams between a Fill Hole's own patches are G2 along most of their length. The exception is a Quad Cap on a smooth outline (a tube end): G2 all round.</li>
  <li>Where three fillets meet at a box corner, Fill Hole closes the corner smoothly at its seams, but bends more tightly around its centre than the fillets do; with fillets stopping close to the corner, Zebra shows a ripple there.</li>
  <li>Where a hole's sides meet tangent (a cusp, as between the blends in the crotch of three tubes), Fill Hole keeps the fill from folding over, but a few degrees of kink stay right next to the cusp. To Mesh makes thin faces at the tip and may leave one tiny hole there (fill it with F).</li>
  <li>Move Crossing, Fair Curves, Curve Points and Split work on Bezier curves only (on a NURBS or Poly curve Curve Points says so and stops). Blender's own Set Spline Type changes a NURBS curve's shape a lot when it turns it into Bezier (a curve with few points moves by a quarter of its size or more).</li>
  <li>Supported patches: NURBS surface, Endpoint on, Cyclic off, all weights 1. Everything the add-on makes meets this.</li>
</ul>

<h2>Reporting a bug</h2>
<p>Select the patches involved and press <strong>Copy Bug Report</strong> in the <strong>Help</strong> panel (bottom of the sidebar, collapsed at first). Paste the text into a new issue at <a href="https://github.com/hinatahugu29/spline_surface_engine/issues">GitHub Issues</a>, with what you did and what you expected. A small .blend that shows the problem helps a lot.</p>
