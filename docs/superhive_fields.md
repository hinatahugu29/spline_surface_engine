# Superhive 登録フォームの入力内容

## Primary Information

**Product Name**
```
Spline Surface
```

**Slug / URL**
```
spline-surface
```

**Price in US Dollars**
```
12.00
```
2026-12 に 100 本を超えたので、アーリーバード（最初の 50 本 $5）を終えて $12 に。合計 200 本までこの価格、
そこで次の価格（$15〜20 くらい）を考える。自動では切り替わらないので手で変える。
上げるときは superhive_page.html の「price」の箱（お礼と「200 本まで」の文）も書き換える。

**Include SUPPORT Period**
（任意）

**Social Media Excerpt**（225 文字以内）
```
Build smooth, car-body-style surfaces in Blender 5.x from curves, no NURBS knowledge needed. Join patches at G1/G2, check seams with Zebra and Seam Colors, and export one welded mesh.
```

## 製品ファイル
`py tools/build_zip.py` で作る `dist/spline_surface-x.y.z.zip` だけを上げる（文書とサンプルは同梱しない。説明書は GitHub Pages、サンプルは GitHub の `samples/` にあり、superhive_page.html の「What is included」でそう案内している）。

## Product Page Description
`docs/superhive_page.html` の中身を、エディタの `</>`（コードビュー）に貼り付ける。
先に `docs/images/` の hero_zebra / seam_colors / follow_arrows / body_zebra / diagnose を
画像ボタンでアップロードし、`<img src="...">` をアップロード先の URL に差し替える。

## Tags（12 個まで）
```
nurbs, surface modeling, hard surface, car modeling, automotive, class a surface, curves, zebra, continuity, g2, product design, modeling tools
```

## Software Info
- **Minimum Blender Version**: 5.0
- **Blender Version Tested Up To**: 5.3（自動テストは 5.0 と 5.3、実機確認は Windows の 5.3）
- **Render Engine**: Cycles、Eevee（To Mesh の結果は普通のメッシュなので、どちらでもそのまま描ける。サンプル .blend も同じ）

## Documentation
`docs/superhive_documentation.html` を `</>` に貼り付ける（インストール、考え方、作例、確かめ方、キー、困ったとき、制約、不具合報告）。

## FAQ（Question / Answer）
1. **Do I need to know NURBS?**
   No. You draw curves or start from a preset, and the add-on builds and joins the surfaces. G0 / G1 / G2 are explained in the documentation, and Seam Colors shows them in colour.
2. **Which Blender versions does it support?**
   Blender 5.0 or later. It is tested with 5.0 and 5.3. Older versions (4.x) are not supported.
3. **Can I export to CAD (IGES / STEP)?**
   No. The patches are Blender NURBS surfaces, and To Mesh turns them into one welded mesh for rendering, games or export to other 3D software. It is not a manufacturing-grade CAD tool.
4. **Can it cut holes into a surface (trimming)?**
   Not directly. Openings such as windows and lights are built by surrounding them with separate patches; the documentation shows how. This keeps every seam editable and smooth.
5. **What if I edit a patch by hand?**
   It is marked as hand-edited, and Live Update never overwrites it. Press Regenerate when you want the recipe's shape back.
6. **Is it only for cars?**
   No. Anything with smooth, reflective surfaces works: product design, appliances, helmets, boat hulls. It is not meant for sculpting or organic characters.
7. **Do I get updates?**
   Yes. Everyone who buys gets the later updates at no extra cost, whatever price they paid.
8. **I found a bug. What should I send?**
   Press Copy Bug Report in the Help panel and paste the text into a GitHub issue (link in the documentation). A small .blend that shows the problem helps a lot.
9. **Is the source code open?**
   Yes, it is GPL-3.0-or-later, like Blender. Buying supports further development and gets you updates and support.

## 説明書サイト（GitHub Pages）
- 入口：https://hinatahugu29.github.io/spline_surface_engine/
- 英語の説明書：…/en/ 、コマンド一覧：…/en/commands
- `docs/` を main に push すると自動で更新される。英語の説明書（docs/en/index.md）は
  docs/superhive_documentation.html の本文と同じで、ずれるとテストが失敗する。
  コマンド一覧は `py tools/list_commands.py` で日英両方を作り直す。
