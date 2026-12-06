# Spline Surface ロードマップ

車のような滑らかな曲面を、NURBS の慣れなしで作れるようにする Blender 5.x アドオン。
最終出力はメッシュ。操作はボタンとクリック選択が基本で、ギズモは操作が固まってから載せる。

## 現在地（2026-12-07、v0.94.9）

**v0.72.0 を公開候補（Release Candidate）とした。** その後 v0.73〜v0.76 で、内部の整理（下の「v0.73〜v0.76 の整理」）と、Even Gap・Presets の追加・Sweep の Rotate・Diagnose・Fill Hole の角の改善を入れた。v0.77〜v0.82 では、2つ目のサンプル（車体の前半＋キャビン、`tools/build_sample_body.py`）を作って詰まりを拾い、直した（`docs/VALIDATION_body.md`）。v0.82.1〜v0.82.3 では、Blender の画面を開いてランダムに操作を続ける確認で、Undo とファイルの開き直しまわりの不具合（Zebra と Ctrl+Z で落ちる、File → Open で Live Update が止まる、など）を見つけて直した。第1〜第4段階の作業はすべて終わった。公開前の確認も、自動で確かめられるものはすべてテストにした。残りは公開の手続き（アカウントでの操作）と、手で触ったときの感触の確認（`docs/CHECKLIST_hands_on.md`）だけ。

| 段階 | 目的 | 状況 |
|---|---|---|
| 第1段階 v0.41〜 | 実機で固める（基準モデルを通しで作る） | ✅ 完了。基準モデル＝同梱のサンプル（ボンネット＋フェンダー、`tools/build_sample_hood.py`）が最後まで詰まらずに作れる |
| 第2段階 v0.5x | 車体パネルを作る道具（縁と付き方） | ✅ 完了（Flange、Panel Gap、Presets、Blueprints） |
| 第3段階 v0.6x | 開口部と投影 | ✅ 完了（Project Curve。トリムは試作して見送り） |
| 第4段階 v0.7x | 品質と配布 | ✅ 作業は完了（下の「公開の準備」）。公開の手続きが残り |

v0.87〜v0.89.9 では、Fill Hole の Quad Cap（筒の端を5枚で塞ぐ）を足して詰め、原点から遠い所の精度、Split Patch の直後のずれを直した。v0.90 では、カーブを点で別々のカーブに切る Split Points（Curve Points の中では K）を足した（ユーザーからの質問から）。**v0.90.0 は実機で触って概ね問題なしを確認し、Superhive に公開した（2026-12-01）。** v0.90.1 で、Fill Hole の Radial が計算機ごとに違うフタを作っていた問題（CI だけで落ちたテストから発見）を直した。v0.90.2 で、角丸の四角のように、まっすぐな所と丸い所が入れ替わる輪郭の Quad Cap を、その継ぎ目で外側を分ける作り（外側 4m 枚と真ん中 m×m 枚）にした（筒との境目が 2〜6° 折れていた）。v0.90.3 で、そのフタのまっすぐな辺の側の浅いくぼみも、正方形〜2 : 1 では出なくした。3 : 1 以上で残るのは、長い向きにほぼまっすぐな所の 0 のまわりのごく小さな揺れ（深さ 0.05% ほど）だったので、v0.90.4 で Diagnose の波打ちの判定を面全体の曲がり方に対して測るようにした（フタの形を変える方法は、芯の次数・調和関数の芯・極での傾きを一次式にした `polar` などを試して、どれも悪化した）。55° を超える斜め切りで崩れて見えたのは、テスト用の筒そのものが端で折り返していたため（長い筒なら 72° まで問題なし）。Blender 5.3（Steam 版）でも 5 つのテストが通ることを確かめた。**v0.90.4 を Superhive に上げた（2026-12-03）。** 続けて v0.90.5〜v0.91.1 で、公開後の候補を片付けた：Refine・Add Row の後も追従を保つ（v0.90.5、v0.90.8）、B スプラインの基底の使い回しで数倍速く（v0.90.6）、Even Gap のはみ出した部分をなめらかに戻す（v0.90.7）、To Mesh の Separate Extras（v0.91.0）、3枚が付く辺のせいで To Mesh の面の向きが継ぎ目で食い違うのを直した（v0.91.1）、Follow Arrows の弧が視点によってつぶれないように（v0.91.2）。実機の報告から Fillet を2つ直した：1本の辺に並ぶ2本のフィレットの間にレンズ形の角の面ができる（v0.91.3）、フィレットに重ねたフィレットの半径を変えると失敗・段差（v0.91.4）。Fill Hole のとがった角（辺どうしが接して出会う角）の穴を折れ返らずに埋め、その角の点で継ぎ目を誤って約60°と読まないように（v0.92.0、test-07 の3本の筒の股から）、その To Mesh でとがった角に重なった辺・穴ができないように（v0.92.1、test-08）、筒の端どうしを半分ずつ Bridge Edges でつないだときに横の辺がぴったり重なるように（v0.92.2、test-09）。曲がったパイプで内側の角がつぶれないよう、Bridge Edges が途中に置いた中継カーブ（断面）を通れるように（v0.93.0。ユーザーの提案から。v0.93.1 で、選ぶ順を「始まりの辺 → 中継カーブ → 終わりの辺」に。今後：カーブで終わる橋と Loft を同じ流れにまとめる（辺 → カーブ… → Enter、カーブ → カーブ… → Enter））。v0.94.0 で、既にある橋の上をクリックして今の形どおりの中継カーブを入れる Insert Via Curve を足した（ユーザーの提案から。入れた瞬間は形が変わらず、カーブを動かすと付いてくる。Bridge 以外の面に操作カーブを差し込む機能は、仕組みが別になるので見送り）。v0.94.1 で、中継カーブを消すと橋がそのカーブなしで作り直されるように（前は「Via curves missing」で止まった）。v0.94.2 で、拡大・移動した面に Flange をかけて左下のパネルで値を動かすと、折り目が丸められなかった不具合を直した（取り消しの直後は行列が単位行列のままだった。どの道具も実行の前に行列を最新にする）。v0.94.3 で、Fill Hole のモード中に L で Layout を切り替えられるように（前回の Quad Cap が残ると、四角い穴が埋まらなかった）。v0.94.4 で、Fill Hole のカーブの辺が両端の辺から向きを受け取るように（十字に交わるパイプを上下2つの Fill Hole で埋めると、股で 88° 折れていた）。v0.94.5 で、中心点で分けた Fill Hole の内側をならし、縁に沿ったシワをなくした。v0.94.6 で、To Mesh したパイプの端と Fill Hole の継ぎ目が黒い線になる不具合を直した（半分ずつ接する辺を、面の向きをそろえるときに見ていなかった）。v0.94.7 で、凹んだ角のある穴を角から2つに切り分けて埋めるように（L 字の穴が凹んだ角で折り返していた）。v0.94.8 で、中心点の高さを周りの面の曲がり方から決めるように（ドームにあけた穴が 8.5% 盛り上がっていた）。v0.94.9 で、直角の角では辺の傾きを写す列の届く長さを隣の辺に合わせるように（太さ違い・60° の股の近くが波打っていた）。「公開後の候補」で残っているのは、使う人の使い方を聞いてから決めるもの（シーン複製の自動の付け直し、相互の追従）。形の質で残っているのは、すぐ下の「未解決の課題」にまとめた。

## 未解決の課題（2026-12-07、v0.94.9 の時点）

区切りとして、ここまでで分かっている残りを並べる。上ほど先に手を付けたいもの。

### 人の作業

| 課題 | 内容 |
|---|---|
| 公開の手続き | 上の「公開の準備」のとおり（Blender Extensions への登録、マニフェストの `website`） |

### Fill Hole のベンチで見えた弱点（v0.94.6、`tools/fill_bench.py`）

| 穴 | 数値 | 内容 |
|---|---|---|
| ~~`cylinder_l_shape`（L 字の穴、凹んだ角あり）~~ | 法線のずれ 88.6° → 0.53°、さざ波 16万 → 1.5 | v0.94.7 で解決：凹んだ角から二等分の向きに切って、2枚で埋める |
| ~~`dome_pentagon`（ドームにあけた5角形）~~ | 元の面からのずれ 8.5% → 0.6% | v0.94.8 で解決：中心点を、辺の接線でなく曲がり方まで含めた向きで狙う |
| ~~`y_60`、`cross_unequal`（60° の Y 字、太さ違いの十字）~~ | さざ波 10.0 → 3.9、10.1 → 2.5（同じ太さの十字も 3.1 → 2.5） | v0.94.9 で解決：直角の角で、パイプの列が短い股の辺を通り越していた。届く長さを隣の辺に合わせる |
| `saddle_hexagon`（鞍形の6角形） | ずれ 1.0% → 0.72%（v0.94.8） | 小さいが、4辺（0.03%）に比べると大きい |

### Fill Hole：箱の角（3本のフィレットが集まる穴）で分かったこと（v0.94.9）

ベンチに `corner_unequal`（半径 0.3・0.5・0.8）と `corner_short_setback`（止める距離 0.6、半径 0.5）を足した。Layout は Grid（Auto が選ぶもの）が一番良く、Radial は継ぎ目が 1〜170° 折れる。短く止めた角では中心のまわりの曲がりがきつく（平均曲率 8.5、フィレットは 1）、To Mesh の法線が 6.8° ずれる。

- 中心は3本のフィレットの稜線が出会う点（マイター）に置かれている。そこでは3本の稜線の法線がばらばらなので、中心のまわりで面が急に曲がる。
- 中心を内側へ寄せる案を2つ試した（辺の法線のばらつきに比例して寄せる／中心で水平に着く曲線の高さにする）。どちらも短く止めた角で継ぎ目が壊れ（54.7°）、普通の角でも法線のずれが増えたので見送った。
- 残る手は、中心まわりの面を1枚ずつでなく、まとめて1つの最適化で解くこと（xNURBS の考え方。辺の G1 の条件を同じ計算に入れる）。

### Fill Hole の Quad Cap（形の質）

数値は `tests/test_core.py` の `_tube_ring` の筒で測ったもの。Diagnose の基準は、角度 0.1° を超えると G0、曲率の差 2% を超えると G1。

| 課題 | 内容 | 手がかり |
|---|---|---|
| 細長い楕円の真ん中の1枚 | ✅ 直さないことにした（2026-12-03）：4 : 1 で、中心を通る線の曲率が端より 15% 高い（なめらかな山が1つ）のは、細長い楕円にかぶせたドーム（楕円体）そのものの性質で、波打ちではない。Diagnose も 2.5 : 1・4 : 1・6 : 1 のフタで何も出さない | 形を変えたくなったら F の芯の当てはめる範囲（`CORE_FIT_LO`）で調整できる |
| 角の丸みがごく小さい角丸の四角 | 角の半径が短い辺の 1 割ほど（r=0.1）だと、外側8枚のうち長い辺の2枚に Diagnose の「extra curvature bump」が1つ出る（1.5 : 1 で測定。r≥0.15 では出ない）。長い辺に沿う線の曲がり方が、辺の両端の少し内側でいちばん強くなり、角との継ぎ目に向かってわずかに弱まる。筒との境目は G2 のまま | なめらかにした輪郭の調和（`JUMP_HARMONICS`）が、短い丸みに対して粗いため。14〜24 に増やすとこの山は消えるが、3 : 1 や 6 : 1 の細長い四角でフタの中の継ぎ目が G0 になる（2〜8 本）ので、10 のまま（2026-12-03 に試した）。輪郭の長さだけでなく曲がりも数えて、丸い所に角度を多めに割り振る作りなら両立できるかもしれない |
| 古いフタの形 | v0.89.4〜v0.90.3 の修正で、Quad Cap のフタは作り直すと形が少し変わる（前の版で作ったフタも、Regenerate や元の面の移動で新しい作り方になる。枚数が変わる場合は作り直さずにそのまま残し、Fill Hole をやり直すよう知らせる） | 意図どおり（より正確になる方向）。気になる人向けに更新履歴に書いてある |

### Fill Hole の Grid（3辺以上の穴、形の質）

| 課題 | 内容 | 手がかり |
|---|---|---|
| 車体のサンプルの前の角のフタ | `Hood_ext_fill`（3枚）に Diagnose の「curvature changes sign」が 1〜2 回出る（`.002` では辺に沿う線の曲率が +1.9 → −2.1 → +1.7、その面の最大は 3.1）。2026-12-03 に、内側を Fair（辺から3列・4列を固定）しても消えないことを確かめた。測ると、`.001` と `.002` は辺そのもの（u=0 の線）の曲率が同じ所で符号を変えていた：周りの面の辺の形がそうなっていて、G2 で合わせる以上フタにも入る（仕様）。`Hood_ext` 側の `Hood_ext_fill` だけは、辺はほぼ平らなのに、真ん中の線の端（3枚が集まる中心の近く）で −2.0 → +11.9 と跳ねる | 残るのは `Hood_ext_fill` の中心の近く。Grid の中心で面どうしが G1 までしか合わない（「残っている近似」）ことの表れとみられる。直すなら、Quad Cap と同じく内側をドームに当てはめる作りを Grid にも入れる |

### 公開の準備

| 項目 | 状況 |
|---|---|
| ライセンス | ✅ GPL-3.0-or-later。`LICENSE` をリポジトリ・ZIP・Booth 一式に同梱（v0.69.0） |
| Blender Extensions の要件 | ✅ マニフェストに copyright と権限（clipboard：Copy Bug Report、files：Blueprints の画像読み込み）。`blender --command extension validate` と `extension build` が通り、別の設定フォルダに入れて有効化できることを確認。外部への通信・`sys.path` の書き換え・同梱バイナリなし |
| 説明書・機能一覧・作業の流れ・更新履歴 | ✅ `docs/` |
| 不具合報告の導線 | ✅ Copy Bug Report、Issue の雛形 |
| サンプル .blend | ✅ 2つ。ボンネット＋フェンダー（`tools/build_sample_hood.py`）と車体の前半＋キャビン（`tools/build_sample_body.py`）。どちらもスクリプトで毎回同じ手順で作り直せて、開いて全体を作り直しても失敗ゼロ。Booth 一式に両方入る |
| 掲載用のスクリーンショット | ✅ `docs/images/`（Zebra、Seam Colors、Follow Arrows、To Mesh、パネル全体、車体の Zebra、Diagnose）。`tools/take_screenshots.py` がサンプルから撮り直す（v0.82.0 で現行版に更新）。README に掲載 |
| 自動テスト | ✅ 6本。`tests/test_core.py`（計算）、`tests/test_blender.py`（Blender、バックグラウンド）、`tests/test_gui.py`（画面つき：本物の Undo／Redo、名前の変更、大きな移動、点の数が変わる作り直し）、`tests/test_gui_modal.py`（画面つき、マウスとキーのイベントを再現：Fillet・Flange・Fill Hole・Esc）、`tests/test_sample.py`（ボンネットのサンプルを開いて全体を作り直し、継ぎ目の角度と To Mesh の結果を検査）、`tests/test_body.py`（車体のサンプルで同じこと、加えて Even Gap の追従や Diagnose の印）。走らせ方は各ファイルの先頭、まとめては `py tools/run_tests.py` |
| 公開前の確認（下の6項目） | ✅ 6項目とも自動テストで確認（v0.70.1） |
| シーンを複製するアドオンとの併用 | ✅ Blender の Scene > Full Copy（シーンを複製するアドオンが使う仕組み）で再現して確認。複製した面が元のシーンのカーブを読み続ける問題が見つかり、Group 欄に **Use This Scene's Copies** を追加（v0.70.1）。Shot Manager 本体での確認は、このPCに入っていないため未 |
| 手で触ったときの感触 | ✅ v0.90.0 で実機確認、概ね問題なし（2026-12-01）。ドラッグ中の追従の滑らかさ、パネルの見え方の好みなど、感じ方の確認。自動テストでは結果しか確かめられない。項目は `docs/CHECKLIST_hands_on.md` |
| 公開の手続き | 🔶 Superhive は v0.90.0 を公開（2026-12-01）、v0.92.2 に更新済み（2026-12-05。価格 $12 も反映。製品ファイルはアドオンの ZIP だけ。ページの画像はアップロード済み）。販売は 100 本を超え（2026-12）、アーリーバード（最初の 50 本 $5）を終えて $12（合計 200 本まで。そこで次の価格を考える）。Booth は今後更新しない。残りは Blender Extensions への登録（アカウント）。文面（`docs/booth_description.txt`、`docs/superhive_page.html`）は最新の機能・更新履歴・画像に合わせ済み。画像は `docs/images/` からアップロードする。マニフェストの `website` は、公開するページが決まったら入れる |

### 公開前の確認と、それを確かめるテスト

| 確認すること | テスト |
|---|---|
| 1. 元を動かすとつながった面が付いてくる。Ctrl+Z／Ctrl+Shift+Z で行き来しても崩れない | `test_gui.py`（カーブの移動 → Undo → Redo、各段階で全部の面がレシピどおり） |
| 2. Match Edge の相手を大きく動かしても付いてくる。追従の一覧で連続性を変える・解除する | `test_gui.py`（高さ +2 の移動）、`test_blender.py`（match_links_far_move） |
| 3. Follow Arrows の範囲の切り替え | `test_blender.py`（follow_map_checks：Selected／Group／All と状態の色） |
| 4. Add Row → 作った面が作り直される。Ctrl+Z 2回で Add Row の前に戻る | `test_gui.py`（Undo 1回・2回、Redo 2回で全部の面が有効） |
| 5. Fillet・Flange・Fill Hole のクリック操作（クリック、Enter、ホイール、C キー、Esc） | `test_gui_modal.py`（画面上の継ぎ目・辺の位置にイベントを送る） |
| 6. To Mesh の結果に穴や裏返りがない | `test_sample.py`（境界はボディの外周1周のみ、向きの食い違い・非多様体・つぶれた面が 0） |

### v0.73〜v0.76 の整理

| 項目 | 内容 |
|---|---|
| テストの一括実行 | `py tools/run_tests.py`（5本、`--no-gui` で画面つきを除く。Blender は環境変数 `BLENDER` か既定の場所） |
| CI | `.github/workflows/tests.yml`：計算のテストと、Blender 5.0 のバックグラウンドのテスト（blender、sample、body）。push のたびに GitHub で走る |
| Fill Hole のベンチ | `py tools/fill_bench.py`：15の穴（パイプの十字・T字・Y字、箱の角、鞍形・ドーム・円筒の穴）を埋めて測り、`bench/fill/report.html` にまとめる。基準は `tools/fill_bench_baseline.json`（v0.94.6 で記録） |
| 形の回帰チェック | `tests/sample_snapshot.json`：サンプルを作り直した制御点を記録と比べる。形を変える修正のあとは `-- --update` で書き直す |
| `rebuild.py` | 作り直しの計算と、作り方の登録（`@recipe("name")`）。新しい種類の面は登録だけで Live Update・Regenerate に乗る |
| 分割 | `operators.py` → `creating.py`・`matching.py`・`extending.py`・`holefill.py`。`live.py` → `graph.py`（依存関係）・`links.py`（連続性と追従の変更）・`live.py`（作り直しとハンドラ） |

## カーブ編集（v0.83〜）

面の道具がそろったあと、「カーブ系は？」という声が増えた。このアドオンの中でのカーブに限らず、Blender のベジェ編集そのものの扱いにくさ（点とハンドルしかつかめない、形を保ったまま点を足す・消す・ずらす手段がない、意味のある方向に動かせない、G2 を保てない）を埋める。面がなくてもふつうのベジェカーブに使え、面と連動する部分（端の条件、網、Live Update）はその上に重ねる。

| 段階 | 内容 | 状況 |
|---|---|---|
| A 点の構成を変える（形は保つ） | Curve Points（クリックで足す・ドラッグで滑らせる・Ctrl+クリックで消す、モーダル）、編集モードの Slide Points・Dissolve Points | ✅ v0.83.0 |
| B 形を変える | Curve Pull（曲線上のどこでもつかんで引く。範囲・減衰・方向、端の固定、網の交点も付いてくる。P でカーブ自身の平面に固定） | ✅ v0.83.0 |
| B' 意味のある向きに動かす | Constrained Move（編集モード。接線・法線方向、ハンドルの長さだけ、G2 を保つ） | ✅ v0.84.0 |
| C 整える | Refit Curve（形を保って点を減らす）、Make G2（ハンドルの長さで曲率をそろえる。全部の点をまとめて解く）、Fair Curves（既存） | ✅ v0.84.0 |
| D つなぐ・条件 | Attach Curve Ends（端をほかのカーブの端に G0/G1/G2 で、面に沿う／面から立ち上がる向きで）、端を辺やカーブの上に乗せて滑らせる（Curve Points） | ✅ v0.85.0 |
| E 作る | Two-View Curve（2方向の図から 3D カーブ）、Curve Fillet、Offset Curve、Extend Curve | ✅ v0.86.0 |
| F 見る | Point Continuity（点ごとの G2／G1／角の色）、曲率の櫛の追従を速く（0.15 秒） | ✅ v0.85.0 |

## 方針

- **機能を足すより、実際に1つのものを作って詰まりを拾う**。機能の網羅は一段落した
- 計算は `core/`（Blender 非依存）に置いて単体テストを書く。Blender 側は `test_blender.py`／`test_gui.py` と実機確認で補う
- 設計の原則（下）は変えない
- **Live Update は Blender の更新ハンドラの中で制御点を動かすだけにする**。データの作り替え（点の数が変わる作り直し）はタイマーで行い、Undo の区切りを足す（v0.69.1）。ハンドラの中で作ったデータは Undo の記録に入らず、Undo すると面が空になったり Blender が落ちたりする

## 設計の原則

| 用途 | 方式 |
|---|---|
| 一発で結果が決まる処理 | ボタン（Operator）。Undo できれば足りる |
| ドラッグしながら形を見て決める | モーダル（pick.ModalPicker）。開始〜確定〜Esc 取消 |
| 制御点を選んで動かす | 制御メッシュ＋Blender 標準の G/R/S |
| 状態の表示 | GPU オーバーレイ（描画のみ） |
| 作った後の値の直接ドラッグ | ギズモ（レシピの値を書き換えて作り直す） |

## できていること（v0.90.5）

| 分類 | 機能 |
|---|---|
| 作る | Add Patch（Plane / Arc / Dome）、Presets（Hood／Roof／Door／Trunk／Bumper／Hood + Fender／Roof + Side）、Blueprints（下絵）、Line / Arc（境界用のカーブ）、Coons、Loft（Extra Rows）、Curve Network（＋ Add Curve Grid、Network Check、Move Crossing、Fair Curves）、Snap Ends、Project Curve |
| 伸ばす・つなぐ | Extend Edge、Bridge Edges、Sweep（Straight、Target、Rotate）、Match Edge（G0/G1/G2、Spread、大きく動かしても切れない追従）、Corner Fill、Fill Hole（3辺以上、カーブ混在、G0 は平らなフタ、まっすぐ続く辺は1辺に。筒の端は Quad Cap：極なし、筒と G2、角丸の四角は曲がり方の変わり目で分ける）、Flange（Outside、Edit Flange）、Fillet（複数の継ぎ目、トリム、コーナーパッチ、半径の変更）、Split Patch（追従の指定を引き継ぐ）、Duplicate Edge as Curve（辺・等パラメータ線をカーブに。Shift+クリックで複数）、Offset Surface、Continuity の後からの変更 |
| カーブ | Curve Pull、Curve Points（足す・滑らせる・消す・K で切る）、Slide／Dissolve／Split Points、Constrained Move、Make G2、Refit Curve、Attach Curve Ends、Point Continuity、Two-View Curve、Curve Fillet、Offset Curve、Extend Curve |
| まとめて扱う | Live Update、Linked Edit、Edge Chain、Merge Patches、Cage、Mirror Group（Scope、Unlink、Remove）、Select／Regenerate Group、Follow Arrows／List Links（追従関係の表示） |
| 面の内側の編集 | Soft Pull（起点：点／線／制御点、減衰5種、連続ストローク）、Control Mesh、Fair、Refine・Add Row（作り方の記録を持つ面は付いていったまま）、Origin to Center（All）、Align Normals、Flip Normals |
| 確認 | Zebra（Width、Soft）、Seam Colors、Curvature Comb、Curvature Map、Control Points、Check Continuity（悪い順、ジャンプ、辺の一部だけで接する継ぎ目も）、Diagnose（直し方の案つき、意図どおりの印）、Panel Gap と Even Gap |
| ギズモ | Extend の長さ、Offset Surface の距離、Fillet の半径 |
| 出力 | To Mesh（均一な密度、T 字頂点の接続と溶接、四角形化、Curve Detail、面の向きの統一、3枚以上が付く辺の印）、Trim to Mesh（見た目の確認用の試作） |
| 基盤 | 複数スパンの NURBS、面ごとの作り方の記録（レシピ）と Regenerate、手で直した面の検出、名前の変更の追従、Undo／Redo 後の同期、原点から遠い所の精度（面の原点を面の中心に）、Copy Bug Report |

## 公開後の候補（v0.7x〜、必要になったら）

公開後は、使った人から出た詰まりを最優先にする。それまでの候補：

| 候補 | 内容 |
|---|---|
| シーン複製の自動の付け直し | 今は Group 欄のボタンで付け直す。複製を見つけたら自動で付け直すかは、使い方を聞いてから |
| 相互の追従 | Match Edge の追従は一方向のみ（相互にするとループで両方作り直されない）。両側を同時に合わせる仕組みが要るかは使ってから |
| Follow Arrows の弧 | ✅ v0.91.2：弧は描くたびに、その視点から見て横に（面の表の側へ）膨らむ。真上に重なる面（Offset など）への弧も、どの向きから見ても線につぶれない |
| To Mesh で3枚が付く辺 | ✅ v0.91.0：Separate Extras（既定はオフ）で、3枚以上が付く辺ごとに、いちばん小さい面から順に、どの辺も2枚になるまで2つ目のメッシュに分ける（車体のサンプルではモール1枚。本体は多様体に） |
| Even Gap のはみ出した部分 | ✅ v0.90.7：向かい合わない部分は、そろえた部分の動きを引き継いで端へ向かってなめらかに戻る（3次の Hermite で、境目の動きとその変化の割合を引き継ぐ）。ゆるく留めるだけだったときは、車体のサンプルのドアの縁がフェンダーより先で 13・2・5・3 mm と波打ち、そろえた部分の4倍曲がっていた（今は 25 → 0.4 mm と単調、曲がりは半分） |
| Refine・Add Row と追従 | ✅ v0.90.5：作り方の記録を持つ面では、Refine・Add Row を記録に足し、作り直すたびに最後にかけ直す（元の面・Match Edge・Even Gap に付いていったまま）。Match Edge は、片方を Refine した相手とも合わせる（細かい側のノットに合わせる。厳密）。v0.90.8：点の数が入れ子にならないとき（片方だけ Add Row）は、付いていく面の辺を相手の点の数で引き直して合わせる（形がわずかに動く。Add Row 自身と同じ近似）。次数が違う辺どうしだけは、これまでどおり断る |
| 操作が続いたときの重さ | ✅ v0.90.6 で測って速くした：車体のサンプルを一から作る（36枚、Fillet・Even Gap・Split・Mirror・To Mesh まで）のが 17.5 秒 → 4.3 秒。B スプラインの基底を同じパラメータで何万回も作り直していたのを使い回すようにした（4万7千回、時間の 3/4）。Quad Cap は 0.4〜0.9 秒 → 0.3〜0.5 秒。テストも core 61 → 30 秒、blender 96 → 63 秒。残りの大きな所は、継ぎ目を探す find_shared_edge（全部の組み合わせ）と To Mesh の分割数の計算 |

### 残っている近似（必要になったら）
- Fillet：切り詰める量は継ぎ目全体で一定（角度が辺に沿って大きく変わる形では近似）
- Fill Hole の角：端点付近では曲率（G2）が崩れる。v0.76 で角の付近は接平面（G1）を優先するようにし、法線のずれは 0.55° → 0.07° 前後（G1 判定）になった。曲率まで合わせるには角のねじれの整合が要る
- Fill Hole の Quad Cap：筒との境目も内側の境目も G2（v0.89.8 で、急な斜め切りや曲がりながら細くなる筒の内側も G2 に）。輪郭は長さで4等分した位置で切るので、本当の角がある輪郭や、カーブと辺が混ざった輪郭には使えない（Radial になる）。筒そのものが四つ割りの継ぎ目で少し折れていると、なめらかなフタはその両側の傾きの間を通るので、筒との境目に折れの半分ずつの角度が残る（なめらかな筒なら 8 : 1 の楕円でも 0.04° 以下、Diagnose は何も出さない）
- Fill Hole：4辺以外の穴は、中心で面どうしが G1（v0.81。それまでは中心の付近で最大 1° 程度折れていた）。曲率（G2）は中心の付近で合わない
- 2本だけ丸めた角：端の形は両方の弧のずれを足し合わせた近似。元の面が曲面だと、角の端のごく近くで G2 がわずかに崩れることがある

## 遠い目標（案）

| 目標 | 内容 | 前提 |
|---|---|---|
| 車体1台を通しで作る | 左右対称の車体全体（ボディ、パネル、開口部）をこのアドオンだけで作る。製品として見せられる作例にする | 公開後の詰まりの解消 |
| 真の NURBS 出力 | メッシュではなく、STEP / IGES などに書き出す。CAD や他ツールにつなげる | 内部の NURBS 表現の整理、トリムの扱い |
| 履歴つきの編集 | レシピをたどって、上流の境界を動かすと全体が作り直される。いまの Live Update を全体に広げ、手動修正との共存ルールを決める | レシピの網羅、手で直した面の扱い |
| スケッチから面へ | 下絵の上に描いたカーブから、ネットワークと面を自動で提案する | Curve Network の判定の頑健化 |
| 品質の自動診断 | 継ぎ目の連続性、曲率の跳び、反射線の乱れを自動で見つけて直し方を提案する（Class-A 的な基準） | 解析機能の拡充 |
| Geometry Nodes 連携 | 面や制御点を Geometry Nodes から読める形で出し、パラメトリックなバリエーションを作れるようにする | 出力形式の整理 |

## これまでの経過

細かな内容は `docs/CHANGELOG.md` とコミットログ。

| 版 | 内容 |
|---|---|
| v0.13〜v0.21 | Mirror、Split、5辺以上・カーブ混在の穴埋め、Seam Colors と Offset、Curve Network、Fill Hole の Radial、Linked Edit / Edge Chain / Merge |
| v0.24〜v0.27 | 面の内側の編集：ロック領域（G0/G1/G2 で 1〜3 列を固定）、Soft Pull、Control Mesh、Fair と Refine |
| v0.28〜v0.35 | Fillet（1クリックで選び、半径分トリムして G1/G2 でつなぐ。複数の継ぎ目、コーナーパッチ）、Curvature Comb / Map、Soft Pull の拡張、ギズモ、To Mesh の T 字頂点の接続 |
| v0.36〜v0.40 | 整理（Fillet を `filleting.py` へ、`tools/build_zip.py`）、Network Check、Fillet のやり直しと半径ギズモ、Move Crossing・Fair Curves、Add Boundary Curve（Line / Arc） |
| v0.40.3〜v0.40.5 | Fill Hole の自由カーブの端の向き（59° → 0°）、曲率表示の差分更新（面40枚で 0.62 秒 → 0.03 秒）、2本だけ丸めた角のマイター |
| v0.41 | Flange（辺から壁を立ち上げ、折れ目を Fillet で丸める） |
| v0.42〜v0.45 | Panel Gap（測定と表示）、Presets、Blueprints、Project Curve |
| v0.46 | Trim の試作。パッチにトリムを持たせるのは To Mesh の再設計に近く見送り。窓・ライトは別パッチで囲む組み方（マニュアルの作例 C） |
| v0.47 | To Mesh の四角形化 |
| v0.48〜v0.50 | Zebra の Width／Soft、連続性レポート（悪い順、ジャンプ）、Live Update の軽量化（グラフのキャッシュ、同じ形で止める） |
| v0.51〜v0.57 | Loft の Extra Rows、Add Row、Mirror の Scope、Flange Outside、Copy Bug Report、Mirror の Unlink / Remove、面の原点を保つ・Origin to Center |
| v0.58〜v0.61 | Sweep（Straight、Target） |
| v0.60〜v0.62 | 面の向き（Align Normals、作った面と To Mesh の向きをそろえる）、`bridging.py`・`tomesh.py` の分離 |
| v0.63〜v0.64 | To Mesh の Curve Detail、Edit Flange、Fillet の途中失敗で Live Update が止まる不具合の修正、Undo／Redo で作り直しが一歩遅れる問題の修正 |
| v0.65 | 名前を変えた source に追従する。消えた source を知らせる。Undo 後の作り直しで落ちる不具合の修正 |
| v0.66 | Extend・Bridge・Corner Fill の連続性を後から変える |
| v0.67 | Match Edge の追従を切れなくする（合わせた辺の組を記録。それまでは相手が大きさの約10%以上動くと切れていた）。Spread。追従の一覧・変更・解除 |
| v0.68 | Follow Arrows／List Links（追従関係を矢印と一覧で表示。状態の色分け） |
| v0.69 | LICENSE の同梱、マニフェストの権限。Live Update のデータの作り替えをハンドラの外へ移し、Undo すると依存する面が空になって落ちる不具合を修正（v0.68 以前からあった）。`tests/test_gui.py`。ギズモの起動時のエラーの修正 |
| v0.70 | 公開候補。Follow Arrows の Selected 範囲（既定）、サンプルの作り直し、掲載用スクリーンショット、ROADMAP の整理。v0.70.1：Use This Scene's Copies（Full Copy したシーンの面を、そのシーンの複製に付け直す）、公開前の確認をすべて自動テストに（`test_gui_modal.py`、`test_sample.py`）、掲載ページの文面と画像 |
| v0.71 | Duplicate Edge as Curve（面の辺・等パラメータ線を、区間ごとに1点のベジェカーブとして正確に複製。Shift+クリックで複数）。点の多いカーブだと Coons が極端に遅くなるため、面の線をそのまま区間単位で書き出す方式にした |
| v0.72 | Loft をクリックで選ぶ方式に（通す順＝クリック順、Backspace、プレビュー、事前の選択を引き継ぐ）。辺とカーブを選ぶツール（Bridge Edges、Fill Hole、Sweep の Target）に E キーの絞り込み。辺に重なったカーブが選び分けられないという実機での指摘から |
| v0.73〜v0.76 | Even Gap、Presets（Trunk、Roof + Side、Bumper）、Sweep の Rotate、Diagnose、Fill Hole の角を G1 に。内部の整理（`rebuild.py` のレシピ登録、`operators.py`・`live.py` の分割）、テストの一括実行と CI、形の回帰チェック |
| v0.77〜v0.81 | 2つ目のサンプル（車体の前半＋キャビン）で拾った詰まりの修正：一部だけ向かい合う縁の Even Gap、Fill Hole の角のひだ（本当の角の数で埋め、分けた面どうしは中心まで G1）、Split Patch の後の追従、辺の一部だけで接する継ぎ目の測定、Diagnose の「意図どおり」の印、To Mesh の非多様体の印 |
| v0.82 | Seam Colors を Check Continuity・Diagnose と同じ測り方に（フィレットで切り離した2枚を「open」と塗っていた）。掲載用の画像をスクリプトで撮り直し、Booth 一式に車体のサンプル、CI の更新。v0.82.1〜v0.82.3：画面つきのランダム操作で見つけた不具合の修正（Zebra と Ctrl+Z で落ちる、File → Open で Live Update が止まる、開いた直後の最初の変更、操作と作り直しを Ctrl+Z 1回で戻す、何度か Undo すると付いてこなくなる） |
| v0.83 | カーブ編集 A・B：Curve Points（点を足す・滑らせる・消す、どれも形を保つ。カーブ上をドラッグで引く Curve Pull）、編集モードの Slide Points・Dissolve Points。下の「カーブ編集」の段階表を参照 |
| v0.84 | カーブ編集 B'・C：Constrained Move（点自身の向きに動かす・ハンドルの長さだけ・G2 を保つ）、Make G2、Refit Curve |
| v0.85 | カーブ編集 D・F：Attach Curve Ends、端の吸着、Point Continuity、曲率の櫛の追従 |
| v0.86 | カーブ編集 E：Two-View Curve、Curve Fillet、Offset Curve、Extend Curve。カーブ編集の段階表（A〜F）がすべて完了。v0.86.1：Curve Pull の専用ボタン、2点だけのカーブなど動かせる点が近くにないときに引けなかった不具合を修正（つかんだ所に点を足してから引く）。v0.86.2：点の多いカーブで Loft・Coons が極端に遅かった（16点で 39 秒）のを、境界カーブの当てはめの解き方を変えて 0.07 秒に（結果は同じ）。v0.86.3：端の点のドラッグにも軸・平面の拘束 |
| v0.87〜v0.89 | Flip Normals、Loft などの新しい面は視点の側を向く。Fill Hole の Quad Cap（筒の端を、真ん中の1枚と囲む4枚で極なしに塞ぐ。中心の極で To Mesh の結果がつままれる問題への対策。v0.89 で筒との境目を G2 に）。新しい面の原点を面の中心に置き、原点から遠い所の精度を保つ。Split Patch 直後のずれと To Mesh の面積0の面を修正。v0.89.4〜v0.89.9：Quad Cap を細長い楕円・斜め切り・鞍形の筒でも波打たないように、真ん中の面の中心のへこみ、細長い楕円の両端の G0、急な斜め切りの内側の G1 と真ん中のへこみを修正 |
| v0.90 | Split Points：カーブを選んだ点で別々のカーブオブジェクトに切る（形は不変。Curve Points の中では K で印を付けて Enter）。そのカーブから作った面は Split Patch と同じく今の形で固定する |
