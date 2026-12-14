# Spline Surface

車のボディのような滑らかな曲面を、NURBS に慣れていなくても作れるようにする Blender 5.x 用アドオンです。
面は Blender の NURBS サーフェスで作り、最後にメッシュにして使います。

![Zebra で見たボンネットとフェンダー（同梱のサンプル）](docs/images/hero_zebra.jpg)

| 継ぎ目の連続性（Seam Colors） | 追従関係（Follow Arrows） | メッシュにした結果（To Mesh） |
|---|---|---|
| ![Seam Colors](docs/images/seam_colors.jpg) | ![Follow Arrows](docs/images/follow_arrows.jpg) | ![To Mesh](docs/images/to_mesh.jpg) |

| 2つ目のサンプル（車体の前半＋キャビン） | 品質の診断（Diagnose） |
|---|---|
| ![車体のサンプル](docs/images/body_zebra.jpg) | ![Diagnose](docs/images/diagnose.jpg) |

## インストール
1. `dist/` にある最新の `spline_surface-x.y.z.zip` を用意する
2. Blender の「編集 → プリファレンス → アドオン」の右上メニューから「ディスクからインストール」で ZIP を選ぶ
3. 3D ビューのサイドバー（N キー）に **Spline Surface** タブが出ます

![サイドバーのパネル](docs/images/ui_overview.jpg)

Blender 5.0 以降（Windows の 5.3 で動作確認。自動テストは 5.0 と 5.3 で実行）。

## サンプル
`samples/` に、このアドオンだけで作った見本が2つあります。`hood_fender.blend`（ボンネットとフェンダー）と `body_front_cabin.blend`（車体の前半とキャビン）。`tools/build_sample_hood.py`・`tools/build_sample_body.py` で、毎回同じ手順で作り直せます。

## ライセンス
GNU General Public License v3.0 以降（GPL-3.0-or-later）。個人・商用のどちらの制作にも使えます。作ったモデルの権利は作った方にあります。

## 文書
- [説明書サイト（英語・日本語）](https://hinatahugu29.github.io/spline_surface_engine/)
- [English summary](README_en.md)
- [説明書](docs/MANUAL.md)：考え方、全機能の説明、操作キー、困ったとき、不具合の報告
- [機能一覧](docs/FEATURES.md)：何ができるか、何ができないか、検証の状況
- [コマンド一覧](docs/COMMANDS.md)：画面に出るボタンの全部（パネルの順、出る条件つき。ソースから作成）
- [作業の流れ](docs/WORKFLOWS.md)：目的別に7例の手順
- [更新履歴](docs/CHANGELOG.md)
- [検証の記録](docs/VALIDATION_body.md)：車体の前半＋キャビンを作って見つけたこと
- [手で確かめる項目](docs/CHECKLIST_hands_on.md)：自動テストでは見られない、操作の感触と見た目

## 基本の流れ
1. **作る**：Add Patch で面を出すか、カーブを3〜4本描いて Coons、断面カーブを並べて Loft、縦横に交差するカーブの網から Curve Network
2. **伸ばす・つなぐ**：Extend Edge で辺から伸ばし、Corner Fill・Fill Hole・Bridge Edges で隙間を埋める
3. **確認する**：Seam Colors（G2 緑・G1 黄・G0 赤）と Zebra（縞模様）でつなぎ目の滑らかさを見る
4. **まとめて直す**：元の面を動かせば Live Update で全体が付いてくる。大きな変形は Cage、左右対称は Mirror Group
5. **出力する**：To Mesh で1つのメッシュに溶接

## パネル
| 欄 | 内容 |
|---|---|
| Active Patch | アクティブな面に後から変えられる値があるときだけ一番上に出る：Flange（壁か丸め）の Radius／Angle／Length、Fillet の Radius、Extend の Length、Offset の Distance |
| Create | Add Patch、Add Blueprint（下絵を実寸で立てる）、Body panel presets（Hood／Roof／Door／Hood + Fender／Trunk／Roof + Side／Bumper：車体パネルの出発点を3Dカーソルに置く）、Line／Arc（Add Boundary Curve：境界用の直線・円弧をベジェで追加。Arc の Angle を 180 にすると半円）、Coons、Loft、Curve Network（＋ボタンで見本のカーブの網）、Network Check（Curve Network がカーブをどう見るかを表示）、Move Crossing（交点をつまんで動かす）、Project Curve（カーブを面に載せる）、Fair Curves（カーブのうねりを取る）、Snap Ends（カーブの端をくっつける）、Regenerate、Fit Settings |
| Curves | Curve Pull（カーブ上をつかんで引く。2点だけのカーブでも、点を足してから曲げる）、Curve Points（カーブ上をクリックで点を足す・ドラッグで引く（範囲・減衰・端の固定・網の交わるカーブも付いてくる）、点をドラッグで滑らせる・Ctrl+クリックで消す。点の操作は形を保つ。Ctrl+ドラッグで点だけ動かす、ハンドルの先をドラッグで向きと長さを変える。ドラッグ中に数字を打つとその長さだけ動く）、編集モードの Slide／Dissolve（選んだ点を滑らせる・消す）と Constrained Move（点自身の接線・法線の向きに動かす、ハンドルの長さだけ変える、G2 を保つ）、Make G2（ハンドルの長さだけで曲率をそろえる）、Refit Curve（形を保って点を減らす）、Attach Curve Ends（端をほかのカーブの端に G0/G1/G2 で、面に沿う向きや面から立ち上がる向きで付ける）、Split（選んだ点でカーブを別々のカーブに切る。形は変わらない。Curve Points では K）、Point Continuity（点をつながり方で色分け）、Two-View Curve（側面図と上面図の2本から 3D カーブ）、Curve Fillet（角を半径で丸める）、Offset Curve（平行なカーブ）、Extend Curve（端を曲がり方のまま／まっすぐ伸ばす） |
| Grow & Connect | Extend Edge、Bridge Edges、Insert Via Curve（橋の上をクリックして今の形どおりのカーブを入れ、動かすと橋が付いてくる）、Sweep（辺の形を別の辺に沿って運ぶ）、Match Edge、Corner Fill、Fill Hole、Fillet（ぴったり接して折れているつなぎ目をクリック（複数可、もう一度クリックで外す）→ Enter → ホイールで半径、C で G1/G2、Backspace で選び直し。両側の面を半径分トリムしてつなぐ。フィレット同士が出会う角（箱の角を3辺とも丸めた所など）は、コーナーパッチで自動的に埋める。V でオン／オフ）、Split Patch（追従の指定は片に引き継ぐ）、Duplicate Edge as Curve（面の辺や等パラメータ線をカーブとして複製。Shift+クリックで複数）、Flange（辺から壁を立ち上げて折れ目を丸める。半径・角度・深さは後から N パネルの Active Patch 欄で変えられる）、Offset Surface |
| Group | Live Update、Linked Edit（＋Falloff）、Edge Chain、Merge、Select / Regenerate、Follow Arrows／List Links（どの面がどれに付いてくるか）、Mirror Group（Unlink／Remove）、Cage（Add / Apply / ✕） |
| Shape | Soft Pull（面上の点をドラッグして形を整える。つなぎ目で固定された点は動かないので G0/G1/G2 を保つ。ホイール＝範囲、N＝法線方向、X/Y/Z＝その軸方向、V＝画面平面。L で起点を 面上の点 → 線 → 制御点 と切り替え。線：線ごと引く、D＝縦横の切り替え、T＝両端を細らせる、外周の近くでは開いた辺に吸着。制御点：制御点をつかんで引く、範囲は格子の行数でホイール＝U方向・Shift+ホイール＝V方向、動く点に印が出る。F で減衰の形を Smooth → Sphere → Linear → Sharp → Constant と切り替え（Constant は範囲内をまとめて平行移動）。何度でも引ける：Ctrl+Z＝直前の1ストロークを戻す、Enter/Space＝確定、Esc＝全部取り消し、右クリック＝ドラッグ中のストロークだけ取り消し。ドラッグ中に数字を打つとその長さだけ引く）、Control Mesh（制御点をメッシュにして編集モードで G/R/S。固定された点は元に戻り、Done で消す）、Fair（内側をならす。固定された点と外周は動かさない）、Add Row U／V（制御点を1行足す）、Align Normals、Origin to Center、Flip Normals（選んだ面を裏返す。作り直しても保つ）、Refine（形を変えずに制御点を増やす） |
| Inspect | Zebra（表示中の全部の面に一括、On の間にアドオンの操作で作った面にも自動）、Seam Colors（つなぎ目を継続性で色分け）、Curvature Comb（面の等パラメータ線とカーブに曲率の櫛を表示。歯は曲率の中心と反対側、長いほど強く曲がる。包絡線が滑らかなら曲率も滑らか、面のつなぎ目やカーブの制御点で段差があれば G1 以下）、Curvature Map（曲率で面を色分け。Gaussian：赤＝ドーム、緑＝平ら・円筒、青＝鞍型／Mean：法線側に曲がると赤）、Control Points（制御点を、つなぎ目で固定された点＝オレンジ／自由に動かせる内側＝水色で表示）、Panel Gap（向かい合うパネルの隙間と段差を測り、目標からの外れを色で表示。Even Gap でアクティブなパネルの辺を動かして隙間をそろえ、相手が動いても保つ）、Check Continuity（結果の一覧。選択が2枚未満なら表示中の全部を調べ、悪い継ぎ目から順に並べる。右の矢印でその継ぎ目の2枚へ移動）、Diagnose（レシピより弱い継ぎ目・指定のない折れ・面の波打ちを、直し方の案つきで悪い順に。意図した形には印を付けて次から出さない） |
| Output | Mesh Resolution、Curve Detail（小さい丸みの最低分割数）、To Mesh（3枚以上が付く辺は頂点グループ non_manifold に。Separate Extras で小さい面を別のメッシュに） |

## クリックで選ぶツールの操作
Extend Edge・Corner Fill・Bridge Edges・Fill Hole・Split Patch・Duplicate Edge as Curve・Loft は、押すと 3D ビューで選ぶモードに入ります。

| 操作 | 内容 |
|---|---|
| マウスを近づける | 候補がオレンジに光り、名前とプレビューが出る |
| 左クリック | 選ぶ（選び済みをもう一度クリックすると外す） |
| ホイール | Extend は長さ、ほかは Tension（両側の面の向きを引き継ぐ強さ） |
| C | 継続性の切り替え（G0 / G1 / G2） |
| F | Bridge Edges：端の組み合わせを反転。Sweep：レールの反対の端から |
| R / S / T | Sweep：断面をレールに合わせて回す（Rotate）／もう一方の端をまっすぐ（Straight）／止まる位置（Target） |
| D / S | Split Patch・Duplicate Edge as Curve：切る向き／区間の境目への吸着 |
| Shift+クリック | Duplicate Edge as Curve：選び足す（Enter でまとめて作る） |
| E | Bridge Edges・Fill Hole・Sweep の Target：候補を 辺とカーブ → 辺だけ → カーブだけ と切り替え |
| V | Bridge Edges：中継カーブのオン／オフ。始まりの辺 → 中継カーブ（通す順）→ 終わりの辺 とクリック（終わりの辺で完成） |
| Enter / Space | Fill Hole：選んだ辺で埋める。Loft：クリックした順に通して作る |
| G | Fill Hole：選んだ辺の間の隙間を、カーブで自動でつなぐ（オン／オフ） |
| L | Fill Hole：Layout を Auto → Grid → Radial → Quad Cap と切り替え（前回の設定が残るので、埋まらないときはここで Auto に） |
| Backspace | Loft：最後に選んだカーブを外す |
| 中ボタン | 視点の回転（モード中も使える） |
| Esc / 右クリック | やめる |

作成後は、左下の「最後の操作を調整」パネルで値を変えられます。

Extend Edge で作った面は、選ぶと元の辺の中央にオレンジの矢印が出ます。矢印をドラッグすると伸ばす長さを後から変えられ、その面につながった面も Live Update で付いてきます。Offset Surface で作った面も同じく、選ぶと元の面の中央に法線方向の矢印が出て、ドラッグで距離（板厚）を変えられます（反対側へも可）。Fillet のつなぎ面を選ぶと、元の角からつなぎ面の中央へ矢印が出て、ドラッグで半径を後から変えられます（切り詰めた面・つなぎ面・コーナーがまとめて作り直される）。どれも手で編集した面には出ません。

## 継続性の目安
- **G0**：位置だけつながる（折れ目が見える）
- **G1**：向きまでそろう（縞模様が折れずにつながる）
- **G2**：曲がり具合までそろう（縞模様の太さも途切れない。車の外板の目標）

## Curve Network のカーブの置き方
まずは Curve Network の横の **＋**（Add Curve Grid）で見本の網を出し、点を動かして形を変えるのが一番簡単です。

**Network Check** をオンにすると、選んだカーブ（何も選んでいなければ表示中の全部）を Curve Network がどう見るかが、編集に合わせて表示されます：方向ごとに青／緑、交点に白い印。問題は、足りない交点＝2本が一番近づく所を結ぶ赤い線、同じ方向どうしの交差＝赤い印、どこにも交わらないカーブ＝灰色、交わる順番が絡んでいるカーブ＝オレンジ。パネルに要約が出て、全部そろうと「ready」になります。カーブのうねりは Inspect の Curvature Comb でも見られます。

網の形を整えるとき（ベジェカーブのみ）：
- **Move Crossing**：交点をドラッグすると、そこを通る縦横2本のカーブが一緒に動きます。同じカーブのほかの交点は動きません。制御点はハンドルごと動くので、カーブは滑らかなまま。X/Y/Z でその軸方向、V で画面平面。Soft Pull と同じく何度でも引けて、Ctrl+Z＝1回戻す、Enter/Space＝確定、Esc＝全部取り消し
- **Fair Curves**：選んだカーブのうねりを取ります。端点・端の向き・ほかのカーブとの交点は動かしません（Strength で効き具合）
- どちらも、動かしたカーブのハンドルは「Aligned」になります（「Auto」のままだと Blender が位置を計算し直して編集が消えるため）
- 左右対称の網は、片側の網から面を作ってから Mirror Group で反転してください（横方向のカーブは中心線をまたいで1本につながっている必要があるため、カーブを半分ずつミラーすると網になりません）

自分で描く場合のルール：
1. **2方向に分けて描く**：横方向（例：X 方向に走るカーブ）を何本か、縦方向（Y 方向）を何本か。最低 2本×2本
2. **全部交差させる**：横のカーブはどれも、縦のカーブ全部と交差させる。途中で終わって届かない線があると作れない
3. **同じ方向どうしは交差させない**：横どうし・縦どうしが交わると作れない
4. **外周は少しはみ出させて良い**：外側のカーブより外に出た部分は自動で切り捨てる
5. **高さは揃っていなくて良い**：上から見て交差していれば、高さが違っても中間で出会うように自動で曲げる（網全体の向きから「上」を判断）
6. **1本のカーブは1つのスプライン**：1つのオブジェクトに複数のスプラインがあると最初の1本しか使わない

ベジェなら上面図で横線・縦線を引き、側面図や G Z で高さの起伏を付けるのが手早いです。

## 面が増えてきたら
- **Linked Edit**（Group パネルのチェック）：オンにすると、面を編集（編集モードで制御点を動かして Tab で戻る、または移動）したとき、周りの面も付いてきます。辺を共有していた面は、元の G0/G1/G2 のままつなぎ直されます。Falloff で影響が届く範囲（編集した面の大きさに対する倍率）を決めます
  - 付いてくるのは「編集中（アクティブ）の面」から周りへです。周りの面は「手で直した面」として扱われます
  - 元の面から作られた面（Extend など）は、動かすのではなく Live Update で作り直されます
- **Edge Chain**：開いた辺をクリックすると、端でつながって同じ向きに続く辺がまとめて選ばれ、1本の NURBS カーブ（EdgeChain）になります。このカーブを編集して Tab で戻ると、並んだ面の端がまとめて付いてきます。カーブはそのまま残しておけば何度でも使えます
- **Merge**：選んだ面（縦横に並んだ格子状のもの）を1枚の面に作り直します。元の面は隠されます（調整パネルで削除も可）。近似なので、誤差（%）が報告されます。ずれが大きさの 0.005% 以下になるまで、必要な向きだけ制御点を自動で増やします（Detail は最初の点の多さ。0.95.16）。仕上げ向けで、元の面から作られていた面は元の面に連動したままです

## 知っておくと良いこと
- 境界用のカーブは Create 欄の **Line / Arc**（Add Boundary Curve）で作るのが手早いです。Blender 標準の Path（NURBS）は既定で Endpoint がオフなので、境界に使うと角にわずかな隙間ができることがあります
- 手で編集した面は「手で直した」と記録され、Regenerate や Live Update で上書きされないようにしています（Regenerate を押した場合は警告が出て、Ctrl+Z で戻せます）
- 対応する面：Endpoint がオン、Cyclic なし、制御点の Weight がすべて 1
- 新しく作る面は、原点が面の真ん中に来ます（原点から遠い所でも精度を保つため。Add Patch は 3D カーソル）。古いファイルの面は Shape 欄の Origin to Center の **All** で同じにできます
- Corner Fill の頂点と、Fill Hole の角の付近は、わずかに近似になります（向きは G1 でそろい、曲率までは合いません）
- Fill Hole を G0（C キー）にすると、周りの面の傾きを使わず縁の位置だけで埋めるので、縁が平面上にあれば真っ平らなフタになります（丸い穴でもドームにならない）。膨らませたいときは G1/G2
- Fill Hole では、選んだ辺の間に隙間があると、両側の面がそのまま延びる向きのカーブで自動でつなぎます（十字のパイプの縁だけを選べば、股のカーブを描かなくてよい。G で切れる）。辺をクリックする順番で形は変わりません
- Fill Hole では、辺と辺の間をつないだカーブの所も、両端の辺の傾きに合わせて埋めます。同じカーブを共有する2つの Fill Hole（十字のパイプの継ぎ目を、股のカーブで上下に分けて埋めるなど）は、そのカーブで折れずにつながります
- Fill Hole で3本以上の筒の端を全部選ぶと、枝分かれ（Y 字、1本から3本、十字のパイプ）を表と裏の2つに分けて一度に埋めます。分ける位置は各端の「隣の筒の方向」で自動で決まるので、筒がどこで半分に分かれていても構いません（0.95.17）。両腕が同じ側にある Y（腕の筒の端が斜めに切られ、股より下まで来ているもの）も埋めます（0.95.19）
- Fill Hole で中心から分けて埋めた面どうしの継ぎ目は、中ほどでは曲率（G2）までそろいます（0.95.20。中心と各辺の真ん中のすぐ近くは G1）
- Fill Hole では、L 字のように内側へ凹んだ角がある穴を、その角から2つに切り分けて埋めます（凹んだ角で面が折り返さない）
- Fill Hole では、まっすぐ続く2本の辺（フィレットの端と、その先の壁の端など）は1辺として扱い、本当の角の数で埋めます
- Fill Hole では、辺どうしが接して出会う「とがった角」（3本の筒の股をつないだ面の間の穴など）も折れ返らずに埋めます。角のすぐ近くには数度の折れが残ります
- Fill Hole の Layout：輪郭に「角」がない穴（筒の端のフタなど）は自動で Quad Cap（真ん中の1枚を4枚で囲むドーム。中心で面が1点に集まらない。角を丸めた四角なら外側8枚と真ん中2×2枚）になります。Grid / Radial / Quad Cap はモード中の L キーか調整パネルで切り替え可。筒とフタの境目は G2（曲率まで揃う）、フタの内側の境目も折れなし
- Bridge Edges で新しく作る橋は、行ごとに円弧が必要とするだけ伸びるので、曲がりの外側も丸くなります（U ターンもつぶれない。0.95.18）。前に作った橋は Regenerate しても形が変わりません
- Split Patch で切った面は、作り方の記録を持たない「固定された面」になります。Match Edge と Even Gap の指定は、その辺を持つ片に引き継がれます
- Fillet で切り詰めた面は、切り詰める前の作り方を覚えています。半径を変えたとき（矢印）や、元にした面が動いたときは、切り詰めからやり直されます。切り詰めた面を手で動かすと「手で直した面」になり、半径の変更は止まります（Regenerate で戻すと再び変えられます）
- Offset Surface は近似（標準で誤差は距離の1%程度以下）。元の面に連動します
- To Mesh：Mesh Resolution は一番長い辺の分割数で、ほかの面は同じくらいの細かさになるよう面の大きさに合わせて分割します（小さい面ほど少なく）。辺を共有する面どうしは分割数をそろえます。曲がりのきつい小さい面が粗く見えたら Mesh Resolution を上げてください
- To Mesh：長い辺に短い面が2枚並んで接するところ（中心点で分ける Fill Hole など）は、長い側の分け方を短い側の2倍にそろえるので、継ぎ目は四角形のままつながります。面の向きも、その継ぎ目をはさんでそろえます（0.94.6）。半分ずつでない並び方のときは、短い側の頂点で長い側の辺を分けてつなぐので、継ぎ目は割れません（その面は、Quads をオンにしている間は四角形と三角形に切り分けます。曲がった継ぎ目でも、面と直角に立つ細い三角形は作りません。0.95.17）。短い側を細かくする量は、その面だけのときの 1.5 倍までです（Fill の辺の上に Fill を重ねた所で密度が2〜3倍に跳ねないように。0.95.15）

## 試してほしいこと
手で触って確かめてほしい項目は [docs/CHECKLIST_hands_on.md](docs/CHECKLIST_hands_on.md) にまとめています。気になった点があれば、項目の番号と一緒に教えてください。

## 開発

| 作業 | コマンド |
|---|---|
| 全部のテスト | `py tools/run_tests.py`（core・blender・sample・body・gui・modal。`--no-gui` で画面つきの2本を除く。Blender は環境変数 `BLENDER` か既定の場所）。GitHub では push のたびに core と Blender 5.0 の画面なしのテストが走る |
| Fill Hole の比較（ベンチ） | `py tools/fill_bench.py`（十字・T字・Y字のパイプ、箱の角のフィレット、鞍形・ドーム・円筒にあけた穴など17の穴を埋めて、継ぎ目の角度・継ぎ目を横切る曲率のずれ（G2）・内側のさざ波・元の面からのずれ・To Mesh の向きと法線を測り、`bench/fill/report.html` にゼブラ画像と並べる。数値は `tools/fill_bench_baseline.json` と比べて、違う所に括弧で前の値を出す。`--no-render` で数値だけ、`--layout RADIAL` のように Layout を変えて比べられる、`--save-baseline` で基準を書き直す） |
| 計算部分の単体テスト（Blender 不要） | `py tests/test_core.py` |
| Blender 上での通しの確認（画面なしで実行） | `blender -b --factory-startup --python tests/test_blender.py`（最後に `ALL OK`） |
| インストール用 ZIP の作成 | `py tools/build_zip.py [--out フォルダ ...]`（既定は `dist/`。`blender_manifest.toml` と `__init__.py` のバージョンが食い違っていると止まる） |
| Booth 用の一式（アドオン ZIP＋文書＋サンプル）の作成 | `py tools/build_booth_pack.py`（`dist/spline_surface-booth-x.y.z.zip`。サンプルは `tools/build_sample_hood.py`・`tools/build_sample_body.py` で作る） |
| 掲載用の画像の撮り直し | `blender --factory-startup --enable-event-simulate --window-geometry 0 0 1600 1100 samples/hood_fender.blend --python tools/take_screenshots.py`（車体のサンプルでも同じ。`docs/images/` に書き出す。数十秒ウィンドウが開く） |

- 幾何の計算は `spline_surface/core/`（Blender に依存しない）に置き、単体テストを書く。Blender 側のつなぎ込み（レシピ、Live Update、Undo）は `test_blender.py` と実機で確認する
- `test_blender.py` は1本の流れで、途中の節がシーンを消したり Live Update を切ったりする。新しい節は、必要な面をその節の中で作る
