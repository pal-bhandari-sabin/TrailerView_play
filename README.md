# TrailerView Play 再生性能

TrailerView Play reads two synchronized MP4s and their COCO JSON files. Synchronized camera playback offers Original fisheye, Perspective, Ground BEV, Fixed BEV preview, and Container split.

## 2 fps の再生

`python3 run.py` を実行し、表示された URL を開いて **Play** を押します。既定では **Skip late frames** と **Lossless PNG** はオフです。2 fps では 1 組あたり 500 ms が目安です。**Ready** は転送・画像のデコードも含めた時間です。初回は動画の読み込みや変換マップの作成に時間がかかる場合があります。

魚眼・透視投影・地面俯瞰・固定俯瞰は縮小 JPEG でプレビューし、元の座標系でキーポイントを重ねます。原寸で確認するには **Lossless PNG** をオンにします。録画用の入力画像とコンテナ分割には従来どおり原寸 PNG を使用します。**Skip late frames** をオンにしても、1 回に飛ばすのは最大 1 組です。

## 提出用のフレーム選別

元のデータを残したまま、新しいフォルダーに提出用データを作成します。SciPy と `libx264rgb` に対応した FFmpeg が必要です。

```sh
python3 run.py --prepare-submission output/filtered
python3 run.py --dataset output/filtered/keypoints.json
```

各カメラに 4 点以上のラベルがあり、両カメラの同時推定または各カメラの個別推定が成功し、地面上の四隅でコンテナ分割が可能なペアを採用します。映像や校正データの整合性に問題がある場合は処理を停止します。

出力はロスレス MP4 2 本、`keypoints.json`、`selection.csv` です。CSV には元の番号と出力番号（いずれも 0 始まり）、除外理由を記録します。両カメラから同じペアを除外し、フレームレートを保ったまま間隔を詰めるため、再生時間は短くなります。録画する場合は 2 番目のコマンドに `--save` を追加します。通常の `python3 run.py` は従来どおり元のデータを開きます。

## 1 fps での従来の計測

**1 fps では、同期したカメラ 2 台のフレーム 1 組を 1,000 ms 以内で処理する必要があります。** 次の比較は、同梱データの 5 組を各表示モードごとに新しい Python プロセスで測定した結果です。初回のマップ作成などの起動負荷を分けて確認できるよう、中央値はフレーム 1〜4 で計算しています。

```mermaid
xychart-beta horizontal
    title "最適化前後のウォーム処理時間（1 組あたり）"
    x-axis ["固定俯瞰 前", "固定俯瞰 後", "透視投影 前", "透視投影 後", "地面俯瞰 前", "地面俯瞰 後", "コンテナ分割 前", "コンテナ分割 後"]
    y-axis "処理時間（ms）" 0 --> 8000
    bar [359, 187, 4271, 921, 7732, 465, 7416, 492]
    line [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000]
```

棒は処理時間、線は 1 fps の **1,000 ms 目標**です。ウォーム時の中央値は 4 モードすべてで目標内です。透視投影は焦点距離が変わるフレームで変換マップを再作成するため、個別のフレームでは目標を超えることがあります。

| 表示モード | 初回 前 → 後 | フレーム 1〜4 中央値 前 → 後 | 中央値の短縮 |
| --- | ---: | ---: | ---: |
| 固定俯瞰 | 7,812 → 1,120 ms | 359 → 187 ms | 48% |
| 透視投影 | 6,977 → 2,647 ms | 4,271 → 921 ms | 78% |
| 地面俯瞰 | 9,205 → 1,450 ms | 7,732 → 465 ms | 94% |
| コンテナ分割 | 8,749 → 1,592 ms | 7,416 → 492 ms | 93% |

計測範囲はサーバーでのフレーム処理から JSON 応答の生成までです。ネットワーク転送とブラウザー描画は含みません。実時間はマシンや OpenCV のビルド、キャッシュ状態に左右されます。初回処理は固定俯瞰 1,120 ms、透視投影 2,647 ms、地面俯瞰 1,450 ms、コンテナ分割 1,592 ms で、いずれも 1,000 ms を超えています。

## 注目する関数別の計測

| 処理・検索キーワード | 最適化前 → 後 | 参照先と読みどころ |
| --- | ---: | --- |
| 保存済みジオメトリ検証 — `Saved geometry validation` | 141 → 30 ms | [`geometry`](playback.py#L276): データの整合性とホモグラフィの検証。呼び出し元は [`Playback.verified_inputs`](playback.py#L732)。 |
| レイ行列乗算 — `Ray matrix multiply loop` | タイル最大 3.5 ms（最適化後） | [`fixed_bev_maps`](playback.py#L442): 俯瞰変換マップをタイル単位で構築し、[`cv2.transform`](playback.py#L482) でレイを変換。 |
| PNG エンコード — `PNG encoding` | 118 → 60 ms（2 画像の並列処理時間） | [`encode_png`](playback.py#L240)、[`Playback.encode_png_batch`](playback.py#L750): 可逆圧縮と 2 画像のエンコード。 |
| 両カメラのリマップ — `Remapping both cameras` | 30 → 15 ms（2 カメラ合計） | [`Playback.render_fixed_bev`](playback.py#L852) から [`Playback.remap_fixed_camera`](playback.py#L843) を呼び、カバー範囲だけを変換。 |
| 地面 BEV 描画 — `BEV rendering` | 5,258 → 18 ms（再利用時） | [`render_bev`](playback.py#L334): 固定 BEV のマップを再利用し、地面俯瞰を描画。対象外の入力は [`render_shared_bev`](playback.py#L304) に進みます。 |
| コンテナ姿勢フィッティング — `Container pose fitting` | 約 597 → 約 280 ms | [`Playback.render_frame`](playback.py#L765) が [`calibrated_pose`](playback_pose.py#L25) を呼び、条件により [`pose_reconstruction`](playback_pose.py#L14) にフォールバック。前後でフィッティング経路が変わるため参考比較です。 |
| マップ構築 — `Map construction` | 6,986 → 547 ms（両カメラの初回合計） | [`Playback.fixed_map`](playback.py#L829) はキャッシュを確認し、未登録または変換条件の変更時に [`fixed_bev_maps`](playback.py#L442) を実行。 |

上記の「最適化前 → 後」はステージ計測の代表値です。レイ乗算は新しい計測での最も遅いタイル時間、姿勢フィットは計算経路が変更されているため、単純な同条件比較にはなりません。ウォーム時のステージ中央値や初回処理はキャッシュ状態で変わります。全ステージ名と計測手順は [英語版の性能ガイド](readme_en.md#current-playback-measurements) を参照してください。

## 計測の再実行

```sh
python3 run.py --debug
```

ブラウザーの **Timing debug** パネルでフレームごとの処理時間と推移を確認できます。既定では 30 ms を超える処理に印が付きます。各フレームの計測は `output/debug/` に JSONL 形式で保存されます。関数単位の内訳には `--debug-functions` を追加してください。関数プロファイルは計測オーバーヘッドを加えるので、性能比較にはステージ計測を使います。1 fps の処理間隔に合わせて全フレームを確認する場合は、パネルの **Skip late frames** をオフにします。

## 処理の流れと全参照先

リクエストは [`PlaybackHandler.do_GET`](run.py#L66) から [`Playback.display_payload`](playback.py#L740)、[`Playback.frame`](playback.py#L714)、[`Playback.render_frame`](playback.py#L765) へ進みます。フレーム検証、ビュー別処理、JPEG または PNG 出力、JSON 応答生成を順に追えます。

```text
HTTP frame request
  → Playback.display_payload → Playback.frame → Playback.render_frame
    → verified_inputs → read_pair → VideoReader.read → verified_frame
    → Raw: encode original frames
    → Fixed BEV: fixed_map → remap_fixed_camera → encode
    → Perspective / Ground BEV / Container Split
      → project_annotations → optional pose fit → render_views
      → Ground BEV render_bev → optional Container Split render_split
  → serialize response JSON
```

- [計測項目からソースへたどる詳細ガイド](readme_en.md#performance-source-map)
- [関数タイミングのデバッグ手順](readme_en.md#find-bottlenecks-with-timing-debug)
- [再生・記録パイプラインの説明](readme_en.md#run)

## Run

Keep `TrailerView_play/` and `TrailerView_zero_to_one/` as sibling folders. The launcher uses the source project's Python environment and its NumPy, OpenCV, and SciPy packages. Use Linux, macOS, or WSL for the source editor's POSIX dependencies.

```sh
python3 run.py
```

Open the localhost URL printed in the terminal. The launcher uses `DATA/raw_video_test/keypoints_2fps.json` when present. Use `python3 run.py --bundled-1fps` for the original recording or `python3 run.py --dataset path/to/keypoints.json` to load another camera pair. Add `--check` to verify the selected videos, labels, and geometry.

Click a view to preview the current frame pair, or press **Play** to start playback. You can pause, step, or scrub to a specific frame. In preview mode, playback continues when you switch views. The timing readout shows server processing time and the time from requesting the pair until its images are decoded in the browser.

### Live-style preview

Select **Fixed BEV preview** and press **Play**. It shows both cameras using the saved ground mapping. Each pair is read and warped on demand. The first pair builds the projection maps, which are reused while the calibration and ground mapping stay the same. This view needs no container pose or seam.

Leave **Skip late frames** off to see every pair in order. At 2 fps the browser requests the next pair while displaying the current one for about 500 ms. If a pair takes longer, the player waits. When enabled, **Skip late frames** skips at most one pair per step to catch up. Recording always uses sequential playback.

Leave **Lossless PNG** off for faster playback. Select it to inspect full-resolution pixels. **Show predicted points** adds a pose fit in Perspective and Ground BEV. Keep it off when you only need measured points. Container split and recording always use full-resolution PNG layers.

### Native Fixed BEV replay and timing

Run the two commands separately from this directory to measure the same two-camera Fixed BEV at 30 pairs per second. Omit `--fps 30` to replay at the original video speed.

```sh
python3 run.py --bundled-1fps --native --fps 30

cmake -S cpp -B /tmp/trailerview-bev -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/trailerview-bev
/tmp/trailerview-bev/trailerview_bev --fps 30
```

Add `--preview` to either replay command for a desktop window. The Python window requires a GUI-enabled OpenCV installation. Press **Q** or **Esc** to close it.

Use `--threads COUNT` to compare OpenCV worker counts on your machine. The default uses the available CPU count up to eight workers.

Both native players build two projection maps once. Each camera decodes on its own thread, and the renderer keeps at most one pending matched pair. A newer matched pair can replace an older pair that is waiting. Native replay sends pixels directly to OpenCV. Use `python3 run.py --check` to verify the archived image pixels and per-pair geometry before benchmarking an export.

Each pair reports per-camera decode time, queue wait, render time, and time from its scheduled arrival to its rendered output. The replay summary reports p95 render time, pairs replaced or unmatched, and displayed pairs over the frame-period budget. At 30 pairs per second the budget is 33.33 ms. The first pair is decoded during startup. Replay uses video frame indices to synchronize the inputs, and the reported times apply to file replay.

### Save playback

```sh
python3 run.py --save
```

Press **Play** to record. Each recording goes into a timestamped subfolder of `output/` and uses the source FPS.

- `perspective.mp4` shows Camera 1 and Camera 2 side by side in Perspective.
- `ground_bev.mp4` shows Camera 1 and Camera 2 side by side in Ground BEV.
- `container_split.mp4` shows both aligned cameras on their respective sides of the Container Split seam.

Perspective and Ground BEV use the **Show keypoints** and **Show predicted points** settings from each recorded frame. Videos are finalized at the end of playback or when you press **Ctrl+C** in the launcher to finish a partial recording. Playback without `--save` creates no videos.

## Inputs inside this project

All playback inputs from the source project's `DATA/` folder were copied here:

| File | Purpose |
| --- | --- |
| `DATA/raw_video_test/camera1_fisheye_1fps.mp4` and `camera2_fisheye_1fps.mp4` | Original video pixels |
| Matching `.json` next to each MP4 | COCO observations, linked by `frame_index`, camera, and saved pair ID |
| `DATA/container_pose_coco.json` | Pair order, lens calibration, container dimensions and clearance, archived-image hashes, and assigned homography |

Browser playback and `--check` verify each decoded frame against the SHA-256-verified archived original from the sibling source project. The player uses that project's saved homography results and original read-only geometry code. The per-video JSON supplies the observed corners for both the overlay and the runtime cuboid fit. When updating the inputs, preserve the matching frame indices and pair IDs. Refresh the full export when the source calibration or ground pair changes.

## Developer guide

- `playback.py` → `Playback.read_pair` reads from one open decoder per MP4 and seeks when requests fall out of sequence. It validates the COCO annotations and matches each decoded frame to its archived original.
- `playback.py` → `render_perspective` reuses the source GUI's wide Mei rectification. It projects the measured and fitted corners into the view. The separate **Show predicted points** option uses yellow prime labels such as `3′` in Perspective and Ground BEV.
- `playback.py` → `render_bev` and `render_split` reuse the saved homography and source BEV renderers. Full-frame BEV uses a 1500 × 1500 raster and a 6 m setting for the central metric region. Container Split shows the ground footprint and seam over the aligned camera imagery.
- `run.py` serves relative paths and the local `/api/frame/<index>/<view>` endpoint. `player.js` decodes the response and draws both cameras on a shared timeline.
- The browser requests `?preview=1` for JPEG previews, with `&predictions=1` when fitted corners are visible. The plain endpoint still returns PNG. With `--save`, the browser sends the full-size rendered canvases to `recording.py` for MP4 encoding.
