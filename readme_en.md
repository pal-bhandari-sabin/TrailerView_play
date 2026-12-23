# TrailerView Play

TrailerView Play reads two synchronized MP4s and their COCO JSON files. Synchronized camera playback offers Original fisheye, Perspective, Ground BEV, Fixed BEV preview, and Container split.

## Current playback measurements

Run `python3 run.py`, open the printed URL and press **Play**. Leave **Lossless PNG**, **Skip late frames** and **Show predicted points** off for the fastest sequential preview. At 2 fps the next camera pair has **500 ms** to arrive and decode.

In a headless Chromium playback test with `keypoints_2fps.json`, all four views displayed all 22 pairs in order at an average of 2.00 fps, rounded to two decimals. **Ready** includes the server, transfer and browser image decode. The table shows medians for pairs 1–21. The second run used a simulated 1 MB/s connection with 10 ms latency.

| View | Preview per pair | Ready on localhost | Ready at 1 MB/s |
| --- | ---: | ---: | ---: |
| Original fisheye | 234 kB | 124 ms | 374 ms |
| Perspective | 287 kB | 152 ms | 409 ms |
| Ground BEV | 197 kB | 135 ms | 338 ms |
| Fixed BEV preview | 196 kB | 132 ms | 341 ms |

First display took 0.44–1.18 seconds across these runs. The views ran in table order, so Fixed BEV could reuse the Ground BEV maps. A Perspective zoom change took up to 659 ms on the limited connection. Expect timing to vary by CPU, connection and browser.

The original full-size PNG responses were about 3 MB per pair for fisheye and BEV and 7 MB for Perspective. When **Ready** is much higher than **Server**, check whether full-size images or a slow connection are delaying delivery. The default JPEG previews use up to 1024 pixels on the long side for fisheye and BEV, and a 1280 × 720 projection for Perspective. The browser draws overlays in the original coordinate system. Both modes verify the decoded video against the archived pixels before encoding.

### Previous lossless measurements at 1 fps

Stage-only measurements on the five bundled camera pairs. Each view ran in a fresh Python process for both versions. Times cover the server request through JSON serialization.

| View | First pair, before → after | Median of pairs 1–4, before → after |
| --- | ---: | ---: |
| Fixed BEV | 7,812 → 1,120 ms | 359 → 187 ms |
| Perspective | 6,977 → 2,647 ms | 4,271 → 921 ms |
| Ground BEV | 9,205 → 1,450 ms | 7,732 → 465 ms |
| Container Split | 8,749 → 1,592 ms | 7,416 → 492 ms |

For cached Fixed BEV, saved-geometry validation fell from **141 to 30 ms**, both remaps from **30 to 15 ms**, and the wall time for both PNGs from **118 to 60 ms**. In Ground BEV, the recurring render stage fell from **5,258 to 18 ms**, with about **280 ms** now spent in the separate joint pose fit. In Perspective, rebuilding a wide map for a changed focal length can still put a pair over the 1,000 ms interval.

## Earlier playback measurements

At **1 fps**, the player has **1,000 ms per synchronized camera pair**. In this earlier measurement, Fixed BEV preview was the only profiled view within that budget after the first pair.

```mermaid
xychart-beta horizontal
    title "Median server processing time after the first pair"
    x-axis ["Fixed BEV", "1 fps budget", "Perspective", "Container Split", "Ground BEV"]
    y-axis "Milliseconds per pair" 0 --> 4000
    bar [418, 1000, 2315, 3671, 3733]
```

One pass through five two-camera pairs per view. Times cover the Python frame endpoint through JSON serialization. Network transfer and browser drawing are outside the measurement.

| View | Frame 0 | Frame 1 | Frame 2 | Frame 3 | Frame 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Perspective | 2,969.1 ms | 3,018.4 ms | 1,952.7 ms | 1,806.4 ms | 2,677.3 ms |
| Ground BEV | 4,185.9 ms | 3,606.0 ms | 3,890.3 ms | 3,810.0 ms | 3,656.5 ms |
| Fixed BEV preview | 1,853.5 ms | 291.5 ms | 425.6 ms | 413.6 ms | 422.0 ms |
| Container Split | 4,863.0 ms | 3,682.1 ms | 3,651.9 ms | 3,660.2 ms | 4,562.5 ms |

- **Perspective** spends about **1,127 ms** per pair building rectification maps. Container pose fitting adds a median **597 ms**.
- **Ground BEV and Container Split** spend about **1,430–1,460 ms** generating BEV coordinates and masks, plus about **1,100 ms** building perspective maps.
- **Fixed BEV preview** spends **1,293 ms** building maps on frame 0. With those maps reused, remapping takes about **10 ms** per pair. PNG encoding (**196 ms**) and geometry validation (**132 ms**) are the largest recurring costs.

Recurring stage numbers are medians from frames 1–4.

## Run

Keep `TrailerView_play/` and `TrailerView_zero_to_one/` as sibling folders. The launcher uses the source project's Python environment and its NumPy, OpenCV, and SciPy packages. Use Linux, macOS, or WSL for the source editor's POSIX dependencies.

```sh
python3 run.py
```

Open the localhost URL printed in the terminal. The launcher uses `DATA/raw_video_test/keypoints_2fps.json` when present. Use `python3 run.py --bundled-1fps` for the original recording or `python3 run.py --dataset path/to/keypoints.json` to load another camera pair. Add `--check` to verify the selected videos, labels, and geometry.

Click a view to preview the current frame pair, or press **Play** to start playback. You can pause, step, or scrub to a specific frame. In preview mode, playback continues when you switch views. The timing readout shows server processing time and the time from requesting the pair until its images are decoded in the browser.

### Prepare a filtered submission

When gaps in the source sequence are acceptable, create a separate export in a **new directory**. Preparation needs SciPy and FFmpeg with `libx264rgb`.

```sh
python3 run.py --prepare-submission output/filtered
python3 run.py --dataset output/filtered/keypoints.json
```

The filter keeps a pair when both cameras have at least four labeled corners, the shared pose or both individual fits succeed, and the projected ground footprints support Container Split. The pose can infer missing ground corners. The original labels stay unchanged. Corrupt inputs and stale calibration stop the export.

The output contains two lossless MP4s, a combined `keypoints.json` and a `selection.csv` mapping zero-based source indices to output indices. A blank output index indicates an excluded pair and the last column explains why. Both cameras keep the same order and frame rate. Cuts shorten the sequence, so playback time no longer represents elapsed source time. Each retained image is checked against its archived pixels.

Add `--save` to the second command to record all three views. Keep the sibling project available when using the player. Running `python3 run.py` without `--dataset` still opens the original inputs.

### Find bottlenecks with timing debug

```sh
python3 run.py --debug
```

Open **Timing debug** in the player, select a view, and press **Play**. Turn off **Skip late frames** to measure every pair. The **Sample** selector follows the latest processed pair or lets you inspect an earlier one. Use **Track** to chart a single operation across recent pairs. The table ranks the selected pair's operations by wall-clock time and marks times above **30 ms** with ▲. **Total ms** sums all calls in the pair. **Max call ms** flags the slowest single call. The source interval is **500 ms** per pair at 2 fps and **1,000 ms** at 1 fps.

- **Fixed BEV** shows the map build, inverse projection solve, tiled ray-matrix multiplication, fisheye projection, remap, and JPEG or PNG encoding. Start with a fresh process to capture a cold map build, then inspect later pairs with cached maps.
- **Perspective, Ground BEV, and Container split** show pose fitting, saved-geometry validation, rendering, and split alignment where applicable. Add `--debug-functions` and choose **Function timings** to see the playback and shared geometry functions and common OpenCV operations. **Total ms** includes time in callees and **Self ms** shows time charged directly to the function. Use stage-only capture for latency comparisons. Function profiling adds overhead and runs PNG encodes in the request thread so cProfile can see them.
- **Server frame total** runs from the frame request handler through JSON serialization, including any playback lock wait. It ends before writing the response to the browser. Stage and function timings can overlap. The player's **Ready** readout also covers receiving and decoding the images.

Every completed frame request appends a row to the JSON Lines capture, including prefetched pairs and requests that fail after timing starts. The launcher prints the file path under `output/debug/`. Use `tail -f path/to/capture.jsonl` to follow it as playback runs. Use `--slow-ms 50` to change the threshold or `--debug-log /path/to/new-file.jsonl` to choose a new file. The live panel keeps the last 120 requests and charts up to 24 recent requests from the selected view and recording setting.

Use the [performance source map](#performance-source-map) to jump from a timing row to the implementation.

```sh
python3 run.py --native --debug
```

Python native replay writes the same JSON Lines format. It includes map preparation as a startup entry and records camera decode, per-camera remap, queue wait, and replay age for each rendered pair. Add `--debug-functions` to profile native map preparation. The browser timing panel follows the browser launcher session.

### Live-style preview

Select **Fixed BEV preview** and press **Play**. It shows both cameras using the saved ground mapping. Each pair is read and warped on demand. Fixed BEV and Ground BEV share the projection maps for the same calibration and ground transform. Fixed BEV needs no container pose or seam.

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

Run `python3 -m unittest discover -s tests` to check preview sizes, overlay coordinates, archive verification, video decoding and map reuse. With the 2 fps server running and Playwright and Chromium installed, run `node tests/playback.cjs http://127.0.0.1:1111/` to check sequential playback and simulate a delayed frame.

- `playback.py` → `Playback.read_pair` reads from one open decoder per MP4 and seeks when requests fall out of sequence. It validates the COCO annotations and matches each decoded frame to its archived original.
- `playback.py` → `render_perspective` applies wide Mei rectification from maps cached by effective calibration. It projects the measured and fitted corners into the view. The separate **Show predicted points** option uses yellow prime labels such as `3′` in Perspective and Ground BEV.
- `playback.py` → `render_bev` remaps verified fisheye frames to a 1500 × 1500 raster with a 6 m central metric region. `render_shared_bev` handles inputs outside the direct path. Container Split shows the ground footprint and seam over the aligned camera imagery.
- `run.py` serves relative paths and the local `/api/frame/<index>/<view>` endpoint. `player.js` decodes the response and draws both cameras on a shared timeline.
- The browser requests `?preview=1` for JPEG previews, with `&predictions=1` when fitted corners are visible. The plain endpoint still returns PNG. With `--save`, the browser sends the full-size rendered canvases to `recording.py` for MP4 encoding.

## Performance source map

Browser requests enter `PlaybackHandler.do_GET` in [run.py](run.py). Read `Playback.display_payload`, `Playback.frame`, and `Playback.render_frame` in [playback.py](playback.py) to follow the request from the playback lock through frame verification, rendering, and JSON serialization.

```text
Playback.render_frame
  → verified_inputs → read_pair → VideoReader.read + verified_frame
                    → geometry for projected views
  → Original fisheye → encode original frames
  → Fixed BEV → fixed_map → remap → encode
  → Perspective / Ground BEV / Container Split
    → project_annotations → optional pose fit → render_views
```

Ground BEV and Container Split share one ground render when requested together. Container Split then aligns the donor camera's context and encodes the warped layer in `render_split`.

### Search phrases and timing rows

All seven phrases appear in comments in `playback.py`. Use the phrase to find the code and the timing row to find its measurement.

| Search phrase | Implementation in `playback.py` | Timing debug row |
| --- | --- | --- |
| Saved geometry validation | `geometry`, called by `Playback.verified_inputs` and `Playback.prepare_fixed_bev` | **Validate saved geometry**, **Resolve saved homography**, **Verify calibration images** |
| Ray matrix multiply loop | `fixed_bev_maps`, at `cv2.transform(rays, inverse)` | **Multiply fixed BEV ray matrix** per camera |
| PNG encoding | `encode_png`, `png_base64`, and `Playback.encode_png_batch` | **Encode fixed BEV PNG** per camera, **Encode fixed BEV PNG · pair** |
| Remapping both cameras | `Playback.render_fixed_bev` calls `Playback.remap_fixed_camera` for each camera | **Remap fixed BEV** per camera |
| BEV rendering | `render_bev`, called by `Playback.render_views` for Ground BEV and Container Split | **Render ground BEV** |
| Container pose fitting | `Playback.render_frame` calls `calibrated_pose` and can fall back to `pose_reconstruction` in [playback_pose.py](playback_pose.py) | **Fit calibrated scenes**, **Fit container pose** |
| Map construction | `Playback.fixed_map` checks the cache and calls `fixed_bev_maps` on a miss. | **Get fixed BEV maps**, **Build fixed BEV maps** per camera |

### Follow the expensive work

- **Saved geometry and input verification.** `SourceFiles` reads and checks protected file hashes for each pair and shares those reads across validations of the pair. `PlaybackSourceStore` reuses image dimensions by content hash and normalized calibration records while the dataset file is current. `verified_frame` compares decoded MP4 pixels with the archived PNG on first use and checks the decoded pixel hash when revisiting the same archive. The homography checks still run through `resolve_pair_homography` in `TrailerView_zero_to_one/cuboid_pose/homography_binding.py`.
- **Map building and remap.** `fixed_bev_maps` prepares the inverse and a small ray-angle lookup table, then builds the 1500 × 1500 maps in blocks of up to 128 rows. It runs the ray-matrix multiply through OpenCV and reuses intermediate values in the Mei lens and mask calculations. **Max call ms** is the slowest tile and **Total ms** sums the tiles for one camera. `Playback.fixed_map` keeps one entry per camera, keyed by lens parameters and the effective transform. `Playback.remap_fixed_camera` samples the covered rectangle and leaves the outside black.
- **PNG work.** `encode_png` uses lossless OpenCV compression and `png_base64` formats it for the browser. **Pair** measures wall-clock time across the parallel encodes. Split also reuses the reference coverage PNG while its map stays current. **Encode renderer input PNGs** appears when Ground BEV uses the shared fallback, which accepts encoded image bytes.
- **Ground BEV and Perspective.** The direct Ground BEV path in `render_bev` uses the Fixed BEV maps and their validity mask on the decoded frames. The shared fallback remains in `render_shared_bev` and calls `surface_canvas_preview` in the sibling project. Perspective keeps the usual and the most recent adjusted preview maps for each camera. The focal length can change to keep observed corners inside the view. Follow **Build wide perspective maps**, **Remap wide perspective**, and **Encode preview JPEG** or **Encode wide perspective PNG**.
- **Pose fitting.** `calibrated_pose` in `playback_pose.py` uses rectified corners to fit the joint metric pose through `calibrated_scenes` in the sibling project's `cuboid_pose/metric_cuboid.py`. Recording can reuse the same result across views. The fallback `pose_reconstruction` calls the independent full-corner fits in `pinned_cuboid.py` and skips the editor's leave-one-corner-out diagnostics. Pose results are cached by their inputs. Use a fresh launcher process for each view when comparing cold fits.

### Native replay files

- [native_preview.py](native_preview.py) contains the Python replay loop. `Playback.prepare_fixed_bev` checks that the clip uses one calibration and mapping, builds both maps at startup, and converts them with `cv2.convertMaps`. `replay` remaps each camera directly into its half of a reusable NumPy output image.
- [cpp/bev.cpp](cpp/bev.cpp) contains the native C++ equivalents. `prepareBev` checks the saved run and fixed calibration. `buildMap` traces rays per output pixel in parallel, and `BevMap::render` calls `cv::remap`. [cpp/main.cpp](cpp/main.cpp) calls `BevMap::render` twice for each matched pair. The C++ **Projection maps** startup timing also covers reading and validating the saved geometry.
