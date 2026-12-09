# TrailerView Play

TrailerView Play reads two synchronized MP4s and their COCO JSON files. The Run screen offers Original fisheye, Perspective, Ground BEV, and Container Split.

## Playback performance

At **1 fps**, the player has **1,000 ms per synchronized camera pair**. Fixed BEV preview was the only profiled view within that budget after the first pair.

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

Open the localhost URL printed in the terminal. Run `python3 run.py --check` to verify both videos, their label files, and the assigned geometry. A fresh run reads edits to JSON files.

Choose a view, then press **Play**. The browser holds the displayed frame pair and prepares at most one upcoming pair in memory. You can pause, step, or scrub to a specific frame. The timing readout shows server processing time and the time from requesting the pair until its images are decoded in the browser.

### Live-style preview

Select **Fixed BEV preview** and press **Play**. It shows both cameras using the saved ground mapping. Each pair is read and warped on demand. The first pair builds the projection maps, which are reused while the calibration and ground mapping stay the same. This view needs no container pose or seam.

**Skip late frames** keeps playback near the video clock when processing falls behind. Turn it off to see every pair. Recording always uses sequential playback.

### Native Fixed BEV replay and timing

Run the two commands separately from this directory to measure the same two-camera Fixed BEV at 30 pairs per second. Omit `--fps 30` to replay at the original video speed.

```sh
python3 run.py --native --fps 30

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
- Browser display responses contain the lossless rendered frames, masks, and overlay data. With `--save`, the browser explicitly sends the rendered canvases to `recording.py` for MP4 encoding.
