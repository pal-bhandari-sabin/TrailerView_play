# TrailerView Play

TrailerView Play reads two synchronized MP4s and their COCO JSON files. The Run screen offers Original fisheye, Perspective, Ground BEV, and Container Split.

## Run

Keep `TrailerView_play/` and `TrailerView_zero_to_one/` as sibling folders. The launcher uses the source project's Python environment and its NumPy, OpenCV, and SciPy packages. Use Linux, macOS, or WSL for the source editor's POSIX dependencies.

```sh
python3 run.py
```

Open the localhost URL printed in the terminal. Run `python3 run.py --check` to verify both videos, their label files, and the assigned geometry. A fresh run reads edits to JSON files.

Choose a view, then press **Play**. At 1 fps, each synchronized pair is displayed for one second. The player starts processing the next pair while the current one is on screen. Display playback caches each rendered frame in `.playback-cache/`. To prepare every view before pressing Play, run `python3 run.py --prepare` once, then launch normally. On a cache miss, the first request renders that view and saves it for later runs. Preparation takes time and uses disk space proportional to the number of frames and views. The player still verifies the video pixels and the relevant source geometry before using a prepared response. Changes to the inputs or renderer trigger a fresh render. You can remove the cache to reclaim the space. You can also pause, step, or scrub to a specific frame.

### Live-style preview

Select **Fixed BEV preview** and press **Play**. It shows both cameras using the saved ground mapping. Each pair is read and warped on demand. The first pair builds the projection maps, which are reused while the calibration and ground mapping stay the same. This view needs no container pose or seam.

The preview enables **Skip late frames**. When processing falls behind, the player requests the pair closest to the current playback time and skips any overdue pairs in between. You can use this option with the other views or turn it off to see every pair. Recording always uses sequential playback.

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

The player checks that each decoded frame matches the SHA-256-verified archived original from the sibling source project. It uses that project's saved homography results and original read-only geometry code. The per-video JSON supplies the observed corners for both the overlay and the runtime cuboid fit. When updating the inputs, preserve the matching frame indices and pair IDs. Refresh the full export when the source calibration or ground pair changes.

## Developer guide

- `playback.py` → `Playback.read_pair` reads from one open decoder per MP4 and seeks when requests fall out of sequence. It validates the COCO annotations and matches each decoded frame to its archived original.
- `playback.py` → `render_perspective` reuses the source GUI's wide Mei rectification. It projects the measured and fitted corners into the view. The separate **Show predicted points** option uses yellow prime labels such as `3′` in Perspective and Ground BEV.
- `playback.py` → `render_bev` and `render_split` reuse the saved homography and source BEV renderers. Full-frame BEV uses a 1500 × 1500 raster and a 6 m setting for the central metric region. Container Split shows the ground footprint and seam over the aligned camera imagery.
- `run.py` serves relative paths and the local `/api/frame/<index>/<view>` endpoint. `player.js` decodes the response and draws both cameras on a shared timeline.
- Prepared display responses contain the lossless rendered frames, masks, and overlay data. Recording renders all required views together. With `--save`, the browser sends the rendered canvases to `recording.py` for MP4 encoding. The runtime keeps no generated PNG files on disk.
