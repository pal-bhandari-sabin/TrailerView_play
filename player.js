'use strict';

const byId = id => document.getElementById(id);
const cameras = ['camera1', 'camera2'];
const modes = Array.from(document.querySelectorAll('[data-mode]'));
const cameraColors = { camera1: '#75ccf6', camera2: '#e78bcf' };
const recordingViews = ['perspective', 'bev', 'split'];
const viewName = view => modes.find(button => button.dataset.mode === view).textContent;
let manifest, playing = false, timer, index = 0, mode = 'raw', renderId = 0, shown;
let recording = Promise.resolve(), recordingClient, recordingNumber = 0, lastRecordedIndex;
let playbackVersion = 0, loading = Promise.resolve(), requestedFrame;

function showStatus(message, error = false) {
  const status = byId('status');
  status.textContent = message;
  status.toggleAttribute('data-error', error);
}

function syncModeControls(currentMode) {
  modes.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mode === currentMode)));
  byId('pin-control').hidden = currentMode === 'split' || currentMode === 'fixed';
  byId('prediction-control').hidden = currentMode !== 'perspective' && currentMode !== 'bev';
  byId('lossless-control').hidden = manifest.save || currentMode === 'split';
}

function frameQuery(view, record) {
  if (record) return '?record=1';
  if (manifest.save || view === 'split' || byId('lossless').checked) return '';
  const predictions = (view === 'perspective' || view === 'bev') && byId('predictions').checked;
  return predictions ? '?preview=1&predictions=1' : '?preview=1';
}

function decodeView(frame, view) {
  const data = frame.views[view];
  const layers = view === 'split' ? [data.reference, data.reference_mask, data.donor] : cameras.map(camera => data[camera]);
  return Promise.all(layers.map(async layer => {
    const image = new Image();
    image.src = (frame.canvas_sizes ? 'data:image/jpeg;base64,' : 'data:image/png;base64,') + layer;
    await image.decode();
    return image;
  }));
}

function loadFrame(frameIndex, view, record) {
  const version = playbackVersion;
  const query = frameQuery(view, record);
  if (requestedFrame?.version === version && requestedFrame.frameIndex === frameIndex &&
      requestedFrame.view === view && requestedFrame.query === query) {
    return requestedFrame.operation;
  }
  const operation = loading.then(async () => {
    if (version !== playbackVersion) return null;
    const start = performance.now();
    const response = await fetch('api/frame/' + frameIndex + '/' + view + query, { cache: 'no-store' });
    if (version !== playbackVersion) {
      await response.body?.cancel();
      return null;
    }
    const frame = await response.json();
    if (version !== playbackVersion) return null;
    if (!response.ok) throw new Error(frame.error || 'Could not process the video frame.');
    const images = await decodeView(frame, view);
    return {frame, images, view, query, readyMs: performance.now() - start};
  });
  // Keep one in-flight request and skip queued work superseded by a seek or view change.
  const request = {version, frameIndex, view, query, operation};
  requestedFrame = request;
  loading = operation.catch(() => {}).then(() => {
    if (requestedFrame === request) requestedFrame = undefined;
  });
  return operation;
}

function drawCamera(canvas, image, camera, points, predictions, size) {
  [canvas.width, canvas.height] = size || [image.naturalWidth, image.naturalHeight];
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  if (points || predictions) drawKeypoints(canvas, camera, points, predictions);
}

function drawKeypoints(canvas, camera, points = [], predictions = []) {
  const ctx = canvas.getContext('2d');
  const displayScale = Math.min(canvas.clientWidth / canvas.width, canvas.clientHeight / canvas.height) || 1;
  const unit = 1 / displayScale;
  const predictionColor = '#ffe066';
  const point = number => {
    const offset = (number - 1) * 3;
    if (points[offset + 2]) return [...points.slice(offset, offset + 3), false];
    return [predictions[offset], predictions[offset + 1], predictions[offset + 2], true];
  };
  ctx.save();
  ctx.lineWidth = 2 * unit;
  for (const [start, end] of manifest.skeleton) {
    const [ax, ay, av, ap] = point(start), [bx, by, bv, bp] = point(end);
    if (!av || !bv) continue;
    ctx.strokeStyle = ap !== bp ? '#ff4d4d' : ap ? predictionColor : cameraColors[camera];
    ctx.setLineDash(ap || bp ? [unit, 8 * unit] : []);
    ctx.lineCap = ap || bp ? 'round' : 'butt';
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = '#101923';
  ctx.font = 'bold ' + (12 * unit) + 'px system-ui';
  ctx.lineJoin = 'round';
  ctx.textBaseline = 'middle';
  manifest.keypoints.forEach((_, i) => {
    const id = i + 1;
    const [x, y, visible, predicted] = point(id);
    if (!visible) return;
    ctx.fillStyle = predicted ? predictionColor : cameraColors[camera];
    ctx.beginPath();
    ctx.arc(x, y, 4 * unit, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fill();
    const labelX = Math.min(canvas.width - 15 * unit, x + 8 * unit);
    const labelY = Math.max(7 * unit, Math.min(canvas.height - 7 * unit, y));
    const label = String(id) + (predicted ? '′' : '');
    ctx.strokeText(label, labelX, labelY);
    ctx.fillText(label, labelX, labelY);
  });
  ctx.restore();
}

function drawCameraView(canvas, frame, view, image, camera, showPins, showPredictions) {
  const points = view === 'raw' ? frame.annotations[camera].keypoints : frame.projected_keypoints[view]?.[camera];
  const predictions = frame.predicted_keypoints?.[view]?.[camera];
  drawCamera(canvas, image, camera, showPins ? points : undefined, showPredictions ? predictions : undefined,
             frame.canvas_sizes?.[camera]);
}

function drawSplit(canvas, frame, images) {
  const data = frame.views.split;
  const footprint = SyntheticBlend.buildFootprint(data.ground_points);
  if (footprint.status !== 'ok') throw new Error(footprint.reason);
  [canvas.width, canvas.height] = data.size;
  const split = SyntheticBlend.footprintSplit(data.size, footprint.quad);
  SyntheticBlend.drawFootprintSplit(canvas, split, ...images);
}

function joinCanvases(canvases) {
  const canvas = document.createElement('canvas');
  const width = canvases.reduce((total, panel) => total + panel.width, 0);
  const height = Math.max(...canvases.map(panel => panel.height));
  canvas.width = width + width % 2;
  canvas.height = height + height % 2;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#101923';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  let x = 0;
  for (const panel of canvases) {
    ctx.drawImage(panel, x, 0);
    x += panel.width;
  }
  return canvas;
}

function drawExportPanels(view, frame, images, showPins, showPredictions) {
  const displayed = byId(view === 'split' ? 'split-view' : 'cameras');
  // Give offscreen canvases the same layout as the displayed view so overlay sizes match.
  const wrapper = document.createElement('div');
  wrapper.style.position = 'fixed';
  wrapper.style.visibility = 'hidden';
  wrapper.style.width = displayed.parentElement.clientWidth + 'px';
  const layout = displayed.cloneNode(true);
  layout.hidden = false;
  layout.removeAttribute('id');
  layout.querySelectorAll('[id]').forEach(element => element.removeAttribute('id'));
  wrapper.append(layout);
  displayed.after(wrapper);
  const panels = Array.from(layout.querySelectorAll('canvas'));
  try {
    if (view === 'split') {
      drawSplit(panels[0], frame, images);
    } else {
      cameras.forEach((camera, i) => {
        drawCameraView(panels[i], frame, view, images[i], camera, showPins, showPredictions);
      });
    }
    return panels;
  } finally {
    wrapper.remove();
  }
}

async function exportView(result, view, showPins, showPredictions) {
  let panels;
  if (view === result.view) {
    panels = view === 'split' ? [byId('split')] : cameras.map(byId);
  } else {
    const images = await decodeView(result.frame, view);
    panels = drawExportPanels(view, result.frame, images, showPins, showPredictions);
  }
  const joined = joinCanvases(panels);
  return new Promise((resolve, reject) => {
    joined.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not encode recording frame.')));
  });
}

function recordFrame(result, showPins, showPredictions) {
  const frameIndex = result.frame.index;
  if (frameIndex === lastRecordedIndex) return recording;
  lastRecordedIndex = frameIndex === manifest.frames - 1 ? undefined : frameIndex;
  const frames = Promise.all(recordingViews.map(view => exportView(result, view, showPins, showPredictions)));
  recording = Promise.all([recording.catch(() => {}), frames]).then(async ([, images]) => {
    const parts = images.flatMap(blob => {
      const length = new DataView(new ArrayBuffer(4));
      length.setUint32(0, blob.size);
      return [length, blob];
    });
    const body = new Blob(parts, {type: 'application/octet-stream'});
    const path = `api/save/${recordingClient}/${recordingNumber}/${frameIndex}`;
    const send = async () => {
      const response = await fetch(path, {method: 'POST', body});
      return {ok: response.ok, data: await response.json()};
    };
    const {ok, data} = await send().catch(send);
    if (!ok) throw new Error(data.error || 'Could not save the playback frame.');
    recordingNumber++;
    return data.saved;
  }).catch(error => {
    if (lastRecordedIndex === frameIndex) lastRecordedIndex = undefined;
    throw error;
  });
  return recording;
}

function showDetails(frame) {
  const details = byId('metadata');
  details.replaceChildren();
  const rows = [
    ['Pair', frame.pair_name],
    ['Pair ID', frame.pair_id],
    ['Homography run', frame.homography],
    ...cameras.map((camera, i) => {
      const data = frame.annotations[camera];
      const keys = manifest.keypoints
        .map((name, number) => data.keypoints[number * 3 + 2] > 0 ? (number + 1) + ' ' + name : '')
        .filter(Boolean);
      return ['Camera ' + (i + 1), data.filename + ' · ' + keys.join(', ')];
    })
  ];
  for (const [label, value] of rows) {
    const term = document.createElement('dt');
    const description = document.createElement('dd');
    term.textContent = label;
    description.textContent = value;
    details.append(term, description);
  }
}

function cancelAdvance() {
  playbackVersion += 1;
  clearTimeout(timer);
}

function stop({finishPreview = false} = {}) {
  playing = false;
  if (!finishPreview) cancelAdvance();
  byId('play').textContent = 'Play';
}

async function showFrame(pending) {
  const request = ++renderId;
  const currentMode = mode;
  const frameIndex = index;
  const record = manifest.save && playing;
  try {
    let result = shown;
    if (result?.frame.index !== frameIndex || result?.view !== currentMode ||
        result.query !== frameQuery(currentMode, record)) {
      showStatus(`Loading ${viewName(currentMode)} · Frame ${frameIndex}…`);
      if (pending) {
        const next = await pending;
        if (next.error) throw next.error;
        result = next.value;
      } else {
        result = await loadFrame(frameIndex, currentMode, record);
      }
    }
    if (!result || request !== renderId) return false;
    const {frame, images} = result;
    const split = currentMode === 'split';
    byId('cameras').hidden = split;
    byId('split-view').hidden = !split;
    const showPins = byId('pins').checked;
    const showPredictions = byId('predictions').checked;
    if (split) {
      drawSplit(byId('split'), frame, images);
    } else {
      cameras.forEach((camera, i) => {
        drawCameraView(byId(camera), frame, currentMode, images[i], camera, showPins, showPredictions);
        byId(camera + '-file').textContent = frame.annotations[camera].filename;
      });
    }
    shown = result;
    byId('prediction-control').hidden = !frame.predicted_keypoints?.[currentMode];
    byId('timeline').value = frame.index;
    byId('timeline').setAttribute('aria-valuetext', 'Frame ' + frame.index);
    byId('position').textContent = 'Frame ' + frame.index + ' / ' + (manifest.frames - 1) +
      ' · ' + (frame.index / manifest.fps).toFixed(1) + ' s';
    byId('timing').textContent = frame.processing_ms === undefined ? '' :
      'Server ' + frame.processing_ms.toFixed(1) + ' ms · Ready ' + result.readyMs.toFixed(1) + ' ms';
    byId('previous').disabled = frame.index === 0;
    byId('next').disabled = frame.index === manifest.frames - 1;
    byId('details').hidden = false;
    showDetails(frame);
    if (record) {
      showStatus('Saving frame ' + frameIndex + '…');
      const folder = await recordFrame(result, showPins, showPredictions);
      if (request !== renderId) return false;
      showStatus(folder ? 'Saved videos to ' + folder : '');
    } else {
      showStatus('');
    }
    return true;
  } catch (error) {
    if (request === renderId) {
      stop();
      showStatus(error.message, true);
    }
    return false;
  }
}

function scheduleAdvance(displayTime = performance.now()) {
  const period = 1000 / manifest.fps;
  const last = manifest.frames - 1;
  if (index === last) {
    timer = setTimeout(stop, period);
    return;
  }
  // Anchor deadlines to the source cadence so drawing time doesn't accumulate.
  // Rebase after a stall to avoid a burst or a jump to the end of the clip.
  const now = performance.now();
  const skip = !manifest.save && byId('latest').checked && now - displayTime >= period;
  const next = Math.min(last, index + (skip ? 2 : 1));
  const due = Math.max(displayTime + (next - index) * period, now + period / 2);
  const pending = loadFrame(next, mode, manifest.save).then(value => ({value}), error => ({error}));
  timer = setTimeout(async () => {
    if (!playing) return;
    index = next;
    if (await showFrame(pending) && playing) scheduleAdvance(due);
  }, Math.max(0, due - performance.now()));
}

async function showAndContinue() {
  const version = playbackVersion;
  if (await showFrame() && playing && version === playbackVersion) {
    scheduleAdvance();
  }
}

function togglePlayback() {
  if (playing) {
    // A newly selected view can finish drawing while the playhead is paused.
    const finishPreview = !manifest.save && shown?.view !== mode;
    stop({finishPreview});
    if (finishPreview) return;
    renderId += 1;
    if (shown) index = shown.frame.index;
    showStatus(shown && shown.view !== mode ? `Paused · Showing ${viewName(shown.view)}` : '');
    return;
  }
  playing = true;
  byId('play').textContent = 'Pause';
  if (index === manifest.frames - 1) index = 0;
  void showAndContinue();
}

function selectMode(nextMode) {
  if (nextMode !== mode) {
    // When playback is advancing, compare views on the frame the user can see.
    if (playing && shown) index = shown.frame.index;
    if (manifest.save) stop();
    else cancelAdvance();
    mode = nextMode;
    syncModeControls(mode);
  } else if (playing) {
    return;
  }
  void showAndContinue();
}

function seek(frame) {
  stop();
  index = Math.max(0, Math.min(frame, manifest.frames - 1));
  void showFrame();
}

async function initialize() {
  const response = await fetch('api/sequence', { cache: 'no-store' });
  if (!response.ok) throw new Error('Could not read the playback inputs. Check the launcher.');
  manifest = await response.json();
  byId('sequence-summary').textContent = `${manifest.fps} fps · ${manifest.frames} synchronized pairs`;
  if (manifest.debug) initializeFrameDebug(manifest.debug, manifest.fps);
  if (manifest.save) recordingClient = crypto.randomUUID();
  byId('timeline').max = manifest.frames - 1;
  showStatus('Choose a view to preview, or press Play.');
  byId('next').disabled = manifest.frames < 2;
  byId('play').disabled = byId('timeline').disabled = byId('pins').disabled = false;
  byId('predictions').disabled = false;
  byId('lossless-control').hidden = manifest.save;
  byId('lossless').disabled = manifest.save;
  byId('latest-control').hidden = manifest.save;
  byId('latest').disabled = manifest.save;
  modes.forEach(button => {
    if (manifest.save && button.dataset.mode === 'fixed') {
      button.hidden = true;
      return;
    }
    button.disabled = false;
    button.addEventListener('click', () => selectMode(button.dataset.mode));
  });
  byId('play').addEventListener('click', togglePlayback);
  byId('previous').addEventListener('click', () => seek(index - 1));
  byId('next').addEventListener('click', () => seek(index + 1));
  byId('timeline').addEventListener('input', event => seek(Number(event.target.value)));
  byId('pins').addEventListener('change', () => { if (shown?.view === mode && shown.frame.index === index) seek(index); });
  for (const id of ['predictions', 'lossless']) {
    byId(id).addEventListener('change', () => {
      if (manifest.save) {
        if (shown?.view === mode && shown.frame.index === index) seek(index);
        return;
      }
      cancelAdvance();
      if (shown?.view === mode) index = shown.frame.index;
      void showAndContinue();
    });
  }
}

initialize().catch(error => showStatus(error.message, true));
