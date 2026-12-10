'use strict';

function initializeFrameDebug(options, fps) {
  const panel = document.getElementById('debug-panel');
  const link = document.getElementById('debug-link');
  const content = document.getElementById('debug-content');
  const status = document.getElementById('debug-status');
  const sampleSelect = document.getElementById('debug-sample');
  const kindSelect = document.getElementById('debug-kind');
  const trackSelect = document.getElementById('debug-track');
  const history = document.getElementById('debug-history');
  const rows = document.getElementById('debug-rows');
  const modeNames = {raw: 'Original fisheye', perspective: 'Perspective', bev: 'Ground BEV',
    split: 'Container split', fixed: 'Fixed BEV'};
  const period = 1000 / fps;
  const threshold = options.threshold_ms;
  const format = ms => ms.toFixed(2);
  const percent = (value, scale) => value / scale * 100 + '%';
  const samples = [];
  let lastSequence = 0, timer, fetching = false, fetchError = false;

  function describe(sample) {
    return `#${sample.sequence} · Frame ${sample.index} · ${modeNames[sample.mode] || sample.mode}` +
      (sample.record ? ' · Recording' : '') + (sample.status === 'error' ? ' · Error' : '');
  }

  function drawHistory(sample, kind) {
    const operation = trackSelect.value;
    const similar = samples.filter(item => item.mode === sample.mode && item.record === sample.record).slice(-24);
    const points = similar.map(item => ({item, stage: item[kind].find(entry => entry.name === operation)}));
    const scale = Math.max(threshold, ...points.map(({stage}) => stage?.ms || 0));
    document.getElementById('debug-scale').textContent = format(scale) + ' ms';
    const focused = history.contains(document.activeElement) ? document.activeElement.dataset.sequence : null;
    history.style.setProperty('--threshold', percent(threshold, scale));
    history.setAttribute('aria-label', `Recent ${operation || 'operation'} timings in milliseconds by frame pair`);
    history.replaceChildren(...points.map(({item, stage}) => {
      const column = document.createElement('button');
      column.type = 'button';
      column.className = 'debug-column';
      column.dataset.sequence = item.sequence;
      column.setAttribute('aria-pressed', String(item.sequence === sample.sequence));
      column.title = describe(item) + (stage ? ` · ${format(stage.ms)} ms` : ' · No timing');
      column.setAttribute('aria-label', column.title);
      const value = document.createElement('span');
      value.className = 'debug-column-value';
      if (stage?.over_threshold) value.classList.add('debug-slow');
      value.style.height = percent(stage?.ms || 0, scale);
      const label = document.createElement('span');
      label.className = 'debug-column-label';
      label.textContent = item.index;
      column.append(value, label);
      column.addEventListener('click', () => {
        sampleSelect.value = item.sequence;
        render();
        history.querySelector('[aria-pressed="true"]')?.focus();
      });
      return column;
    }));
    if (focused) history.querySelector(`[data-sequence="${focused}"]`)?.focus({preventScroll: true});
  }

  function render() {
    const sample = samples.find(item => String(item.sequence) === sampleSelect.value) || samples.at(-1);
    if (!sample) return;
    content.hidden = false;
    const kind = kindSelect.value;
    const functions = kind === 'functions';
    const timings = [...sample[kind]].sort((a, b) => b.ms - a.ms);
    const slow = timings.filter(entry => entry.over_threshold).length;
    status.textContent = `${describe(sample)} · ${slow} of ${timings.length} over ${threshold} ms`;
    const total = sample.stages.find(stage => stage.name === 'Server frame total');
    if (total?.ms > period) status.textContent += ` · Over the ${period.toFixed(0)} ms frame interval`;
    document.getElementById('debug-threshold').textContent =
      `Dashed line at ${threshold} ms. Frame interval ${period.toFixed(0)} ms at ${fps} fps. Timings can overlap.`;
    document.getElementById('debug-detail-column').textContent = functions ? 'Self ms' : 'Max call ms';
    document.getElementById('debug-table-title').textContent = functions
      ? 'Functions by total time' : 'Frame stages by total time';

    const tracked = trackSelect.value;
    trackSelect.replaceChildren(...timings.map(entry => new Option(entry.name, entry.name)));
    if (timings.some(entry => entry.name === tracked)) trackSelect.value = tracked;
    else if (!functions && total) trackSelect.value = total.name;
    trackSelect.disabled = !timings.length;
    drawHistory(sample, kind);

    const scale = Math.max(threshold, ...timings.map(entry => entry.ms));
    rows.replaceChildren(...timings.map(entry => {
      const row = document.createElement('tr');
      const operation = document.createElement('th');
      operation.scope = 'row';
      operation.textContent = entry.name;
      const bar = document.createElement('span');
      bar.className = 'debug-bar';
      bar.setAttribute('aria-hidden', 'true');
      bar.style.setProperty('--value', percent(entry.ms, scale));
      bar.style.setProperty('--threshold', percent(threshold, scale));
      operation.append(bar);
      const totalCell = row.insertCell();
      totalCell.textContent = format(entry.ms);
      if (entry.over_threshold) {
        row.classList.add('debug-slow');
        totalCell.textContent += ' ▲';
        totalCell.setAttribute('aria-label', `${format(entry.ms)} ms, over threshold`);
      }
      const detailCell = row.insertCell();
      detailCell.textContent = format(functions ? entry.self_ms : entry.max_ms);
      if (!functions && entry.max_over_threshold) {
        detailCell.textContent += ' ▲';
        detailCell.classList.add('debug-slow-call');
        detailCell.setAttribute('aria-label', `${format(entry.max_ms)} ms, single call over threshold`);
      }
      row.insertCell().textContent = entry.calls;
      row.prepend(operation);
      return row;
    }));
  }

  async function refresh() {
    if (fetching || !panel.open) return;
    fetching = true;
    try {
      const response = await fetch(`api/debug?after=${lastSequence}`, {cache: 'no-store'});
      if (!response.ok) throw new Error('Timing history is unavailable.');
      const update = await response.json();
      if (update.samples.length) {
        const selected = sampleSelect.value;
        samples.push(...update.samples);
        if (samples.length > 120) samples.splice(0, samples.length - 120);
        lastSequence = samples.at(-1).sequence;
        sampleSelect.replaceChildren(new Option('Latest processed pair', ''),
          ...[...samples].reverse().map(sample => new Option(describe(sample), sample.sequence)));
        if (samples.some(sample => String(sample.sequence) === selected)) sampleSelect.value = selected;
      }
      if (update.samples.length || fetchError) render();
      if (!samples.length) status.textContent = 'Play or step a frame to collect timings.';
      fetchError = false;
    } catch (error) {
      fetchError = true;
      status.textContent = error.message;
    } finally {
      fetching = false;
      if (panel.open) timer = setTimeout(refresh, 1000);
    }
  }

  document.getElementById('debug-kind-control').hidden = !options.functions;
  panel.hidden = link.hidden = false;
  link.addEventListener('click', () => { panel.open = true; });
  panel.addEventListener('toggle', () => {
    clearTimeout(timer);
    if (panel.open) void refresh();
  });
  sampleSelect.addEventListener('change', render);
  kindSelect.addEventListener('change', render);
  trackSelect.addEventListener('change', () => {
    const sample = samples.find(item => String(item.sequence) === sampleSelect.value) || samples.at(-1);
    if (sample) drawHistory(sample, kindSelect.value);
  });
}
