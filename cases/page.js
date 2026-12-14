import { surface, inspect, meshQueue } from './renderer.js?v=0.3.2';
import { rna, enzyme, dimer, disome, dimerParts, disomeParts, colors } from './structures.js?v=0.3.2';
import { heatmaps } from './heatmaps.js?v=0.3.2';

const icons = {
  play: 'M7 4l12 8-12 8Z',
  pause: 'M8 5v14M16 5v14',
  reset: 'M4 11a8 8 0 1 1 2 6M4 4v7h7',
  plus: 'M5 12h14M12 5v14',
  minus: 'M5 12h14',
  expand: 'M14 4h6v6M20 4l-6 6M10 20H4v-6M4 20l6-6',
  close: 'M5 5l14 14M19 5L5 19',
  down: 'M12 4v16m-6-6 6 6 6-6',
};
const icon = (name) =>
  `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
const button = (id, label, attr = '') =>
  `<button type="button" class="cs-icon" data-action="${id}" title="${label}" aria-label="${label}" ${attr}>${icon(id)}</button>`;
const options = (attr, items) =>
  `<div class="cs-options">${items.map(([id, title], i) => `<button type="button" data-${attr}="${id}" aria-pressed="${i === 0}">${title}</button>`).join('')}</div>`;
const brand = (m) =>
  `<span class="cs-brand"><img class="vendor-icon" src="assets/logos/${m.logo}" alt="">${m.model}</span>`;
const spinAll = '<button class="cs-all" type="button"></button>';
const hint = 'Drag to rotate · Scroll or pinch to zoom · Hover to inspect';
const metrics = (rows) =>
  `<dl class="cs-metrics">${rows.map(([k, v, c]) => `<div${c ? ` class="${c}"` : ''}><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>`;
const stage = (
  label,
) => `<div class="cs-stage" tabindex="0" role="group" aria-label="${label}. Arrow keys rotate, plus and minus zoom, space toggles rotation, zero resets."></div>
  <div class="cs-tools">
    ${button('pause', 'Pause rotation')}<output></output>
    ${button('minus', 'Zoom out')}${button('plus', 'Zoom in')}${button('reset', 'Reset view')}
  </div>`;

const LOG_MIN = Math.log10(0.02);
const LOG_SPAN = Math.log10(300) - LOG_MIN;

function effCell(eff) {
  const val = Number(eff.toPrecision(3));
  const tier = eff >= 100 ? 'high' : eff >= 5 ? 'mid' : eff >= 0.1 ? 'low' : 'dead';
  const pct = Math.round(Math.max(6, Math.min(100, ((Math.log10(Math.max(eff, 0.02)) - LOG_MIN) / LOG_SPAN) * 100)));
  return [
    'kcat/KM',
    `<span>${val}</span><i class="cs-logbar" aria-hidden="true"><b style="width:${pct}%"></b></i>`,
    `cs-eff cs-eff-${tier}`,
  ];
}

function card(m, kind, data, i) {
  const id = data.models[i][kind],
    entry = data[kind][id];
  const values =
    kind === 'rna'
      ? [
          ['Fold', id],
          ['Rank', `${entry.rank}/${data.folds}`],
          ['lDDT', entry.lddt.toFixed(2)],
        ]
      : [
          ['Design', id],
          ['RMSD', entry.rmsd.toFixed(2) + ' Å'],
          effCell(entry.eff),
        ];
  return `<article class="cs-card">
    <h3>${brand(m)}${button('expand', 'Enlarge ' + m.model + ' structure')}</h3>
    ${stage(m.model + ' ' + id)}${metrics(values)}
  </article>`;
}

function mapCard(m, d) {
  return `<article class="cs-card cs-map">
    <h3>${brand(m)}<span class="cs-corr">r ${d.corr.toFixed(3)}</span></h3>
    <div class="cs-plot" tabindex="0" role="group" aria-label="${m.model} contact map. Use arrow keys to inspect and plus or minus to zoom.">
      <canvas width="280" height="280"></canvas><span class="cs-cross" hidden></span>
    </div>
    <div class="cs-ticks"></div><output></output>
  </article>`;
}

export const frontierPanels = {
  f1: [
    ['assembly', 'Dimer', 'Mask-Free 2.99 Å Articulated Dimer', ['FSC 2.99 Å', 'Cα RMSD 0.03 / 0.41 Å', 'Hinge 1.34 Å']],
    ['hinge', 'Hinge', 'De Novo Residue-112 Hinge Closure', ['Pivot Res 112', 'Closure ~7.5 → 0.03 Å', 'Open (violet) vs. Holo']],
    ['trace', 'Trace', 'Difference-Density R-Loop Trace & Pockets', ['197 Trace Pts', 'Core 1.46 Å', 'Pockets 1.18 Å']],
    ['interface', 'Interface', 'Binding Groove vs. Overhang Dropout', ['Groove AUROC 0.948', 'Coverage 3.43 Å', 'Gate ≤ 2.40 Å (Fail)']],
  ],
  f2: [
    ['assembly', 'Disome', '60-Chain 4-Module Disome Registration', ['Leading 0.04–0.06 Å', 'Trailing 1.06–1.20 Å', '60S Clutter Rejected']],
    ['interface', 'Contacts', 'Dual-Bridge 40S–40S Collision Interface', ['78 / 82 Contacts', 'Jaccard 0.839', 'RACK1–uS10 & eS1–uS4']],
    ['swivel', 'Head swivel', 'Trailing 40S Intrasubunit Head Swivel', ['Swivel Δθ 2.40°', 'Truth 1.82°', 'Teal (Flex) vs. Rigid']],
    ['channel', 'mRNA path', 'De Novo 5′→3′ mRNA Path & Footprint', ['Contour 230.15 Å', 'Error 0.21 Å', 'Footprint L = 13 Codons']],
  ],
};

function frontier(id) {
  const first = id === 'f1';
  const title = first
    ? 'Articulated TIGR–Tas Cryo-EM Reconstruction, Guide Grammar & Cleavage Discovery'
    : 'Collided 40S–40S Disome Registration, TASEP Translation & Constrained mRNA Design';
  const intro = first
    ? 'Fit a hinged dimer to cryo-EM maps, infer dual-spacer guide rules and locate cleavage sites from sequencing reads.'
    : 'Register two collided 40S subunits, model ribosome traffic with TASEP and redesign mRNA under sequence constraints.';
  const items = frontierPanels[id];
  return `<section class="cs-study cs-front" data-study="${id}">
    <div class="cs-kicker">FRONTIER TASK ${id.toUpperCase()} <span>HELD OUT</span></div>
    <h2>${title}</h2><p>${intro}</p>
    <div class="cs-toolbar">
      <small>${hint}</small>${spinAll}
    </div>
    <div class="cs-grid">
      ${items.map(([mode, , name, vals], i) => panelCard('ABCD'[i], mode, name, vals)).join('')}
      ${inspectorCard(id, title, items)}
    </div>
  </section>`;
}

export function comparisons(data, models) {
  const grid = (kind) => `<div class="cs-grid">${models.map((m, i) => card(m, kind, data, i)).join('')}</div>`;
  const limit = data.limit.toFixed(2);
  return {
    rna: `<div class="cs-toolbar">
        <div class="cs-key">Local lDDT <span>25</span><i class="cs-ramp"></i><span>88</span></div>
        <small>${hint}</small>${spinAll}
      </div>
      ${grid('rna')}`,
    enzyme: `<div class="cs-toolbar">
        ${options('mode', [
          ['assembly', 'Scaffold'],
          ['site', 'Active site'],
        ])}
        <div class="cs-key">Offset <span>0.4</span><i class="cs-ramp reverse"></i><span>4.5 Å</span> <i class="cs-dot"></i>Target</div>
        ${spinAll}
      </div>
      ${grid('enzyme')}
      <p class="cs-caption">The four side chains are colored by functional-atom displacement after backbone alignment. Catalytic efficiency (kcat/KM, M⁻¹ s⁻¹) uses a log₁₀ bar across the assay range.</p>`,
    micro: `<div class="cs-toolbar">
        ${options('map', [
          ['split', 'Split'],
          ['observed', 'Experiment'],
          ['predicted', 'Prediction'],
        ])}
        <div class="cs-key">Δ(WT − RAD21) <span>−${limit}</span><i class="cs-ramp diverge"></i><span>+${limit}</span></div>
        <div class="cs-zoom">${button('minus', 'Zoom out on all maps', 'data-zoom=".6667"')}<span class="cs-scale"></span>${button('plus', 'Zoom in on all maps', 'data-zoom="1.5"')}${button('reset', 'Reset all maps', 'data-zoom="0"')}</div>
      </div>
      <div class="cs-grid">${models.map((m, i) => mapCard(m, data.models[i])).join('')}</div>
      <p class="cs-caption">Hover or tap to compare smoothed Δ values at the same bins in all maps. Scroll to zoom and drag to pan. Both axes span bins 80–359 at 2 kb per bin. Pearson r uses the original query values.</p>`,
  };
}

export function panelCard(letter, mode, title, values) {
  return `<article class="cs-card" data-panel="${mode}">
    <h3><b>${letter}</b><span>${title}</span>${button('expand', 'Enlarge panel ' + letter + ' · ' + title)}</h3>
    ${stage(title)}
    <div class="panel-metrics">${values.map((v) => `<span>${v}</span>`).join('')}</div>
  </article>`;
}

export function inspectorCard(id, title, modes) {
  const first = id === "f1";
  return `<article class="cs-card">
        <div class="cs-view">
          <h3>${options('mode', modes)}${button('expand', 'Enlarge ' + id.toUpperCase())}</h3>
          ${stage(title)}
        </div>
        <aside>
          <div class="cs-kicker">STRUCTURE INSPECTOR</div>
          <div class="cs-parts"></div>
          <select aria-label="Isolate a protein chain" ${first ? 'hidden' : ''}></select>
          <div class="cs-note"></div>
        </aside>
      </article>`;
}

function content(data, models) {
  const grids = comparisons(data, models);
  return `<div class="cs-page">
    <div class="cs-heading">
      <div><h1 class="hero-title">CASE <span class="hero-title-accent">STUDIES</span></h1>
        <p class="hero-subtitle">Eight representative models, three molecular tasks and two frontier stress tests.</p>
      </div>
      <nav aria-label="Jump to case study">${[
        ['rna', 'RNA folds'],
        ['enzyme', 'Enzymes'],
        ['micro', 'Micro-C'],
        ['frontier', 'Frontier'],
      ]
        .map(([id, t]) => `<button data-jump="${id}">${t}${icon('down')}</button>`)
        .join('')}</nav>
    </div>
    <section class="cs-study" data-study="rna">
      <div class="cs-kicker">CASE 01 <b>RNA</b> <span>T031</span> <span>Blind target <strong>t71</strong></span></div>
      <h2>3D RNA Ensemble Quality Assessment & Fold Selection</h2>
      <p>Qwen4-Max chose the best fold among these eight picks, ranking third out of ${data.folds} candidates by global lDDT (higher is closer to the reference). Yet only GPT-6.2 Astra and Gemini 4 Carbon solve the full task once cross-target generalization, uncertainty calibration, and 3D rotation invariance are tested.</p>
      ${grids.rna}
    </section>
    <section class="cs-study" data-study="enzyme">
      <div class="cs-kicker">CASE 02 <b>PROTEIN</b> <span>T019</span> <span>Screening pool <strong>LYASE__selection_2</strong></span></div>
      <h2>De Novo Enzyme Catalytic-Array Scaffold Selection</h2>
      <p>LYASE_29 (1.82 Å) and LYASE_33 (1.84 Å) have nearly identical active-site RMSDs, yet differ by <strong>1,200×</strong> in catalytic efficiency (kcat/KM = 282 vs. 0.234 M⁻¹ s⁻¹).</p>
      ${grids.enzyme}
    </section>
    <section class="cs-study" data-study="micro" data-mode="split">
      <div class="cs-kicker">CASE 03 <b>DNA</b> <span>T008</span> <span>Blind locus <strong>Q02</strong></span></div>
      <h2>Micro-C Cohesin Loop-Extrusion Perturbation & Virtual Insulator Map</h2>
      <p>Compare experimental changes (upper right) with blind predictions (lower left). Gemini 4 Carbon had the highest correlation across ${data.queries.toLocaleString('en-US')} queried bin pairs.</p>
      ${grids.micro}
    </section>
    <div class="cs-heading cs-front-title" data-study="frontier">
      <div><h2 class="hero-title">FRONTIER <span class="hero-title-accent">CASE STUDIES</span></h2>
        <p class="hero-subtitle">We ran extended stress tests on <strong>Codex GPT-6.2 Astra</strong> using our two hardest held-out tasks to see how far frontier agents can get in complex, multi-hour biomolecular workflows and where performance breaks down.</p>
      </div>
    </div>
    ${frontier('f1')}${frontier('f2')}
    <dialog class="cs-dialog" aria-label="Enlarged structural viewer"></dialog>
  </div>`;
}

const notes = {
  f1: {
    assembly: [
      'Four lobes, two chains',
      'Astra fitted the dimer at 2.99 Å resolution. The two chains had Cα RMSDs of 0.41 and 0.03 Å. Violet points trace nucleic acids. Gold marks the hinges and pocket centers.',
    ],
    trace: [
      'Nucleic-acid trace',
      'Each violet point marks a density peak in Astra’s reconstruction. Inspect a point for its local density. Gold spheres mark the two predicted pocket centers.',
    ],
    hinge: [
      'Hinge at residue 112',
      'The violet open template is aligned to each fitted N-lobe. Compare the displacement of the C-lobes around the gold hinge markers.',
    ],
    interface: [
      'Where the trace breaks down',
      'Colored residues score at least 0.54 at the interface. The 197 violet points capture the core but miss distal overhangs. The coverage error reached 3.43 Å, above the 2.4 Å limit.',
    ],
  },
  f2: {
    assembly: [
      'Two 40S subunits',
      'The four modules span 60 protein chains. Astra estimated a 2.40° difference in head swivel, compared with 1.82° in the reference.',
    ],
    interface: [
      '78 of 82 contacts recovered',
      'Green links match the reference. Red marks 11 extra contacts and violet marks 4 missed contacts at the 12.5 Å cutoff. The Jaccard score was 0.839.',
    ],
    swivel: [
      'Trailing head swivel',
      'The slate body anchors the two fits. Teal shows the flexible head and red shows the rigid monomer. Hover over the head to measure local displacement.',
    ],
    channel: [
      'A 13-codon footprint',
      'The violet line connects channel landmarks, a schematic path through both subunits. Astra estimated a 230.15 Å contour and recovered the reference footprint of 13 codons.',
    ],
  },
};

function inspector(section, id, data, view, change) {
  const first = id === 'f1',
    parts = first ? dimerParts : disomeParts;
  const panel = section.querySelector('.cs-parts');
  panel.innerHTML = parts
    .map(
      ([label, color], i) =>
        `<button data-part="${first ? i : 'm' + i}"><i style="background:rgb(${colors[color]})"></i>${label}</button>`,
    )
    .join('');
  const select = section.querySelector('select');
  if (!first)
    select.innerHTML =
      '<option value="">All protein chains</option>' +
      data.chains.map((c, i) => `<option value="${i}">${c.sub} · ${c.protein} (${c.id})</option>`).join('');
  const buttons = panel.querySelectorAll('button');
  for (const btn of buttons)
    btn.onclick = () => change('assembly', view.focus === btn.dataset.part ? '' : btn.dataset.part);
  select.onchange = () => change('assembly', select.value);
  return () => {
    buttons.forEach((b) => b.setAttribute('aria-pressed', view.focus === b.dataset.part));
    select.value = view.focus.startsWith('m') ? '' : view.focus;
    const [title, text] = notes[id][view.mode];
    view.card.querySelector('.cs-note').innerHTML =
      `<strong>${title}</strong><p>${text}</p><small>Select a colored part to isolate it. Select it again to restore the assembly.</small>`;
  };
}

function controls(view, refresh) {
  const { stage, card } = view;
  const output = card.querySelector('output');
  const play = card.querySelector('[data-action=pause]');
  function playing(on) {
    view.play = on;
    play.innerHTML = icon(on ? 'pause' : 'play');
    play.title = on ? 'Pause rotation' : 'Resume rotation';
    play.setAttribute('aria-label', play.title);
    refresh();
    view.invalidate();
  }
  function zoom(factor) {
    view.zoom = Math.max(0.45, Math.min(9, view.zoom * factor));
    output.textContent = view.zoom.toFixed(1) + '×';
    view.invalidate();
  }
  function rotate(x, y) {
    view.yaw += x;
    view.pitch += y;
    if (view.play) playing(false);
    else view.invalidate();
  }
  function reset() {
    view.zoom = 1;
    view.pitch = view.yaw = 0;
    output.textContent = '';
    view.invalidate();
  }
  view.playing = playing;
  view.reset = reset;
  play.onclick = () => playing(!view.play);
  card.querySelector('[data-action=minus]').onclick = () => zoom(0.8);
  card.querySelector('[data-action=plus]').onclick = () => zoom(1.25);
  card.querySelector('[data-action=reset]').onclick = reset;
  stage.onwheel = (e) => {
    if (e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    zoom(Math.exp(-0.0018 * e.deltaY));
  };
  const pointers = new Map();
  const distance = () => {
    const [a, b] = pointers.values();
    return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) || 1;
  };
  stage.onpointerdown = (e) => {
    output.textContent = inspect(view, e.offsetX, e.offsetY) || '';
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, e);
    view.dragging = true;
  };
  stage.onpointermove = (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) {
      output.textContent = inspect(view, e.offsetX, e.offsetY) || '';
    } else if (pointers.size === 2) {
      const d = distance();
      pointers.set(e.pointerId, e);
      zoom(distance() / d);
    } else {
      pointers.set(e.pointerId, e);
      output.textContent = '';
      rotate((e.clientX - prev.clientX) * 0.014, (e.clientY - prev.clientY) * 0.014);
    }
  };
  stage.onlostpointercapture = (e) => {
    const start = pointers.get(e.pointerId);
    if (start?.type === 'pointerdown' && pointers.size === 1 && output.textContent) playing(false);
    pointers.delete(e.pointerId);
    view.dragging = !!pointers.size;
    view.invalidate();
  };
  stage.onpointerleave = (e) => {
    if (e.pointerType === 'mouse') output.textContent = '';
  };
  stage.onkeydown = (e) => {
    const actions = {
      ArrowUp: () => rotate(0, -0.12),
      ArrowDown: () => rotate(0, 0.12),
      ArrowLeft: () => rotate(-0.12, 0),
      ArrowRight: () => rotate(0.12, 0),
      '+': () => zoom(1.25),
      '=': () => zoom(1.25),
      '-': () => zoom(0.8),
      0: reset,
      ' ': play.onclick,
    };
    if (Object.hasOwn(actions, e.key)) {
      e.preventDefault();
      actions[e.key]();
    }
  };
  playing(view.play);
}

function setup(section, id, data, signal, prepare) {
  const grid = section.querySelector('.cs-grid');
  const dialog = section.closest('.cs-page').querySelector('.cs-dialog');
  const group = section.querySelector('.cs-all');
  const factory = { rna, enzyme, f1: dimer, f2: disome }[id];
  const cache = new Map();
  const views = Array.from(grid.querySelectorAll('article'), (card, i) => ({
    card,
    stage: card.querySelector('.cs-stage'),
    id: data.models?.[i][id],
    fixedMode: card.dataset.panel,
    focus: '',
    yaw: 0,
    pitch: 0,
    zoom: 1,
    play: !matchMedia('(prefers-reduced-motion: reduce)').matches,
  }));
  const relocate = surface(grid, views, signal, prepare);
  function refresh() {
    if (!group) return;
    const on = views.some((v) => v.play);
    group.innerHTML = icon(on ? 'pause' : 'play') + (on ? 'Pause all' : 'Play all');
  }
  if (group)
    group.onclick = () => {
      const on = !views.some((v) => v.play);
      views.forEach((v) => v.playing(on));
    };
  // Fixed panels and the switchable inspector share one scissored surface and scene cache.
  const inspectorView = views.find((v) => !v.id && !v.fixedMode);
  function scene(view, mode, focus) {
    if (focus) return factory(data, mode, focus);
    const key = (view.id || '') + mode;
    if (!cache.has(key)) cache.set(key, factory(view.id ? data[id][view.id] : data, mode, focus));
    return cache.get(key);
  }
  let updatePanel;
  const modes = section.querySelectorAll('[data-mode]');
  function change(mode, focus = '') {
    modes.forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode));
    for (const v of views) {
      if (v.fixedMode && v.scene) continue;
      v.mode = v.fixedMode || mode;
      v.focus = focus;
      v.scene = scene(v, v.mode, focus);
      v.reset();
    }
    updatePanel?.();
  }
  modes.forEach((b) => (b.onclick = () => change(b.dataset.mode)));
  if (inspectorView) updatePanel = inspector(section, id, data, inspectorView, change);
  for (const view of views) {
    controls(view, refresh);
    const expand = view.card.querySelector('[data-action=expand]');
    expand.onclick = () => {
      const marker = document.createElement('div');
      marker.style.height = view.card.offsetHeight + 'px';
      if (view === inspectorView) marker.style.gridColumn = '1 / -1';
      view.card.replaceWith(marker);
      dialog.className = 'cs-dialog' + (view === inspectorView ? ' cs-front' : '');
      dialog.append(view.card);
      dialog.showModal();
      relocate(view, dialog);
      const close = () => dialog.close();
      const original = expand.title;
      expand.innerHTML = icon('close');
      expand.title = 'Close viewer';
      expand.setAttribute('aria-label', expand.title);
      const open = expand.onclick;
      expand.onclick = close;
      dialog.onclose = () => {
        expand.onclick = open;
        expand.innerHTML = icon('expand');
        expand.title = original;
        expand.setAttribute('aria-label', original);
        marker.replaceWith(view.card);
        relocate();
        expand.focus({ preventScroll: true });
        document.dispatchEvent(new Event('cs-resume'));
      };
    };
  }
  document.addEventListener('cs-resume', views[0].invalidate, { signal });
  change('assembly');
}

export function mount(root, catalog, signal) {
  return mountStudies(root, catalog, signal, content);
}

export async function mountStudies(root, catalog, signal, layout) {
  if (!document.getElementById('cs-css')) {
    const link = document.createElement('link');
    link.id = 'cs-css';
    link.rel = 'stylesheet';
    link.href = new URL('page.css?v=0.3.2', import.meta.url);
    document.head.append(link);
  }
  async function load(file) {
    const response = await fetch(new URL(file, import.meta.url), { signal });
    if (!response.ok) throw Error(file + ' unavailable');
    return file.endsWith('.bin') ? response.arrayBuffer() : response.json();
  }
  const models = ['astra62', 'opus', 'carbon', 'flash_1m', 'minimaxm4', 'kimi', 'qwen4max', 'glm'].map((id) =>
    catalog.find((m) => m.id === id),
  );
  const data = await load('studies.json');
  if (signal.aborted) return;
  root.innerHTML = layout(data, models);
  const section = (id) => root.querySelector(`[data-study="${id}"]`);
  root.querySelectorAll('[data-jump]').forEach((b) => (b.onclick = () => section(b.dataset.jump).scrollIntoView()));
  const prepare = meshQueue(signal);
  setup(section('rna'), 'rna', data, signal, prepare);
  setup(section('enzyme'), 'enzyme', data, signal, prepare);
  await Promise.all(
    [
      ['micro', 'contacts.bin'],
      ['f1', 'dimer.json'],
      ['f2', 'disome.json'],
    ].map(async ([id, file]) => {
      const payload = await load(file);
      if (signal.aborted) return;
      if (id === 'micro') heatmaps(section(id), data, payload, signal);
      else setup(section(id), id, payload, signal, prepare);
    }),
  );
}
