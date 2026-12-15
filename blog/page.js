import { report } from './report.js?v=0.3.9';
import { scaling } from './context.js?v=0.3.9';
import { mountComposition } from './composition.js?v=0.3.9';
import { studies } from './studies.js?v=0.3.9';
import { mountStudies } from '../cases/page.js?v=0.3.9';

function charts(root, { domains, projectModels, renderMatrixView, renderParetoView, hideTooltip }, signal) {
  const matrix = root.querySelector('#blog-matrix');
  const filters = root.querySelector('#blog-results .report-filters');
  const scatter = root.querySelector('#blog-scatter');
  const rows = projectModels('all');
  const chart = {
    domain: 'all', matrixMode: 'gates',
    selectedCell: { modelId: rows[0].id, slug: window.DOGMABENCH_DATA.active_tasks[0].slug },
    paretoX: 'meanCost', paretoY: 'passPct', paretoLogX: true,
  };
  filters.innerHTML = domains.map(({ id, label, cssVar }) =>
    `<button type="button" data-filter="${id}" style="--series:${cssVar}">${label}</button>`).join('');
  const buttons = filters.querySelectorAll('button');
  function drawMatrix() {
    buttons.forEach((b) => b.setAttribute('aria-pressed', b.dataset.filter === chart.domain));
    const models = projectModels(chart.domain).sort((a, b) => b.passPct - a.passPct || b.scPct - a.scPct);
    renderMatrixView(matrix, models, chart, drawMatrix, 'blog-');
  }
  buttons.forEach((button) => {
    button.onclick = () => {
      chart.domain = button.dataset.filter;
      drawMatrix();
    };
  });
  matrix.onkeydown = (e) => {
    const cell = e.target.closest('.m-cell');
    if (!cell) return;
    const row = cell.parentElement;
    const targets = {
      ArrowRight: cell.nextElementSibling, ArrowLeft: cell.previousElementSibling,
      ArrowDown: row.nextElementSibling?.cells[cell.cellIndex], ArrowUp: row.previousElementSibling?.cells[cell.cellIndex],
      Enter: cell, ' ': cell,
    };
    if (!Object.hasOwn(targets, e.key)) return;
    e.preventDefault();
    const target = targets[e.key];
    if (target?.matches('.m-cell')) {
      target.focus();
      target.click();
    }
  };
  function drawPareto() {
    renderParetoView(scatter, rows, chart, drawPareto, 'blog-');
  }
  drawMatrix();
  drawPareto();
  scaling(root.querySelector('#blog-scaling'));
  signal.addEventListener('abort', hideTooltip);
  window.addEventListener('scroll', hideTooltip, { signal, passive: true });
}

function navigation(root, signal, ready) {
  const toc = root.querySelector('.report-toc');
  const buttons = [...toc.querySelectorAll('button')];
  const section = (button) => root.querySelector('#' + button.getAttribute('aria-controls'));
  let current;
  function update() {
    const top = toc.getBoundingClientRect().bottom + 45;
    const index = Math.max(0, buttons.findLastIndex((b) => section(b)?.getBoundingClientRect().top <= top));
    if (current === index) return;
    current = index;
    buttons.forEach((button, i) => {
      if (i === index) button.setAttribute('aria-current', 'location');
      else button.removeAttribute('aria-current');
    });
    const active = buttons[index];
    toc.scrollLeft = active.offsetLeft - (toc.clientWidth - active.offsetWidth) / 2;
  }
  buttons.forEach((b) => {
    b.onclick = async () => {
      const target = section(b);
      if (target) return target.scrollIntoView();
      if (await ready && !signal.aborted) section(b)?.scrollIntoView();
    };
  });
  window.addEventListener('scroll', update, { signal, passive: true });
  window.addEventListener('resize', update, { signal });
  update();
}

function resources(root) {
  root.querySelector('[aria-controls="cite-modal"]').onclick = () => {
    document.getElementById('cite-modal').classList.add('open');
  };
  const stage = root.querySelector('.video-stage');
  if (stage) {
    const video = stage.querySelector('video');
    const playBtn = stage.querySelector('.video-play');
    const startVideo = () => {
      stage.classList.add('is-started');
      video.controls = true;
      video.play().catch(() => {});
    };
    playBtn.onclick = startVideo;
    video.onclick = () => {
      if (!stage.classList.contains('is-started')) startVideo();
    };
    video.addEventListener('play', () => {
      stage.classList.add('is-started');
      video.controls = true;
    });
  }
  const zoom = root.querySelector('.report-zoom');
  const image = zoom.querySelector('img');
  root.querySelectorAll('.report-paper button').forEach((b) => {
    b.onclick = () => {
      image.src = b.firstElementChild.src;
      image.alt = b.firstElementChild.alt;
      zoom.showModal();
      zoom.scrollTo(0, 0);
    };
  });
  zoom.onclick = () => zoom.close();
}

export async function mount(root, catalog, signal, helpers) {
  root.innerHTML = report;
  resources(root);
  mountComposition(root.querySelector('#blog-composition'));
  charts(root, helpers, signal);
  const loading = mountStudies(root.querySelector('#blog-studies'), catalog, signal, studies);
  navigation(root, signal, loading.then(() => true, () => false));
  await loading;
}
