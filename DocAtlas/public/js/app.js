import { fetchBundle, fetchDocument, requestShutdown } from './api.js';
import {
  fetchDiagnostics,
  formatDiagnosticsJson,
} from './diagnostics.js';
import {
  loadSearchHistory,
  removeSearch,
  rememberSearch,
  saveSearchHistory,
} from './history.js';
import {
  initializeMermaid,
  parseSections,
  renderMarkdown,
  renderMermaidDiagrams,
  resetMermaidDiagrams,
  rewriteDocumentUrls,
} from './markdown.js';
import {
  loadContentWidth,
  loadScrollPositions,
  loadTheme,
  nextContentWidth,
  nextTheme,
  parseContentWidth,
  parseTheme,
  rememberScrollPosition,
  saveContentWidth,
  saveScrollPositions,
  saveTheme,
} from './preferences.js';
import {
  buildDocUrl,
  parseRoute,
  resolveContentTarget,
} from './routing.js';
import { buildSearchIndex } from './search-index-builder.js';
import {
  buildSnippet,
  highlightSnippet,
  queryHighlightTokens,
  searchIndex,
  suggestCompletions,
} from './search.js';
import { createSidebarController } from './sidebar.js';
import { createTocPanelController } from './toc-panel.js';
import {
  loadCollapsedFolders,
  orderedDocumentPaths,
  renderTree,
  saveCollapsedFolders,
  updateActiveTreeItem,
} from './tree.js';

const elements = {
  brandLink: document.getElementById('brand-link'),
  brandName: document.getElementById('brand-name'),
  menuToggle: document.getElementById('menu-toggle'),
  sidebar: document.getElementById('sidebar'),
  sidebarCollapse: document.getElementById('sidebar-collapse'),
  sidebarResizer: document.getElementById('sidebar-resizer'),
  sidebarBackdrop: document.getElementById('sidebar-backdrop'),
  tree: document.getElementById('tree'),
  docCount: document.getElementById('doc-count'),
  sidebarRoot: document.getElementById('sidebar-root'),
  searchWrap: document.getElementById('search-wrap'),
  searchPanel: document.getElementById('search-panel'),
  searchInput: document.getElementById('search-input'),
  searchFolder: document.getElementById('search-folder'),
  searchResults: document.getElementById('search-results'),
  searchHint: document.getElementById('search-hint'),
  docPath: document.getElementById('doc-path'),
  toc: document.getElementById('toc'),
  tocToggle: document.getElementById('toc-toggle'),
  tocCollapse: document.getElementById('toc-collapse'),
  tocResizer: document.getElementById('toc-resizer'),
  tocList: document.getElementById('toc-list'),
  tocInline: document.getElementById('toc-inline'),
  tocInlineList: document.getElementById('toc-inline-list'),
  loading: document.getElementById('loading'),
  article: document.getElementById('article'),
  docPager: document.getElementById('doc-pager'),
  themeToggle: document.getElementById('theme-toggle'),
  themeIcons: [...document.querySelectorAll('[data-theme-icon]')],
  shutdownButton: document.getElementById('shutdown-button'),
  widthToggle: document.getElementById('width-toggle'),
  widthIcons: [...document.querySelectorAll('[data-width-icon]')],
  printControl: document.getElementById('print-control'),
  printToggle: document.getElementById('print-toggle'),
  printMenu: document.getElementById('print-menu'),
  printSelection: document.getElementById('print-selection'),
  printCurrent: document.getElementById('print-current'),
  printAll: document.getElementById('print-all'),
  printRoot: document.getElementById('print-root'),
  diagnosticsToggle: document.getElementById('diagnostics-toggle'),
  diagnosticsBadge: document.getElementById('diagnostics-badge'),
  diagnosticsPanel: document.getElementById('diagnostics-panel'),
  diagnosticsBackdrop: document.getElementById('diagnostics-backdrop'),
  diagnosticsClose: document.getElementById('diagnostics-close'),
  diagnosticsRefresh: document.getElementById('diagnostics-refresh'),
  diagnosticsGenerated: document.getElementById('diagnostics-generated'),
  diagnosticsSummary: document.getElementById('diagnostics-summary'),
  diagnosticsIssues: document.getElementById('diagnostics-issues'),
  diagnosticsJson: document.getElementById('diagnostics-json'),
  diagnosticsCopyJson: document.getElementById('diagnostics-copy-json'),
  diagnosticsTabIssues: document.getElementById('diagnostics-tab-issues'),
  diagnosticsTabJson: document.getElementById('diagnostics-tab-json'),
  diagnosticsIssuesPane: document.getElementById('diagnostics-issues-pane'),
  diagnosticsJsonPane: document.getElementById('diagnostics-json-pane'),
  imageLightbox: document.getElementById('image-lightbox'),
  lightboxImage: document.getElementById('lightbox-image'),
  lightboxClose: document.getElementById('lightbox-close'),
  toast: document.getElementById('toast'),
};

const state = {
  appName: 'DocAtlas',
  bundle: null,
  documentMeta: new Map(),
  documents: new Map(),
  documentLoads: new Map(),
  searchIndex: null,
  searchIndexVersion: 0,
  currentPath: null,
  currentAnchor: '',
  renderVersion: 0,
  searchTimer: null,
  searchHistory: [],
  searchItems: [],
  searchActiveIndex: -1,
  lastSearchQuery: '',
  searchFolder: '',
  collapsedFolders: new Set(),
  scrollPositions: {},
  scrollSaveTimer: null,
  theme: 'dark',
  contentWidth: 'normal',
  shutdownRequested: false,
  diagnostics: null,
  diagnosticsLoading: false,
  diagnosticsTab: 'issues',
  diagnosticsFilters: new Set(),
  tocHeadings: [],
  activeTocAnchor: '',
  activeHeadingFrame: null,
  printSelectionRange: null,
  printBusy: false,
  sourceHighlightTimer: null,
  copyTimers: new WeakMap(),
  refreshTimer: null,
  refreshInFlight: false,
  refreshQueued: false,
  sseSource: null,
  toastTimer: null,
  lastFocusedBeforeDialog: null,
};

let sidebarController = null;
let tocController = null;

function fallbackSections(doc) {
  const text = String(doc.content || '').trim();
  if (!text) {
    return [];
  }
  const baseName = doc.path.split('/').pop().replace(/\.md$/i, '');
  return [
    {
      path: doc.path,
      title: baseName,
      plainTitle: baseName,
      level: 1,
      headingPath: [baseName],
      line: 1,
      anchor: 'введение',
      identifier: `${doc.path}#введение`,
      text,
    },
  ];
}

function parseDocumentSections(doc) {
  try {
    return parseSections(doc.content, doc.path);
  } catch (error) {
    console.error(`DocAtlas: не удалось разобрать ${doc.path}`, error);
    return fallbackSections(doc);
  }
}

function setLoading(visible) {
  elements.loading.hidden = !visible;
  if (visible) {
    elements.article.hidden = true;
    elements.docPath.hidden = true;
    elements.docPager.hidden = true;
  }
}

function showArticle() {
  elements.loading.hidden = true;
  elements.article.hidden = false;
}

function closeMobileSidebar() {
  sidebarController?.closeMobile();
}

function displayHomeName() {
  return state.bundle?.homeDocument || '';
}

function documentTitle(docPath) {
  const doc = state.documents.get(docPath);
  const firstHeading = doc?.sections?.find((section) => section.plainTitle);
  if (firstHeading?.plainTitle) {
    return firstHeading.plainTitle;
  }
  return String(docPath || '').split('/').pop() || '';
}

function basename(docPath) {
  return String(docPath || '').split('/').pop() || docPath;
}

function showToast(message, duration = 2400) {
  if (!elements.toast) {
    return;
  }
  window.clearTimeout(state.toastTimer);
  elements.toast.textContent = message;
  elements.toast.hidden = false;
  elements.toast.classList.add('is-visible');
  state.toastTimer = window.setTimeout(() => {
    elements.toast.classList.remove('is-visible');
    state.toastTimer = window.setTimeout(() => {
      elements.toast.hidden = true;
    }, 180);
  }, duration);
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(String(text));
      return true;
    }
  } catch {
    // Переходим к запасному способу копирования.
  }
  try {
    const area = document.createElement('textarea');
    area.value = String(text);
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-1000px';
    area.style.opacity = '0';
    document.body.append(area);
    area.select();
    const copied = document.execCommand('copy');
    area.remove();
    return copied;
  } catch {
    return false;
  }
}

function createIcon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '16');
  svg.setAttribute('height', '16');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('fill', 'none');
  path.setAttribute('stroke', 'currentColor');
  path.setAttribute('stroke-width', '1.8');
  path.setAttribute('stroke-linecap', 'round');
  path.setAttribute('stroke-linejoin', 'round');
  if (name === 'home') {
    path.setAttribute(
      'd',
      'M4 10.5 12 4l8 6.5V20a1 1 0 0 1-1 1h-4.5v-6h-5v6H5a1 1 0 0 1-1-1z',
    );
  } else if (name === 'link') {
    path.setAttribute(
      'd',
      'M10 13.5a4 4 0 0 0 5.7 0l2.8-2.8a4 4 0 0 0-5.7-5.7L11 6.8M14 10.5a4 4 0 0 0-5.7 0L5.5 13.3a4 4 0 0 0 5.7 5.7l1.8-1.8',
    );
  }
  svg.append(path);
  return svg;
}

const THEME_LABELS = {
  light: {
    label: 'Включить тёмную тему',
    title: 'Светлая тема — включить тёмную',
  },
  dark: {
    label: 'Включить светлую тему',
    title: 'Тёмная тема — включить светлую',
  },
};

const WIDTH_LABELS = {
  normal: {
    label: 'Стандартная ширина 620px — переключить на широкую',
    title: 'Стандартная ширина (620px) — переключить на широкую',
  },
  wide: {
    label: 'Широкая ширина 860px — переключить на полную',
    title: 'Широкая ширина (860px) — переключить на полную',
  },
  full: {
    label: 'Полная ширина — переключить на стандартную',
    title: 'Колонка на всю ширину — переключить на стандартную',
  },
};

function setToggleLabel(button, { label, title }) {
  if (!button) {
    return;
  }
  button.setAttribute('aria-label', label);
  button.setAttribute('title', title);
}

function applyTheme(theme, { rerenderDiagrams = true } = {}) {
  state.theme = parseTheme(theme);
  document.documentElement.dataset.theme = state.theme;
  document.documentElement.style.colorScheme = state.theme;
  setToggleLabel(elements.themeToggle, THEME_LABELS[state.theme]);
  for (const icon of elements.themeIcons) {
    icon.toggleAttribute('hidden', icon.dataset.themeIcon !== state.theme);
  }
  if (
    rerenderDiagrams &&
    state.currentPath &&
    !elements.article.hidden &&
    elements.article.querySelector('.mermaid-diagram')
  ) {
    const version = state.renderVersion;
    void resetMermaidDiagrams(elements.article, state.theme)
      .then(() => {
        if (version === state.renderVersion) {
          restoreDocumentScroll();
        }
      })
      .catch((error) => {
        console.warn('DocAtlas: ошибка перерисовки диаграмм', error);
      });
  }
}

function applyContentWidth(width) {
  state.contentWidth = parseContentWidth(width);
  document.documentElement.dataset.contentWidth = state.contentWidth;
  setToggleLabel(elements.widthToggle, WIDTH_LABELS[state.contentWidth]);
  for (const icon of elements.widthIcons) {
    icon.toggleAttribute('hidden', icon.dataset.widthIcon !== state.contentWidth);
  }
}

function bindThemeEvents() {
  elements.themeToggle?.addEventListener('click', () => {
    const next = nextTheme(state.theme);
    saveTheme(next);
    applyTheme(next);
    showToast(next === 'dark' ? 'Тёмная тема' : 'Светлая тема', 1600);
  });
  elements.widthToggle?.addEventListener('click', () => {
    const next = nextContentWidth(state.contentWidth);
    saveContentWidth(next);
    applyContentWidth(next);
    const messages = {
      normal: 'Стандартная колонка',
      wide: 'Широкая колонка',
      full: 'Колонка на всю ширину',
    };
    showToast(messages[next], 1600);
  });
}

function bindShutdownEvents() {
  const button = elements.shutdownButton;
  if (!button) {
    return;
  }
  button.addEventListener('click', async () => {
    if (state.shutdownRequested) {
      return;
    }
    if (!window.confirm(`Завершить работу сервиса ${state.appName}?`)) {
      return;
    }
    state.shutdownRequested = true;
    button.disabled = true;
    try {
      await requestShutdown();
      state.sseSource?.close();
      state.sseSource = null;
      window.clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
      button.title = 'Сервис остановлен';
      button.setAttribute('aria-label', 'Сервис остановлен');
      showToast('Сервис остановлен. Страницу можно закрыть.', 5000);
    } catch (error) {
      state.shutdownRequested = false;
      button.disabled = false;
      showToast('Не удалось остановить сервис', 3000);
      console.warn('DocAtlas: не удалось остановить сервер', error);
    }
  });
}

function saveCurrentScroll({ persist = false } = {}) {
  if (!state.currentPath || elements.article.hidden) {
    return;
  }
  const y = Number(window.scrollY);
  if (!Number.isFinite(y) || y < 0) {
    return;
  }
  state.scrollPositions = rememberScrollPosition(
    state.scrollPositions,
    state.currentPath,
    y,
  );
  if (persist) {
    saveScrollPositions(state.scrollPositions);
    return;
  }
  window.clearTimeout(state.scrollSaveTimer);
  state.scrollSaveTimer = window.setTimeout(() => {
    saveScrollPositions(state.scrollPositions);
  }, 250);
}

function restoreDocumentScroll() {
  if (!state.currentPath) {
    return;
  }
  if (state.currentAnchor) {
    scrollToAnchor(state.currentAnchor, { docChanged: false });
    return;
  }
  const saved = state.scrollPositions[state.currentPath] || 0;
  window.scrollTo(0, saved);
}

function setTocAvailability(hasHeadings) {
  document.body.classList.toggle('has-toc', hasHeadings);
  elements.toc.hidden = !hasHeadings;
  elements.tocToggle.hidden = !hasHeadings;
  elements.tocInline.hidden = !hasHeadings;
}

function renderNotFound(docPath, anchor = '') {
  state.currentPath = docPath;
  state.currentAnchor = anchor;
  state.tocHeadings = [];
  updateActiveTreeItem(elements.tree, null);
  elements.docPath.hidden = true;
  elements.docPager.hidden = true;
  setTocAvailability(false);
  resetPrintSelection();
  clearSourceLineHighlight();
  const wrapper = document.createElement('div');
  wrapper.className = 'state-message';
  const title = document.createElement('h1');
  title.textContent = 'Документ не найден';
  const text = document.createElement('p');
  text.textContent = docPath
    ? `Файл «${docPath}» отсутствует в текущем наборе документов.`
    : 'В папке нет подходящих Markdown-документов.';
  wrapper.append(title, text);
  const home = state.bundle?.homeDocument;
  if (home && state.documentMeta.has(home)) {
    const link = document.createElement('a');
    link.className = 'button-link';
    link.href = buildDocUrl(home);
    link.textContent = 'Открыть главную страницу';
    link.addEventListener('click', (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
        return;
      }
      event.preventDefault();
      void navigate(home, '');
    });
    wrapper.append(link);
  }
  elements.article.replaceChildren(wrapper);
  showArticle();
  document.title = `${state.appName}`;
}

function renderLoadError(docPath, error) {
  state.currentPath = docPath;
  state.currentAnchor = '';
  elements.docPath.hidden = true;
  elements.docPager.hidden = true;
  setTocAvailability(false);
  resetPrintSelection();
  const wrapper = document.createElement('div');
  wrapper.className = 'state-message state-error';
  const title = document.createElement('h1');
  title.textContent = 'Не удалось загрузить документ';
  const message = document.createElement('p');
  message.textContent =
    error instanceof Error ? error.message : String(error);
  const retry = document.createElement('button');
  retry.type = 'button';
  retry.className = 'button-link';
  retry.textContent = 'Повторить';
  retry.addEventListener('click', () => {
    void renderDocument(docPath, '', { force: true });
  });
  wrapper.append(title, message, retry);
  elements.article.replaceChildren(wrapper);
  showArticle();
  document.title = `${state.appName}`;
}

function scrollToAnchor(anchor, { docChanged = false } = {}) {
  if (!anchor) {
    if (docChanged) {
      window.scrollTo(0, 0);
    }
    return;
  }
  let target = document.getElementById(anchor);
  if (!target) {
    target = [...elements.article.querySelectorAll('[name]')].find(
      (element) => element.getAttribute('name') === anchor,
    );
  }
  if (!target) {
    if (docChanged) {
      window.scrollTo(0, 0);
    }
    return;
  }
  target.scrollIntoView({ block: 'start' });
  target.classList.add('anchor-highlight');
  window.setTimeout(() => target.classList.remove('anchor-highlight'), 1200);
}

function collectHeadings() {
  return [...elements.article.querySelectorAll('h1,h2,h3,h4,h5,h6')]
    .filter((heading) => heading.id)
    .map((heading) => ({
      id: heading.id,
      text: heading.textContent.trim(),
      level: Number(heading.tagName.slice(1)),
    }))
    .filter((heading) => heading.text);
}

function appendTocLinks(container, headings) {
  container.replaceChildren();
  for (const heading of headings) {
    const link = document.createElement('a');
    link.className = `toc-link toc-level-${Math.min(heading.level, 4)}`;
    link.href = buildDocUrl(state.currentPath || '', heading.id);
    link.dataset.tocAnchor = heading.id;
    link.textContent = heading.text;
    link.title = heading.text;
    container.append(link);
  }
}

function renderTableOfContents(headings) {
  state.tocHeadings = headings;
  const hasHeadings = headings.length > 0;
  setTocAvailability(hasHeadings);
  if (!hasHeadings) {
    elements.tocList.replaceChildren();
    elements.tocInlineList.replaceChildren();
    state.activeTocAnchor = '';
    return;
  }
  appendTocLinks(elements.tocList, headings);
  appendTocLinks(elements.tocInlineList, headings);
  elements.tocInline.open = false;
  state.activeTocAnchor = '';
  updateActiveToc(headings[0].id);
}

function updateActiveToc(anchor) {
  if (!anchor || anchor === state.activeTocAnchor) {
    if (anchor) {
      return;
    }
  }
  state.activeTocAnchor = anchor;
  for (const link of document.querySelectorAll('[data-toc-anchor]')) {
    const active = link.dataset.tocAnchor === anchor;
    link.classList.toggle('is-active', active);
    if (active) {
      link.setAttribute('aria-current', 'location');
    } else {
      link.removeAttribute('aria-current');
    }
  }
}

function updateActiveHeadingFromScroll() {
  if (state.tocHeadings.length === 0) {
    return;
  }
  const headerHeight =
    parseFloat(
      getComputedStyle(document.documentElement).getPropertyValue(
        '--header-h',
      ),
    ) || 58;
  const threshold = headerHeight + 48;
  let active = state.tocHeadings[0].id;
  for (const heading of state.tocHeadings) {
    const element = document.getElementById(heading.id);
    if (!element) {
      continue;
    }
    if (element.getBoundingClientRect().top <= threshold) {
      active = heading.id;
    } else {
      break;
    }
  }
  updateActiveToc(active);
}

function scheduleActiveHeadingUpdate() {
  if (state.activeHeadingFrame !== null) {
    return;
  }
  state.activeHeadingFrame = window.requestAnimationFrame(() => {
    state.activeHeadingFrame = null;
    updateActiveHeadingFromScroll();
  });
}

function enhanceHeadings() {
  const headings = elements.article.querySelectorAll('h1[id],h2[id],h3[id],h4[id],h5[id],h6[id]');
  for (const heading of headings) {
    if (heading.querySelector('.heading-anchor-button')) {
      continue;
    }
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'heading-anchor-button';
    const title = heading.textContent.trim();
    button.setAttribute(
      'aria-label',
      title
        ? `Копировать ссылку на заголовок «${title}»`
        : 'Копировать ссылку на заголовок',
    );
    button.title = 'Копировать ссылку на заголовок';
    button.append(createIcon('link'));
    button.addEventListener('click', async (event) => {
      event.preventDefault();
      event.stopPropagation();
      const docPath = state.currentPath || '';
      const url = `${window.location.origin}${buildDocUrl(docPath, heading.id)}`;
      const copied = await copyText(url);
      showToast(
        copied
          ? 'Ссылка на заголовок скопирована'
          : 'Не удалось скопировать ссылку',
      );
    });
    heading.append(button);
  }
}

function enhanceCodeBlocks() {
  const pres = elements.article.querySelectorAll('pre');
  for (const pre of pres) {
    if (pre.closest('.mermaid-diagram') || pre.closest('.code-block')) {
      continue;
    }
    const code = pre.querySelector('code');
    if (!code) {
      continue;
    }
    const wrapper = document.createElement('div');
    wrapper.className = 'code-block';
    pre.parentNode.insertBefore(wrapper, pre);
    wrapper.append(pre);
    const toolbar = document.createElement('div');
    toolbar.className = 'code-toolbar';
    const language = document.createElement('span');
    language.className = 'code-language';
    language.textContent = (pre.dataset.language || 'код').toLowerCase();
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'code-copy-button';
    copy.textContent = 'Копировать';
    copy.setAttribute('aria-label', 'Копировать код');
    copy.addEventListener('click', async () => {
      const copied = await copyText(code.textContent || '');
      copy.textContent = copied ? 'Скопировано' : 'Не удалось';
      copy.classList.toggle('is-copied', copied);
      const previousTimer = state.copyTimers.get(copy);
      if (previousTimer) {
        window.clearTimeout(previousTimer);
      }
      const timer = window.setTimeout(() => {
        copy.textContent = 'Копировать';
        copy.classList.remove('is-copied');
        state.copyTimers.delete(copy);
      }, 1600);
      state.copyTimers.set(copy, timer);
    });
    toolbar.append(language, copy);
    wrapper.prepend(toolbar);
  }
}

function renderBreadcrumbs(docPath) {
  elements.docPath.hidden = false;
  elements.docPath.replaceChildren();
  const rootName = state.bundle?.rootName || '';
  const homeLink = document.createElement('a');
  homeLink.className = 'breadcrumb-home';
  homeLink.href = '/';
  homeLink.title = rootName
    ? `Главная — ${rootName}`
    : 'Главная страница документации';
  homeLink.setAttribute(
    'aria-label',
    rootName ? `Главная — ${rootName}` : 'Главная страница документации',
  );
  homeLink.append(createIcon('home'));
  homeLink.addEventListener('click', (event) => {
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    navigateHome();
  });
  elements.docPath.append(homeLink);
  const parts = String(docPath).split('/');
  parts.forEach((part, index) => {
    const item = document.createElement('span');
    item.className = 'breadcrumb-item';
    const last = index === parts.length - 1;
    if (last) {
      item.classList.add('is-current');
      item.setAttribute('aria-current', 'page');
      item.textContent = part;
    } else {
      item.textContent = `${part}/`;
      item.classList.add('is-directory');
    }
    elements.docPath.append(item);
  });
}

function renderPager(docPath) {
  const order = orderedDocumentPaths([...state.documentMeta.keys()]);
  const position = order.indexOf(docPath);
  const previous = position > 0 ? order[position - 1] : null;
  const next =
    position >= 0 && position < order.length - 1 ? order[position + 1] : null;
  elements.docPager.replaceChildren();
  if (!previous && !next) {
    elements.docPager.hidden = true;
    return;
  }
  elements.docPager.hidden = false;
  const createLink = (targetPath, direction) => {
    const link = document.createElement('a');
    link.className = `pager-link pager-${direction}`;
    link.href = buildDocUrl(targetPath);
    link.dataset.docPath = targetPath;
    link.title = targetPath;
    const label = document.createElement('span');
    label.className = 'pager-label';
    label.textContent =
      direction === 'prev' ? '← Предыдущий документ' : 'Следующий документ →';
    const title = document.createElement('span');
    title.className = 'pager-title';
    title.textContent = documentTitle(targetPath) || basename(targetPath);
    link.append(label, title);
    return link;
  };
  if (previous) {
    elements.docPager.append(createLink(previous, 'prev'));
  }
  if (next) {
    elements.docPager.append(createLink(next, 'next'));
  }
}

function clearSourceLineHighlight() {
  if (state.sourceHighlightTimer) {
    window.clearTimeout(state.sourceHighlightTimer);
    state.sourceHighlightTimer = null;
  }
  elements.article
    .querySelectorAll('.source-line-highlight')
    .forEach((element) => element.classList.remove('source-line-highlight'));
}

function scrollToSourceLine(line) {
  clearSourceLineHighlight();
  const candidates = [
    ...elements.article.querySelectorAll('[data-source-line]'),
  ]
    .map((element) => {
      const start = Number(element.dataset.sourceLine);
      const end = Number(element.dataset.sourceLineEnd) || start;
      let depth = 0;
      let parent = element.parentElement;
      while (parent && parent !== elements.article) {
        depth += 1;
        parent = parent.parentElement;
      }
      return { element, start, end, depth };
    })
    .filter(
      (item) =>
        Number.isFinite(item.start) &&
        item.start <= line &&
        item.end >= line,
    );
  if (candidates.length === 0) {
    return false;
  }
  candidates.sort((left, right) => {
    if (left.start !== right.start) {
      return right.start - left.start;
    }
    const leftRange = left.end - left.start;
    const rightRange = right.end - right.start;
    if (leftRange !== rightRange) {
      return leftRange - rightRange;
    }
    return right.depth - left.depth;
  });
  const target = candidates[0].element;
  target.classList.add('source-line-highlight');
  target.scrollIntoView({ block: 'center' });
  state.sourceHighlightTimer = window.setTimeout(() => {
    target.classList.remove('source-line-highlight');
    state.sourceHighlightTimer = null;
  }, 1800);
  return true;
}

function escapeRegExp(value) {
  return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function clearSearchHighlights() {
  const marks = elements.article.querySelectorAll('mark.search-hit');
  for (const mark of marks) {
    const parent = mark.parentNode;
    if (!parent) {
      continue;
    }
    parent.replaceChild(document.createTextNode(mark.textContent || ''), mark);
    parent.normalize();
  }
}

function highlightSearchInSection(anchor, query, { scrollFirst = false } = {}) {
  clearSearchHighlights();
  if (!anchor || !query) {
    return null;
  }
  const tokens = queryHighlightTokens(query);
  if (tokens.length === 0) {
    return null;
  }
  const target = document.getElementById(anchor);
  if (!target || !elements.article.contains(target)) {
    return null;
  }
  const isHeading = /^H[1-6]$/.test(target.tagName);
  const baseLevel = isHeading ? Number(target.tagName.slice(1)) : 7;
  const blocks = [];
  let sibling = target.nextElementSibling;
  while (sibling) {
    if (
      /^H[1-6]$/.test(sibling.tagName) &&
      Number(sibling.tagName.slice(1)) <= baseLevel
    ) {
      break;
    }
    blocks.push(sibling);
    sibling = sibling.nextElementSibling;
  }
  const patternSource = tokens
    .map((token) => escapeRegExp(token).replace(/[её]/g, '[её]'))
    .join('|');
  let firstMark = null;
  for (const block of blocks) {
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue || !node.nodeValue.trim()) {
          return NodeFilter.FILTER_REJECT;
        }
        const parent = node.parentElement;
        if (
          !parent ||
          parent.closest(
            '.code-toolbar, .heading-anchor-button, .mermaid-toolbar, button, script, style, textarea',
          )
        ) {
          return NodeFilter.FILTER_REJECT;
        }
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    const textNodes = [];
    while (walker.nextNode()) {
      textNodes.push(walker.currentNode);
    }
    for (const textNode of textNodes) {
      const text = textNode.nodeValue;
      const pattern = new RegExp(`(${patternSource})`, 'giu');
      let match = pattern.exec(text);
      if (!match) {
        continue;
      }
      const fragment = document.createDocumentFragment();
      let lastIndex = 0;
      while (match) {
        if (match.index > lastIndex) {
          fragment.append(
            document.createTextNode(text.slice(lastIndex, match.index)),
          );
        }
        const mark = document.createElement('mark');
        mark.className = 'search-hit';
        mark.textContent = match[0];
        fragment.append(mark);
        if (!firstMark) {
          firstMark = mark;
        }
        lastIndex = match.index + match[0].length;
        match = pattern.exec(text);
      }
      if (lastIndex < text.length) {
        fragment.append(document.createTextNode(text.slice(lastIndex)));
      }
      textNode.parentNode.replaceChild(fragment, textNode);
    }
  }
  if (firstMark && scrollFirst) {
    firstMark.scrollIntoView({ block: 'center' });
    firstMark.classList.add('search-hit-focus');
    window.setTimeout(
      () => firstMark.classList.remove('search-hit-focus'),
      1600,
    );
  }
  return firstMark;
}

function applyInitialAnchorScroll(anchor, query, scrollFirst) {
  if (!anchor) {
    return;
  }
  const mark = highlightSearchInSection(anchor, query, { scrollFirst });
  if (!mark) {
    scrollToAnchor(anchor, { docChanged: false });
  }
}

async function renderDocument(
  docPath,
  anchor = '',
  { query = '', preserveScroll = false, force = false } = {},
) {
  const previousPath = state.currentPath;
  if (previousPath && previousPath !== docPath) {
    saveCurrentScroll({ persist: false });
  }
  let doc;
  try {
    doc = await getDocument(docPath, { force });
  } catch (error) {
    renderLoadError(docPath, error);
    return;
  }
  if (!doc) {
    renderNotFound(docPath, anchor);
    return;
  }
  const version = ++state.renderVersion;
  const scrollBeforeRender = window.scrollY;
  state.currentPath = docPath;
  state.currentAnchor = anchor;
  closeMobileSidebar();
  updateActiveTreeItem(elements.tree, docPath);
  renderBreadcrumbs(docPath);
  clearSourceLineHighlight();
  clearSearchHighlights();
  elements.article.innerHTML = renderMarkdown(doc.content);
  rewriteDocumentUrls(elements.article, docPath);
  resetPrintSelection();
  enhanceHeadings();
  enhanceCodeBlocks();
  const headings = collectHeadings();
  renderTableOfContents(headings);
  renderPager(docPath);
  showArticle();
  document.title = `${docPath} — ${state.appName}`;
  const targetScroll = anchor
    ? 0
    : preserveScroll
      ? scrollBeforeRender
      : state.scrollPositions[docPath] || 0;
  if (anchor) {
    scrollToAnchor(anchor, { docChanged: true });
    applyInitialAnchorScroll(anchor, query, true);
  } else {
    window.scrollTo(0, targetScroll);
  }
  updateActiveHeadingFromScroll();
  try {
    await renderMermaidDiagrams(elements.article, state.theme);
  } catch (error) {
    console.warn('DocAtlas: ошибка отрисовки диаграмм', error);
  }
  if (version !== state.renderVersion || state.currentPath !== docPath) {
    return;
  }
  if (anchor) {
    const firstMark = highlightSearchInSection(anchor, query, {
      scrollFirst: true,
    });
    if (!firstMark) {
      scrollToAnchor(anchor, { docChanged: false });
    }
  } else {
    window.scrollTo(0, targetScroll);
  }
  updateActiveHeadingFromScroll();
}

function captureRouteAnchor() {
  const route = parseRoute(
    window.location,
    state.bundle?.homeDocument || null,
  );
  return route.anchor;
}

async function handleRoute() {
  if (!state.bundle) {
    return;
  }
  const route = parseRoute(
    window.location,
    state.bundle.homeDocument || null,
  );
  const targetPath = route.docPath;
  if (!targetPath || !state.documentMeta.has(targetPath)) {
    if (state.currentPath === targetPath) {
      scrollToAnchor(route.anchor, { docChanged: false });
      return;
    }
    state.renderVersion += 1;
    renderNotFound(targetPath, route.anchor);
    return;
  }
  if (state.currentPath === targetPath) {
    state.currentAnchor = route.anchor;
    clearSearchHighlights();
    scrollToAnchor(route.anchor, { docChanged: false });
    updateActiveHeadingFromScroll();
    return;
  }
  await renderDocument(targetPath, route.anchor);
}

function navigate(docPath, anchor = '', { replace = false, query = '' } = {}) {
  const url = buildDocUrl(docPath, anchor);
  if (replace) {
    window.history.replaceState({}, '', url);
  } else {
    window.history.pushState({}, '', url);
  }
  closeSearchResults();
  closeMobileSidebar();
  if (state.currentPath === docPath) {
    state.currentAnchor = anchor;
    clearSearchHighlights();
    clearSourceLineHighlight();
    if (anchor) {
      applyInitialAnchorScroll(anchor, query, true);
      updateActiveHeadingFromScroll();
    } else {
      window.scrollTo(0, 0);
    }
    return Promise.resolve();
  }
  return renderDocument(docPath, anchor, { query });
}

function navigateHome() {
  const home = state.bundle?.homeDocument;
  if (!home) {
    return;
  }
  window.history.pushState({}, '', '/');
  closeSearchResults();
  closeMobileSidebar();
  if (state.currentPath === home) {
    window.scrollTo(0, 0);
    updateActiveHeadingFromScroll();
    return;
  }
  void renderDocument(home, '');
}

function navigateToAnchor(anchor) {
  if (!state.currentPath) {
    return;
  }
  const url = buildDocUrl(state.currentPath, anchor);
  window.history.pushState({}, '', url);
  state.currentAnchor = anchor;
  clearSearchHighlights();
  clearSourceLineHighlight();
  scrollToAnchor(anchor, { docChanged: false });
  updateActiveHeadingFromScroll();
  closeMobileSidebar();
}

function renderDocumentTree(activePath) {
  renderTree(
    elements.tree,
    [...state.documentMeta.keys()],
    activePath,
    state.bundle?.homeDocument || null,
    {
      collapsed: state.collapsedFolders,
      onToggleChange: () => {
        saveCollapsedFolders(state.collapsedFolders);
      },
    },
  );
}

function updateFolderFilter() {
  if (!elements.searchFolder) {
    return;
  }
  const folders = state.searchIndex?.folders || [];
  if (state.searchFolder && !folders.includes(state.searchFolder)) {
    state.searchFolder = '';
  }
  elements.searchFolder.replaceChildren();
  const all = document.createElement('option');
  all.value = '';
  all.textContent = 'Все папки';
  elements.searchFolder.append(all);
  for (const folder of folders) {
    const option = document.createElement('option');
    option.value = folder;
    option.textContent = folder;
    elements.searchFolder.append(option);
  }
  elements.searchFolder.value = state.searchFolder;
}

function buildSearchResult(result, query) {
  const section = result.section;
  const link = document.createElement('a');
  link.className = 'search-result';
  link.href = buildDocUrl(section.path, section.anchor);
  link.dataset.docPath = section.path;
  link.dataset.anchor = section.anchor;

  const title = document.createElement('div');
  title.className = 'search-result-title';
  title.textContent = section.plainTitle || section.title || section.path;

  const path = document.createElement('div');
  path.className = 'search-result-path';
  path.textContent = section.path;

  const snippet = document.createElement('div');
  snippet.className = 'search-result-snippet';
  snippet.innerHTML = highlightSnippet(buildSnippet(section, query), query);

  link.append(title, path, snippet);
  return link;
}

function createSearchListbox() {
  const listbox = document.createElement('div');
  listbox.className = 'search-listbox';
  return listbox;
}

function createRemoveIcon() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '15');
  svg.setAttribute('height', '15');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', 'm7 7 10 10M17 7 7 17');
  path.setAttribute('fill', 'none');
  path.setAttribute('stroke', 'currentColor');
  path.setAttribute('stroke-width', '1.8');
  path.setAttribute('stroke-linecap', 'round');
  svg.append(path);
  return svg;
}

function resetSearchSelection() {
  state.searchItems = [];
  state.searchActiveIndex = -1;
  elements.searchInput.removeAttribute('aria-activedescendant');
}

function registerSearchItem(element, item) {
  const index = state.searchItems.length;
  element.id = `search-option-${index}`;
  element.setAttribute('role', 'option');
  element.setAttribute('aria-selected', 'false');
  element.tabIndex = -1;
  element.dataset.searchOption = String(index);
  state.searchItems.push({ ...item, element });
  return index;
}

function updateSearchKeyHint() {
  const hint = elements.searchResults.querySelector('.search-keyhint');
  if (!hint) {
    return;
  }
  const active = state.searchItems[state.searchActiveIndex];
  if (!active) {
    hint.textContent = '↑↓ — выбрать · Enter — искать · Esc — закрыть';
  } else if (active.kind === 'result') {
    hint.textContent =
      '↑↓ — выбрать · Enter — открыть документ · Esc — закрыть';
  } else {
    hint.textContent =
      '↑↓ — выбрать · Enter — применить запрос · Esc — закрыть';
  }
}

function ensureSearchOptionVisible(element) {
  const area = elements.searchResults.getBoundingClientRect();
  const rect = element.getBoundingClientRect();
  if (rect.top < area.top) {
    elements.searchResults.scrollTop -= area.top - rect.top;
  } else if (rect.bottom > area.bottom) {
    elements.searchResults.scrollTop += rect.bottom - area.bottom;
  }
}

function clearSearchActive() {
  state.searchActiveIndex = -1;
  for (const item of state.searchItems) {
    item.element.classList.remove('is-selected');
    item.element.setAttribute('aria-selected', 'false');
  }
  elements.searchInput.removeAttribute('aria-activedescendant');
  updateSearchKeyHint();
}

function setSearchActive(index) {
  if (state.searchItems.length === 0) {
    return;
  }
  let next = index;
  if (next >= state.searchItems.length) {
    next = 0;
  }
  if (next < 0) {
    next = state.searchItems.length - 1;
  }
  state.searchActiveIndex = next;
  state.searchItems.forEach((item, itemIndex) => {
    const active = itemIndex === next;
    item.element.classList.toggle('is-selected', active);
    item.element.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  const element = state.searchItems[next].element;
  elements.searchInput.setAttribute('aria-activedescendant', element.id);
  ensureSearchOptionVisible(element);
  updateSearchKeyHint();
}

function createSearchGroup(listbox, titleText, { id, clearHistory = false }) {
  const group = document.createElement('div');
  group.className = 'search-group';
  group.setAttribute('role', 'group');
  const heading = document.createElement('div');
  heading.className = 'search-section-title';
  heading.id = id;
  const title = document.createElement('span');
  title.textContent = titleText;
  heading.append(title);
  group.setAttribute('aria-labelledby', id);
  if (clearHistory) {
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.className = 'search-clear-history';
    clear.dataset.searchClearHistory = '1';
    clear.setAttribute('aria-label', 'Очистить историю поиска');
    clear.textContent = 'Очистить';
    heading.append(clear);
  }
  group.append(heading);
  listbox.append(group);
  return group;
}

function appendSearchKeyHint(listbox) {
  const hint = document.createElement('div');
  hint.className = 'search-keyhint';
  hint.setAttribute('role', 'presentation');
  listbox.append(hint);
}

function appendHistoryItem(group, query) {
  const row = document.createElement('div');
  row.className = 'search-history-row';
  const suggestion = document.createElement('button');
  suggestion.type = 'button';
  suggestion.className = 'search-suggestion search-option';
  suggestion.dataset.searchQuery = query;
  const text = document.createElement('span');
  text.className = 'search-suggestion-text';
  text.textContent = query;
  suggestion.append(text);
  registerSearchItem(suggestion, { kind: 'history', query });
  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'search-history-remove';
  remove.dataset.searchRemove = query;
  remove.setAttribute('aria-label', `Удалить из истории: ${query}`);
  remove.title = 'Удалить из истории';
  remove.append(createRemoveIcon());
  row.append(suggestion, remove);
  group.append(row);
}

function appendCompletionItem(group, query, sourceKind) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'search-suggestion search-option';
  button.dataset.searchQuery = query;
  const text = document.createElement('span');
  text.className = 'search-suggestion-text';
  const typed = elements.searchInput.value.trim();
  const queryLower = query.toLowerCase().replace(/ё/g, 'е');
  const typedLower = typed.toLowerCase().replace(/ё/g, 'е');
  if (typed && queryLower.startsWith(typedLower)) {
    const mark = document.createElement('mark');
    mark.textContent = query.slice(0, typed.length);
    text.append(mark, query.slice(typed.length));
  } else {
    text.textContent = query;
  }
  if (sourceKind === 'history') {
    const source = document.createElement('span');
    source.className = 'search-suggestion-source';
    source.textContent = 'история';
    button.append(text, source);
  } else if (sourceKind === 'path') {
    const source = document.createElement('span');
    source.className = 'search-suggestion-source';
    source.textContent = 'путь';
    button.append(text, source);
  } else {
    button.append(text);
  }
  registerSearchItem(button, { kind: 'completion', query });
  group.append(button);
}

function showSearchPanel() {
  elements.searchPanel.hidden = false;
  elements.searchResults.hidden = false;
  elements.searchWrap.classList.add('has-results');
  elements.searchInput.setAttribute('aria-expanded', 'true');
}

function renderHistoryPanel() {
  if (state.searchHistory.length === 0) {
    closeSearchResults();
    return;
  }
  resetSearchSelection();
  elements.searchResults.replaceChildren();
  const listbox = createSearchListbox();
  const group = createSearchGroup(listbox, 'История поиска', {
    id: 'search-group-history',
    clearHistory: true,
  });
  for (const query of state.searchHistory) {
    appendHistoryItem(group, query);
  }
  appendSearchKeyHint(listbox);
  elements.searchResults.append(listbox);
  showSearchPanel();
  updateSearchKeyHint();
}

function renderSearchPanel(
  results,
  query,
  completions,
  { pending = false } = {},
) {
  resetSearchSelection();
  elements.searchResults.replaceChildren();
  const listbox = createSearchListbox();
  if (completions.length > 0) {
    const historyKeys = new Set(
      state.searchHistory.map((item) =>
        item.toLowerCase().replace(/ё/g, 'е'),
      ),
    );
    const group = createSearchGroup(listbox, 'Варианты продолжения', {
      id: 'search-group-completions',
    });
    for (const completion of completions) {
      const normalized = completion.toLowerCase().replace(/ё/g, 'е');
      let source = 'vocabulary';
      if (historyKeys.has(normalized)) {
        source = 'history';
      } else if (/path:/i.test(completion)) {
        source = 'path';
      }
      appendCompletionItem(group, completion, source);
    }
  }
  const resultsGroup = document.createElement('div');
  resultsGroup.className = 'search-group';
  resultsGroup.setAttribute('role', 'group');
  resultsGroup.setAttribute('aria-labelledby', 'search-group-results');
  const meta = document.createElement('div');
  meta.className = 'search-meta';
  meta.id = 'search-group-results';
  meta.textContent = pending
    ? 'Поиск…'
    : results.length > 0
      ? `Найдено разделов: ${results.length}`
      : 'Ничего не найдено';
  resultsGroup.append(meta);
  if (!pending && results.length > 0) {
    const list = document.createElement('div');
    list.className = 'search-list';
    for (const result of results) {
      const link = buildSearchResult(result, query);
      link.classList.add('search-option');
      registerSearchItem(link, {
        kind: 'result',
        docPath: link.dataset.docPath,
        anchor: link.dataset.anchor || '',
      });
      list.append(link);
    }
    resultsGroup.append(list);
  } else if (!pending) {
    const hint = document.createElement('div');
    hint.className = 'search-empty-hint';
    hint.textContent = state.searchFolder
      ? 'В выбранной папке ничего не найдено. Попробуйте другой запрос или папку.'
      : 'Попробуйте другое слово или более короткий запрос.';
    resultsGroup.append(hint);
  }
  listbox.append(resultsGroup);
  if (state.searchItems.length > 0) {
    appendSearchKeyHint(listbox);
  }
  elements.searchResults.append(listbox);
  showSearchPanel();
  updateSearchKeyHint();
}

function closeSearchResults() {
  window.clearTimeout(state.searchTimer);
  resetSearchSelection();
  elements.searchResults.hidden = true;
  elements.searchResults.replaceChildren();
  elements.searchPanel.hidden = true;
  elements.searchWrap.classList.remove('has-results');
  elements.searchInput.setAttribute('aria-expanded', 'false');
}

function clearSearch() {
  elements.searchInput.value = '';
  window.clearTimeout(state.searchTimer);
  state.lastSearchQuery = '';
  closeSearchResults();
}

function rememberCurrentQuery(query) {
  const clean = String(query || '').trim();
  if (!clean) {
    return;
  }
  state.searchHistory = rememberSearch(state.searchHistory, clean);
  saveSearchHistory(state.searchHistory);
}

function applySearchQuery(query) {
  const clean = String(query || '').trim();
  if (!clean) {
    return;
  }
  rememberCurrentQuery(clean);
  elements.searchInput.value = clean;
  window.clearTimeout(state.searchTimer);
  elements.searchInput.focus();
  runSearch();
}

function activateSearchItem(item) {
  if (!item) {
    return;
  }
  if (item.kind === 'result') {
    const query = state.lastSearchQuery || elements.searchInput.value.trim();
    rememberCurrentQuery(query);
    const { docPath, anchor } = item;
    clearSearch();
    void navigate(docPath, anchor, { query });
    return;
  }
  applySearchQuery(item.query);
}

function runSearch({ record = false } = {}) {
  const raw = elements.searchInput.value;
  const query = raw.trim();
  if (!query) {
    renderHistoryPanel();
    return;
  }
  if (!state.searchIndex) {
    return;
  }
  if (record) {
    rememberCurrentQuery(query);
  }
  state.lastSearchQuery = query;
  let results = [];
  let completions = [];
  try {
    results = searchIndex(state.searchIndex, query, {
      limit: 5,
      folder: state.searchFolder,
    });
    completions = suggestCompletions(state.searchIndex, raw, {
      history: state.searchHistory,
      limit: 8,
      folder: state.searchFolder,
    });
  } catch (error) {
    console.error('DocAtlas: ошибка поиска', error);
  }
  renderSearchPanel(results, query, completions);
}

function renderPendingSearch() {
  const raw = elements.searchInput.value;
  const query = raw.trim();
  if (!query) {
    renderHistoryPanel();
    return;
  }
  if (!state.searchIndex) {
    return;
  }
  let completions = [];
  try {
    completions = suggestCompletions(state.searchIndex, raw, {
      history: state.searchHistory,
      limit: 8,
      folder: state.searchFolder,
    });
  } catch (error) {
    console.error('DocAtlas: ошибка подсказок', error);
  }
  renderSearchPanel([], query, completions, { pending: true });
}

function scheduleSearch() {
  window.clearTimeout(state.searchTimer);
  state.searchTimer = window.setTimeout(runSearch, 70);
}

function ensureSearchPanel() {
  const raw = elements.searchInput.value;
  if (!raw.trim()) {
    if (state.searchHistory.length === 0) {
      return;
    }
    if (elements.searchResults.hidden) {
      renderHistoryPanel();
    }
    return;
  }
  if (
    !elements.searchResults.hidden &&
    state.lastSearchQuery === raw.trim()
  ) {
    return;
  }
  window.clearTimeout(state.searchTimer);
  runSearch();
}

function bindSearchEvents() {
  elements.searchInput.addEventListener('input', () => {
    window.clearTimeout(state.searchTimer);
    state.lastSearchQuery = '';
    if (!elements.searchInput.value.trim()) {
      renderHistoryPanel();
      return;
    }
    renderPendingSearch();
    scheduleSearch();
  });
  elements.searchInput.addEventListener('focus', () => {
    if (elements.searchInput.value.trim()) {
      runSearch();
      return;
    }
    renderHistoryPanel();
  });
  elements.searchInput.addEventListener('keydown', (event) => {
    if (event.isComposing) {
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      closeSearchResults();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      ensureSearchPanel();
      if (state.searchItems.length === 0) {
        return;
      }
      if (event.key === 'ArrowDown') {
        setSearchActive(
          state.searchActiveIndex < 0 ? 0 : state.searchActiveIndex + 1,
        );
      } else {
        setSearchActive(
          state.searchActiveIndex <= 0
            ? state.searchItems.length - 1
            : state.searchActiveIndex - 1,
        );
      }
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      window.clearTimeout(state.searchTimer);
      const activeItem = state.searchItems[state.searchActiveIndex];
      if (activeItem) {
        activateSearchItem(activeItem);
        return;
      }
      const query = elements.searchInput.value.trim();
      if (!query) {
        return;
      }
      runSearch({ record: true });
    }
  });
  elements.searchFolder?.addEventListener('change', () => {
    state.searchFolder = elements.searchFolder.value;
    if (elements.searchInput.value.trim()) {
      runSearch();
    } else if (!elements.searchResults.hidden) {
      renderHistoryPanel();
    }
    elements.searchInput.focus();
  });
  elements.searchResults.addEventListener('mouseover', (event) => {
    const option = event.target.closest('[data-search-option]');
    if (!option) {
      return;
    }
    const index = Number(option.dataset.searchOption);
    if (!Number.isNaN(index) && index !== state.searchActiveIndex) {
      setSearchActive(index);
    }
  });
  elements.searchResults.addEventListener('click', (event) => {
    event.stopPropagation();
    const clearHistory = event.target.closest('[data-search-clear-history]');
    if (clearHistory) {
      event.preventDefault();
      state.searchHistory = [];
      saveSearchHistory(state.searchHistory);
      if (!elements.searchInput.value.trim()) {
        closeSearchResults();
        elements.searchInput.focus();
      }
      return;
    }
    const removeHistory = event.target.closest('[data-search-remove]');
    if (removeHistory) {
      event.preventDefault();
      state.searchHistory = removeSearch(
        state.searchHistory,
        removeHistory.dataset.searchRemove,
      );
      saveSearchHistory(state.searchHistory);
      if (!elements.searchInput.value.trim()) {
        renderHistoryPanel();
        elements.searchInput.focus();
      }
      return;
    }
    const suggestion = event.target.closest('[data-search-query]');
    if (suggestion) {
      event.preventDefault();
      applySearchQuery(suggestion.dataset.searchQuery);
      return;
    }
    const option = event.target.closest('[data-search-option]');
    if (!option) {
      return;
    }
    const item = state.searchItems[Number(option.dataset.searchOption)];
    if (!item || item.kind !== 'result') {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    activateSearchItem(item);
  });
  elements.searchPanel?.addEventListener('click', (event) => {
    event.stopPropagation();
  });
  document.addEventListener('click', (event) => {
    if (!elements.searchWrap.contains(event.target)) {
      closeSearchResults();
    }
  });
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      elements.searchInput.focus();
      elements.searchInput.select();
      return;
    }
    const target = event.target;
    const isEditable =
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      (target instanceof HTMLElement && target.isContentEditable);
    if (
      event.key === '/' &&
      !isEditable &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.altKey
    ) {
      event.preventDefault();
      elements.searchInput.focus();
    }
  });
}

function openDiagnosticsPanel() {
  if (!elements.diagnosticsPanel) {
    return;
  }
  state.lastFocusedBeforeDialog =
    document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;
  elements.diagnosticsPanel.hidden = false;
  elements.diagnosticsBackdrop.hidden = false;
  elements.diagnosticsToggle.setAttribute('aria-expanded', 'true');
  document.body.classList.add('diagnostics-open');
  renderDiagnosticsPanel();
  elements.diagnosticsClose?.focus();
  if (!state.diagnostics && !state.diagnosticsLoading) {
    void loadDiagnostics();
  }
}

function closeDiagnosticsPanel({ restoreFocus = true } = {}) {
  if (!elements.diagnosticsPanel || elements.diagnosticsPanel.hidden) {
    return;
  }
  elements.diagnosticsPanel.hidden = true;
  elements.diagnosticsBackdrop.hidden = true;
  elements.diagnosticsToggle.setAttribute('aria-expanded', 'false');
  document.body.classList.remove('diagnostics-open');
  if (restoreFocus) {
    const target = state.lastFocusedBeforeDialog || elements.diagnosticsToggle;
    if (target instanceof HTMLElement) {
      target.focus();
    }
  }
  state.lastFocusedBeforeDialog = null;
}

const DIAGNOSTICS_FILTERS = [
  {
    summaryKey: 'brokenLinks',
    kind: 'broken-link',
    label: 'Битые ссылки',
    hint: 'Ссылки на отсутствующие Markdown-документы или файлы',
  },
  {
    summaryKey: 'brokenAnchors',
    kind: 'broken-anchor',
    label: 'Битые якоря',
    hint: 'Ссылки на несуществующие заголовки или якоря',
  },
  {
    summaryKey: 'missingFiles',
    kind: 'missing-file',
    label: 'Нет файла',
    hint: 'Ссылки на отсутствующие файлы, кроме Markdown',
  },
  {
    summaryKey: 'missingAlt',
    kind: 'missing-alt',
    label: 'Нет alt',
    hint: 'Изображения без альтернативного текста alt',
  },
  {
    summaryKey: 'missingTitles',
    kind: 'missing-title',
    label: 'Нет заголовка',
    hint: 'Документы без заголовка первого уровня',
  },
  {
    summaryKey: 'orphanDocuments',
    kind: 'orphan-document',
    label: 'Нет входящих ссылок',
    hint: 'Документы, на которые не ссылается ни один другой документ',
  },
  {
    summaryKey: 'todos',
    kind: 'todo',
    label: 'TODO',
    hint: 'Отметки TODO, FIXME и XXX в тексте',
  },
  {
    summaryKey: 'staleCodeExamples',
    kind: 'stale-code',
    label: 'Устаревший код',
    hint: 'Предупреждение: пример кода ссылается на отсутствующий файл. Не меняет код возврата --diagnostics',
  },
];

function kindHint(kind) {
  return DIAGNOSTICS_FILTERS.find((item) => item.kind === kind)?.hint || '';
}

function kindLabel(kind) {
  const labels = {
    'broken-link': 'Битая ссылка',
    'broken-anchor': 'Битый якорь',
    'missing-file': 'Нет файла',
    'missing-alt': 'Нет alt',
    'missing-title': 'Нет заголовка',
    'orphan-document': 'Нет входящих ссылок',
    todo: 'TODO',
    'stale-code': 'Устаревший пример',
  };
  return labels[kind] || kind || 'Проблема';
}

function formatDiagnosticsTime(value) {
  if (!value) {
    return '';
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return '';
  }
  return date.toLocaleString('ru-RU');
}

function setDiagnosticsTab(tab) {
  state.diagnosticsTab = tab === 'json' ? 'json' : 'issues';
  const jsonTab = state.diagnosticsTab === 'json';
  elements.diagnosticsTabIssues.classList.toggle('is-active', !jsonTab);
  elements.diagnosticsTabIssues.setAttribute(
    'aria-selected',
    jsonTab ? 'false' : 'true',
  );
  elements.diagnosticsTabJson.classList.toggle('is-active', jsonTab);
  elements.diagnosticsTabJson.setAttribute(
    'aria-selected',
    jsonTab ? 'true' : 'false',
  );
  elements.diagnosticsIssuesPane.hidden = jsonTab;
  elements.diagnosticsJsonPane.hidden = !jsonTab;
}

function updateDiagnosticsBadge() {
  if (!elements.diagnosticsBadge) {
    return;
  }
  const summary = state.diagnostics?.summary;
  const count =
    state.diagnostics?.status === 'ready' && summary
      ? Number(summary.issues) || 0
      : null;
  if (count && count > 0) {
    elements.diagnosticsBadge.textContent = count > 99 ? '99+' : String(count);
    elements.diagnosticsBadge.hidden = false;
  } else {
    elements.diagnosticsBadge.hidden = true;
  }
  const title =
    count === null
      ? 'Диагностика документации'
      : count > 0
        ? `Диагностика документации: проблем — ${count}`
        : 'Диагностика документации: проблем нет';
  elements.diagnosticsToggle.title = title;
}

function formatDiagnosticsNumber(value) {
  return new Intl.NumberFormat('ru-RU').format(Number(value) || 0);
}

function createDiagnosticsOverview(store) {
  const summary = store.summary;
  const overview = document.createElement('div');
  overview.className = 'diagnostics-overview';
  const metrics = [
    ['Документы', formatDiagnosticsNumber(summary.documents), 'Число документов в текущем наборе'],
    ['Слова', formatDiagnosticsNumber(summary.words), 'Общее число слов в документах'],
    [
      'Проблемы',
      formatDiagnosticsNumber(summary.issues),
      `Ошибки: ${Number(summary.errors ?? 0)}, предупреждения: ${Number(
        summary.warnings ?? 0,
      )}`,
    ],
  ];
  if (store.codeCoverage && store.codeCoverage.references > 0) {
    metrics.push([
      'Покрытие',
      `${Math.round(store.codeCoverage.coverage * 100)}%`,
      'Доля ссылок примеров кода на существующие файлы репозитория',
    ]);
  }
  for (const [label, value, hint] of metrics) {
    const item = document.createElement('div');
    item.className = 'diagnostics-metric';
    item.title = hint;
    const number = document.createElement('span');
    number.className = 'diagnostics-metric-value';
    number.textContent = value;
    const caption = document.createElement('span');
    caption.className = 'diagnostics-metric-label';
    caption.textContent = label;
    item.append(number, caption);
    overview.append(item);
  }
  return overview;
}

function createDiagnosticsCard({
  label,
  value,
  hint = '',
  filterKind = '',
}) {
  const card = document.createElement(filterKind ? 'button' : 'div');
  card.className = 'diagnostics-card';
  if (filterKind) {
    card.type = 'button';
    const active = state.diagnosticsFilters.has(filterKind);
    card.classList.toggle('is-filter', true);
    card.classList.toggle('is-active', active);
    card.classList.toggle('is-empty', !Number(value));
    card.dataset.filterKind = filterKind;
    card.dataset.kind = filterKind;
    card.setAttribute('aria-pressed', String(active));
    card.title = hint || label;
    card.setAttribute(
      'aria-label',
      `${label}: ${value}. ${hint || label}`,
    );
    card.addEventListener('click', () => {
      if (state.diagnosticsFilters.has(filterKind)) {
        state.diagnosticsFilters.delete(filterKind);
      } else {
        state.diagnosticsFilters.add(filterKind);
      }
      renderDiagnosticsPanel();
      const nextCard = elements.diagnosticsSummary?.querySelector(
        `[data-filter-kind="${filterKind}"]`,
      );
      if (nextCard instanceof HTMLElement) {
        nextCard.focus();
      }
    });
  } else if (hint) {
    card.title = hint;
  }
  const caption = document.createElement('span');
  caption.className = 'diagnostics-card-label';
  caption.textContent = label;
  const number = document.createElement('span');
  number.className = 'diagnostics-card-value';
  number.textContent = String(value ?? 0);
  card.append(caption, number);
  return card;
}

function renderDiagnosticsPanel() {
  if (!elements.diagnosticsPanel) {
    return;
  }
  const store = state.diagnostics;
  const ready = store?.status === 'ready' && store.summary;
  elements.diagnosticsGenerated.textContent = ready
    ? `Рассчитано: ${formatDiagnosticsTime(store.generatedAt)}`
    : state.diagnosticsLoading
      ? 'Расчёт диагностики…'
      : 'Диагностика недоступна';
  elements.diagnosticsSummary.replaceChildren();
  const issues = ready && Array.isArray(store.issues) ? store.issues : [];
  if (ready) {
    const summary = store.summary;
    elements.diagnosticsSummary.append(createDiagnosticsOverview(store));
    const head = document.createElement('div');
    head.className = 'diagnostics-filter-head';
    const title = document.createElement('span');
    title.className = 'diagnostics-section-title';
    title.textContent = 'Типы проблем';
    head.append(title);
    if (state.diagnosticsFilters.size > 0) {
      const reset = document.createElement('button');
      reset.type = 'button';
      reset.className = 'diagnostics-clear-filters';
      reset.textContent = 'Сбросить';
      reset.setAttribute('aria-label', 'Сбросить фильтр типов проблем');
      reset.addEventListener('click', () => {
        state.diagnosticsFilters.clear();
        renderDiagnosticsPanel();
        const firstCard = elements.diagnosticsSummary?.querySelector(
          '.diagnostics-card',
        );
        if (firstCard instanceof HTMLElement) {
          firstCard.focus();
        }
      });
      head.append(reset);
    }
    elements.diagnosticsSummary.append(head);
    const grid = document.createElement('div');
    grid.className = 'diagnostics-filter-grid';
    for (const filter of DIAGNOSTICS_FILTERS) {
      const count =
        summary[filter.summaryKey] !== undefined
          ? Number(summary[filter.summaryKey]) || 0
          : issues.filter((issue) => issue.kind === filter.kind).length;
      grid.append(
        createDiagnosticsCard({
          label: filter.label,
          value: count,
          hint: filter.hint,
          filterKind: filter.kind,
        }),
      );
    }
    elements.diagnosticsSummary.append(grid);
  }
  elements.diagnosticsIssues.replaceChildren();
  const visibleIssues =
    state.diagnosticsFilters.size === 0
      ? issues
      : issues.filter((issue) => state.diagnosticsFilters.has(issue.kind));
  if (!ready) {
    const empty = document.createElement('p');
    empty.className = 'diagnostics-empty';
    empty.textContent = state.diagnosticsLoading
      ? 'Идёт расчёт диагностики…'
      : 'Сервер не вернул отчёт диагностики.';
    elements.diagnosticsIssues.append(empty);
  } else if (issues.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'diagnostics-empty';
    empty.textContent = 'Проблем не найдено.';
    elements.diagnosticsIssues.append(empty);
  } else if (visibleIssues.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'diagnostics-empty';
    empty.textContent = 'Нет проблем выбранных типов.';
    elements.diagnosticsIssues.append(empty);
  } else {
    const list = document.createElement('ul');
    list.className = 'diagnostics-issue-list';
    for (const issue of visibleIssues) {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'diagnostics-issue';
      button.dataset.path = issue.path || '';
      button.dataset.line = String(issue.line || 1);
      button.dataset.kind = issue.kind || '';
      const severity =
        issue.severity || (issue.kind === 'stale-code' ? 'warning' : 'error');
      button.dataset.severity = severity;
      button.classList.toggle('is-warning', severity === 'warning');
      const head = document.createElement('span');
      head.className = 'diagnostics-issue-head';
      const badge = document.createElement('span');
      badge.className = `diagnostics-kind diagnostics-kind-${(issue.kind || 'other').replace(/[^a-z-]/g, '')}`;
      badge.textContent = kindLabel(issue.kind);
      badge.title =
        severity === 'warning'
          ? `Предупреждение. ${kindHint(issue.kind)}`
          : kindHint(issue.kind) || kindLabel(issue.kind);
      const location = document.createElement('span');
      location.className = 'diagnostics-location';
      location.textContent = `${issue.path || ''}:${issue.line || 1}`;
      head.append(badge, location);
      const message = document.createElement('span');
      message.className = 'diagnostics-message';
      message.textContent = issue.message || '';
      button.append(head, message);
      button.setAttribute(
        'aria-label',
        `${kindLabel(issue.kind)}${
          severity === 'warning' ? ' (предупреждение)' : ''
        }: ${issue.path || ''}:${issue.line || 1}. ${issue.message || ''}`,
      );
      button.addEventListener('click', () => {
        void revealDiagnosticIssue(issue);
      });
      item.append(button);
      list.append(item);
    }
    elements.diagnosticsIssues.append(list);
  }
  const json = store?.raw ? formatDiagnosticsJson(store) : '';
  elements.diagnosticsJson.textContent = json || 'Диагностика недоступна.';
  elements.diagnosticsJsonPane.hidden = state.diagnosticsTab !== 'json';
  elements.diagnosticsIssuesPane.hidden = state.diagnosticsTab === 'json';
}

async function loadDiagnostics({ silent = false } = {}) {
  if (state.diagnosticsLoading) {
    return;
  }
  state.diagnosticsLoading = true;
  if (!elements.diagnosticsPanel?.hidden) {
    renderDiagnosticsPanel();
  }
  try {
    const store = await fetchDiagnostics();
    state.diagnostics = store;
    updateDiagnosticsBadge();
    if (!elements.diagnosticsPanel?.hidden) {
      renderDiagnosticsPanel();
    }
  } catch {
    if (!silent) {
      state.diagnostics = null;
      updateDiagnosticsBadge();
    }
  } finally {
    state.diagnosticsLoading = false;
    if (!elements.diagnosticsPanel?.hidden) {
      renderDiagnosticsPanel();
    }
  }
}

async function revealDiagnosticIssue(issue) {
  if (!issue?.path) {
    return;
  }
  closeDiagnosticsPanel({ restoreFocus: false });
  if (!state.documentMeta.has(issue.path)) {
    showToast('Документ не входит в текущий набор');
    return;
  }
  if (state.currentPath !== issue.path) {
    await navigate(issue.path, '');
  } else {
    clearSearchHighlights();
  }
  clearSourceLineHighlight();
  const line = Number(issue.line) || 1;
  if (!scrollToSourceLine(line)) {
    showToast(`Строка ${line} не найдена в отображении`);
  }
}

function bindDiagnosticsEvents() {
  elements.diagnosticsToggle?.addEventListener('click', () => {
    if (elements.diagnosticsPanel.hidden) {
      openDiagnosticsPanel();
    } else {
      closeDiagnosticsPanel();
    }
  });
  elements.diagnosticsClose?.addEventListener('click', () => {
    closeDiagnosticsPanel();
  });
  elements.diagnosticsBackdrop?.addEventListener('click', () => {
    closeDiagnosticsPanel();
  });
  elements.diagnosticsRefresh?.addEventListener('click', () => {
    void loadDiagnostics();
  });
  elements.diagnosticsTabIssues?.addEventListener('click', () => {
    setDiagnosticsTab('issues');
  });
  elements.diagnosticsTabJson?.addEventListener('click', () => {
    setDiagnosticsTab('json');
  });
  elements.diagnosticsCopyJson?.addEventListener('click', async () => {
    const text = elements.diagnosticsJson.textContent || '';
    if (!text.trim()) {
      return;
    }
    const copied = await copyText(text);
    showToast(copied ? 'JSON скопирован' : 'Не удалось скопировать JSON');
  });
}

function resetPrintSelection() {
  state.printSelectionRange = null;
  updatePrintMenuState();
}

function printSelectionIsValid() {
  const range = state.printSelectionRange;
  if (!range) {
    return false;
  }
  const ancestor = range.commonAncestorContainer;
  if (!ancestor || !ancestor.isConnected) {
    return false;
  }
  if (!elements.article.contains(ancestor)) {
    return false;
  }
  return range.toString().trim().length > 0;
}

function updatePrintMenuState() {
  if (!elements.printSelection) {
    return;
  }
  const available = printSelectionIsValid();
  elements.printSelection.disabled = !available;
  elements.printSelection.title = available
    ? 'Печать только выделенного текста'
    : 'Сначала выделите текст в документе';
}

function capturePrintSelection() {
  const selection = window.getSelection?.();
  if (!selection || selection.rangeCount === 0 || selection.isCollapsed) {
    return;
  }
  const range = selection.getRangeAt(0);
  const ancestor = range.commonAncestorContainer;
  if (!ancestor || !elements.article.contains(ancestor)) {
    state.printSelectionRange = null;
    updatePrintMenuState();
    return;
  }
  if (!range.toString().trim()) {
    return;
  }
  state.printSelectionRange = range.cloneRange();
  updatePrintMenuState();
}

function setPrintMenuOpen(open, { focusToggle = false } = {}) {
  if (!elements.printMenu || !elements.printToggle) {
    return;
  }
  if (open) {
    updatePrintMenuState();
  }
  elements.printMenu.hidden = !open;
  elements.printToggle.setAttribute('aria-expanded', String(open));
  elements.printControl?.classList.toggle('is-open', open);
  if (open) {
    const first = elements.printMenu.querySelector(
      'button:not([disabled])',
    );
    first?.focus();
  } else if (focusToggle) {
    elements.printToggle.focus();
  }
}

function closePrintMenu({ focusToggle = false } = {}) {
  if (!elements.printMenu || elements.printMenu.hidden) {
    if (focusToggle) {
      elements.printToggle?.focus();
    }
    return;
  }
  setPrintMenuOpen(false, { focusToggle });
}

function cleanupPrintView() {
  elements.printRoot?.replaceChildren();
  document.body.classList.remove('print-prepared');
}

function createPrintMeta(docPath) {
  const meta = document.createElement('div');
  meta.className = 'print-doc-meta';
  meta.textContent = docPath;
  return meta;
}

async function createPrintDocumentSection(docPath) {
  const doc = state.documents.get(docPath) || (await getDocument(docPath));
  if (!doc) {
    return null;
  }
  const section = document.createElement('section');
  section.className = 'print-doc';
  section.dataset.docPath = docPath;
  const body = document.createElement('div');
  body.className = 'markdown-body';
  body.innerHTML = renderMarkdown(doc.content);
  rewriteDocumentUrls(body, docPath);
  section.append(createPrintMeta(docPath), body);
  return section;
}

function createPrintSelectionSection() {
  if (!printSelectionIsValid()) {
    return null;
  }
  const section = document.createElement('section');
  section.className = 'print-doc print-selection';
  const body = document.createElement('div');
  body.className = 'markdown-body print-fragment';
  body.append(state.printSelectionRange.cloneContents());
  section.append(createPrintMeta(state.currentPath || ''), body);
  return section;
}

function sanitizePrintContent(root) {
  root
    .querySelectorAll(
      '.heading-anchor-button, .code-toolbar, .mermaid-toolbar, .mermaid-tool, .code-copy-button, button, script, style',
    )
    .forEach((element) => element.remove());
  root.querySelectorAll('details').forEach((details) => {
    details.open = true;
  });
  root.querySelectorAll('mark.search-hit').forEach((mark) => {
    mark.replaceWith(document.createTextNode(mark.textContent || ''));
  });
  root
    .querySelectorAll(
      '.source-line-highlight, .anchor-highlight, .search-hit-focus, .is-fullscreen',
    )
    .forEach((element) => {
      element.classList.remove(
        'source-line-highlight',
        'anchor-highlight',
        'search-hit-focus',
        'is-fullscreen',
      );
    });
  for (const wrapper of root.querySelectorAll('.mermaid-diagram')) {
    wrapper.removeAttribute('data-zoom');
    for (const svg of wrapper.querySelectorAll('svg')) {
      svg.style.removeProperty('width');
      svg.style.removeProperty('max-width');
      svg.style.removeProperty('height');
      svg.style.maxWidth = '100%';
      svg.style.height = 'auto';
    }
  }
  root.querySelectorAll('img').forEach((image) => {
    image.setAttribute('loading', 'eager');
    image.setAttribute('decoding', 'sync');
  });
}

async function renderPrintMermaid(root) {
  if (!root.querySelector('.mermaid-diagram')) {
    return;
  }
  try {
    const hasSource = root.querySelector(
      '.mermaid-diagram[data-mermaid-source]',
    );
    if (hasSource) {
      await resetMermaidDiagrams(root, 'light');
    } else {
      await renderMermaidDiagrams(root, 'light');
    }
  } catch (error) {
    console.warn('DocAtlas: ошибка отрисовки диаграмм для печати', error);
  } finally {
    initializeMermaid(state.theme);
  }
}

function waitForPrintImages(container, timeoutMs = 4000) {
  const pending = [...container.querySelectorAll('img')].filter(
    (image) => !image.complete,
  );
  if (pending.length === 0) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) {
        return;
      }
      settled = true;
      window.clearTimeout(timer);
      resolve();
    };
    const timer = window.setTimeout(finish, timeoutMs);
    let remaining = pending.length;
    for (const image of pending) {
      const done = () => {
        remaining -= 1;
        if (remaining <= 0) {
          finish();
        }
      };
      image.addEventListener('load', done, { once: true });
      image.addEventListener('error', done, { once: true });
    }
  });
}

async function printDocumentation(mode) {
  if (state.printBusy) {
    return;
  }
  closePrintMenu();
  if (mode === 'selection' && !printSelectionIsValid()) {
    showToast('Выделите фрагмент текста в документе', 2200);
    return;
  }
  state.printBusy = true;
  cleanupPrintView();
  try {
    if (mode === 'selection') {
      const section = createPrintSelectionSection();
      if (!section) {
        throw new Error('Нет выделенного фрагмента');
      }
      elements.printRoot.append(section);
    } else if (mode === 'current') {
      if (!state.currentPath) {
        showToast('Документ не открыт', 2000);
        return;
      }
      const section = await createPrintDocumentSection(state.currentPath);
      if (!section) {
        throw new Error('Текущий документ недоступен');
      }
      elements.printRoot.append(section);
    } else if (mode === 'all') {
      await loadAllDocuments();
      const paths = orderedDocumentPaths([...state.documentMeta.keys()]);
      const sections = [];
      for (const docPath of paths) {
        const section = await createPrintDocumentSection(docPath);
        if (section) {
          sections.push(section);
        }
      }
      if (sections.length === 0) {
        showToast('Нет документов для печати', 2000);
        return;
      }
      elements.printRoot.append(...sections);
    } else {
      return;
    }
    sanitizePrintContent(elements.printRoot);
    await renderPrintMermaid(elements.printRoot);
    sanitizePrintContent(elements.printRoot);
    await waitForPrintImages(elements.printRoot);
    document.body.classList.add('print-prepared');
    window.print();
  } catch (error) {
    cleanupPrintView();
    showToast('Не удалось подготовить печать', 2400);
    console.warn('DocAtlas: ошибка подготовки печати', error);
  } finally {
    state.printBusy = false;
  }
}

function bindPrintEvents() {
  if (!elements.printToggle || !elements.printMenu) {
    return;
  }
  elements.printToggle.addEventListener('click', () => {
    setPrintMenuOpen(elements.printMenu.hidden);
  });
  elements.printMenu.addEventListener('click', (event) => {
    const item = event.target.closest('[data-print-mode]');
    if (!item || item.disabled) {
      return;
    }
    void printDocumentation(item.dataset.printMode);
  });
  elements.printMenu.addEventListener('keydown', (event) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
      return;
    }
    const items = [
      ...elements.printMenu.querySelectorAll('button:not([disabled])'),
    ];
    if (items.length === 0) {
      return;
    }
    event.preventDefault();
    const currentIndex = items.indexOf(document.activeElement);
    let nextIndex = 0;
    if (event.key === 'ArrowDown') {
      nextIndex = (currentIndex + 1) % items.length;
    } else if (event.key === 'ArrowUp') {
      nextIndex = (currentIndex - 1 + items.length) % items.length;
    } else if (event.key === 'End') {
      nextIndex = items.length - 1;
    }
    items[nextIndex].focus();
  });
  elements.printControl?.addEventListener('focusout', (event) => {
    if (
      elements.printMenu.hidden ||
      elements.printControl.contains(event.relatedTarget)
    ) {
      return;
    }
    closePrintMenu();
  });
  document.addEventListener('click', (event) => {
    if (elements.printMenu.hidden) {
      return;
    }
    if (elements.printControl?.contains(event.target)) {
      return;
    }
    closePrintMenu();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || elements.printMenu.hidden) {
      return;
    }
    event.preventDefault();
    closePrintMenu({ focusToggle: true });
  });
  document.addEventListener('selectionchange', capturePrintSelection);
  window.addEventListener('afterprint', cleanupPrintView);
  updatePrintMenuState();
}

function bindThemeAndLightboxEvents() {
  const openLightbox = (image) => {
    const source = image.currentSrc || image.src || image.getAttribute('src');
    if (!source) {
      return;
    }
    state.lastFocusedBeforeDialog =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    elements.lightboxImage.src = source;
    elements.lightboxImage.alt = image.alt || '';
    elements.imageLightbox.hidden = false;
    document.body.classList.add('lightbox-open');
    elements.lightboxClose.focus();
  };
  const closeLightbox = () => {
    if (!elements.imageLightbox || elements.imageLightbox.hidden) {
      return;
    }
    elements.imageLightbox.hidden = true;
    elements.lightboxImage.removeAttribute('src');
    document.body.classList.remove('lightbox-open');
    const target = state.lastFocusedBeforeDialog;
    state.lastFocusedBeforeDialog = null;
    if (target instanceof HTMLElement) {
      target.focus();
    }
  };
  elements.lightboxClose?.addEventListener('click', closeLightbox);
  elements.imageLightbox?.addEventListener('click', (event) => {
    if (event.target === elements.imageLightbox) {
      closeLightbox();
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !elements.imageLightbox.hidden) {
      event.preventDefault();
      closeLightbox();
      return;
    }
    if (
      event.key === 'Escape' &&
      elements.diagnosticsPanel &&
      !elements.diagnosticsPanel.hidden
    ) {
      event.preventDefault();
      closeDiagnosticsPanel();
      return;
    }
    if (
      event.key === 'Tab' &&
      elements.diagnosticsPanel &&
      !elements.diagnosticsPanel.hidden
    ) {
      const focusable = [
        ...elements.diagnosticsPanel.querySelectorAll(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      ].filter((element) => element.offsetParent !== null);
      if (focusable.length === 0) {
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  });
  return { openLightbox, closeLightbox };
}

let lightboxController = null;

function bindNavigationEvents() {
  elements.brandLink.addEventListener('click', (event) => {
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    navigateHome();
  });

  elements.tree.addEventListener('click', (event) => {
    const link = event.target.closest('a.tree-link');
    if (!link) {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    void navigate(link.dataset.docPath, '');
  });

  const handleTocClick = (event) => {
    const link = event.target.closest('[data-toc-anchor]');
    if (!link) {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    navigateToAnchor(link.dataset.tocAnchor);
  };
  elements.tocList?.addEventListener('click', handleTocClick);
  elements.tocInlineList?.addEventListener('click', handleTocClick);
  elements.docPath.addEventListener('click', (event) => {
    const homeLink = event.target.closest('.breadcrumb-home');
    if (!homeLink) {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    navigateHome();
  });
  elements.docPager.addEventListener('click', (event) => {
    const link = event.target.closest('a[data-doc-path]');
    if (!link) {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    event.preventDefault();
    void navigate(link.dataset.docPath, '');
  });

  elements.article.addEventListener('click', (event) => {
    const image = event.target.closest('img');
    if (image && !image.closest('.mermaid-diagram')) {
      if (
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey ||
        event.button !== 0
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      lightboxController?.openLightbox(image);
      return;
    }
    const link = event.target.closest('a[href]');
    if (!link) {
      return;
    }
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey ||
      event.button !== 0
    ) {
      return;
    }
    const href = link.getAttribute('href');
    if (!href) {
      return;
    }
    if (href.startsWith('#')) {
      event.preventDefault();
      const anchor = resolveContentTarget(
        state.currentPath || '',
        href,
      ).anchor;
      state.currentAnchor = anchor;
      clearSearchHighlights();
      navigateToAnchor(anchor);
      return;
    }
    if (link.target === '_blank') {
      return;
    }
    if (href.startsWith('/doc/')) {
      event.preventDefault();
      const url = new URL(link.href, window.location.href);
      const route = parseRoute(
        { pathname: url.pathname, hash: url.hash },
        state.bundle?.homeDocument || null,
      );
      void navigate(route.docPath, route.anchor);
    }
  });

  window.addEventListener('popstate', () => {
    void handleRoute();
  });
  window.addEventListener('hashchange', () => {
    void handleRoute();
  });
  window.addEventListener(
    'scroll',
    () => {
      if (!state.currentPath || elements.article.hidden) {
        return;
      }
      saveCurrentScroll({ persist: false });
      scheduleActiveHeadingUpdate();
    },
    { passive: true },
  );
  window.addEventListener('pagehide', () => {
    saveCurrentScroll({ persist: true });
    state.sseSource?.close();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      saveCurrentScroll({ persist: true });
    }
  });
}

function renderEmpty() {
  if (state.currentPath === null && state.bundle?.homeDocument === null) {
    renderNotFound(null);
  }
}

async function getDocument(docPath, { force = false } = {}) {
  const meta = state.documentMeta.get(docPath);
  if (!meta) {
    return null;
  }
  const cached = state.documents.get(docPath);
  if (cached && !force && cached.etag === meta.etag) {
    return cached;
  }
  if (state.documentLoads.has(docPath) && !force) {
    return state.documentLoads.get(docPath);
  }
  const load = (async () => {
    const payload = await fetchDocument(docPath, { etag: cached?.etag });
    let content;
    let etag;
    if (payload.notModified) {
      if (!cached || typeof cached.content !== 'string') {
        throw new Error(
          `Сервер сообщил, что документ ${docPath} не изменился, но кэш пуст`,
        );
      }
      content = cached.content;
      etag = payload.etag || cached.etag || meta.etag;
    } else {
      content = payload.content;
      etag = payload.etag || meta.etag;
    }
    const doc = {
      path: docPath,
      content,
      etag,
      size: payload.size ?? meta.size,
      mtimeMs: payload.mtimeMs ?? meta.mtimeMs,
      sections: null,
    };
    doc.sections = parseDocumentSections(doc);
    state.documents.set(docPath, doc);
    return doc;
  })();
  state.documentLoads.set(docPath, load);
  try {
    return await load;
  } finally {
    if (state.documentLoads.get(docPath) === load) {
      state.documentLoads.delete(docPath);
    }
  }
}

async function loadAllDocuments() {
  const paths = [...state.documentMeta.keys()];
  if (paths.length === 0) {
    return;
  }
  let cursor = 0;
  const workerCount = Math.min(6, paths.length);
  const worker = async () => {
    while (cursor < paths.length) {
      const docPath = paths[cursor];
      cursor += 1;
      try {
        await getDocument(docPath);
      } catch (error) {
        console.warn(`DocAtlas: не удалось загрузить ${docPath}`, error);
      }
    }
  };
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
}

async function rebuildSearchIndex() {
  const version = ++state.searchIndexVersion;
  const documents = [];
  for (const docPath of state.documentMeta.keys()) {
    const doc = state.documents.get(docPath);
    if (!doc) {
      continue;
    }
    documents.push({
      path: doc.path,
      sections: doc.sections || parseDocumentSections(doc),
    });
  }
  const index = await buildSearchIndex(documents, {
    WorkerImpl: typeof globalThis.Worker === 'function' ? globalThis.Worker : undefined,
    workerUrl: '/assets/js/search-worker.js',
  });
  if (version !== state.searchIndexVersion) {
    return;
  }
  state.searchIndex = index;
  updateFolderFilter();
  if (elements.searchInput.value.trim() && !elements.searchResults.hidden) {
    runSearch();
  }
}

function applyBundleMetadata(bundle) {
  state.bundle = bundle;
  state.appName = bundle.appName || 'DocAtlas';
  const previousMeta = state.documentMeta;
  const nextMeta = new Map(
    (bundle.documents || []).map((doc) => [doc.path, doc]),
  );
  const changed = new Set();
  for (const [docPath, meta] of nextMeta) {
    const old = previousMeta.get(docPath);
    if (!old || old.etag !== meta.etag) {
      changed.add(docPath);
    }
  }
  for (const docPath of previousMeta.keys()) {
    if (!nextMeta.has(docPath)) {
      state.documents.delete(docPath);
      changed.add(docPath);
    }
  }
  state.documentMeta = nextMeta;
  elements.brandName.textContent = state.appName;
  const rootName = bundle.rootName || '';
  elements.sidebarRoot.textContent = rootName ? `Корень · ${rootName}` : '';
  elements.sidebarRoot.title = rootName
    ? `Корень документации: ${rootName}`
    : 'Корень документации';
  elements.sidebarRoot.hidden = !rootName;
  elements.docCount.textContent = String(nextMeta.size);
  if (state.currentPath === null) {
    document.title = bundle.rootName
      ? `${state.appName} — ${bundle.rootName}`
      : state.appName;
  }
  renderDocumentTree(state.currentPath);
  return changed;
}

async function loadBundle() {
  setLoading(true);
  try {
    const bundle = await fetchBundle();
    state.currentPath = null;
    state.currentAnchor = '';
    state.renderVersion += 1;
    state.documents.clear();
    state.documentMeta = new Map();
    applyBundleMetadata(bundle);
    await loadAllDocuments();
    await rebuildSearchIndex();
    await handleRoute();
    if (!state.bundle.homeDocument && state.documentMeta.size === 0) {
      renderEmpty();
      return;
    }
    if (!elements.article.hidden) {
      showArticle();
    }
    void loadDiagnostics({ silent: true });
    connectLiveReload();
  } catch (error) {
    setLoading(false);
    const wrapper = document.createElement('div');
    wrapper.className = 'state-message state-error';
    const title = document.createElement('h1');
    title.textContent = 'Не удалось загрузить документацию';
    const message = document.createElement('p');
    message.textContent =
      error instanceof Error ? error.message : String(error);
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.className = 'button-link';
    retry.textContent = 'Повторить';
    retry.addEventListener('click', () => {
      void loadBundle();
    });
    wrapper.append(title, message, retry);
    elements.article.replaceChildren(wrapper);
    showArticle();
  }
}

async function refreshBundleFromServer() {
  if (state.refreshInFlight) {
    state.refreshQueued = true;
    return;
  }
  state.refreshInFlight = true;
  try {
    const bundle = await fetchBundle();
    const changed = applyBundleMetadata(bundle);
    if (changed.size > 0) {
      await loadAllDocuments();
      await rebuildSearchIndex();
      const activePath = state.currentPath;
      if (activePath && !state.documentMeta.has(activePath)) {
        state.renderVersion += 1;
        renderNotFound(activePath, '');
      } else if (activePath && changed.has(activePath)) {
        const anchor = state.currentAnchor || captureRouteAnchor();
        await renderDocument(activePath, anchor, {
          preserveScroll: !anchor,
          force: true,
        });
      } else if (activePath) {
        updateActiveTreeItem(elements.tree, activePath);
      }
      showToast('Документация обновлена', 2000);
      if (state.diagnostics) {
        void loadDiagnostics({ silent: true });
      }
    }
  } catch (error) {
    // При остановке сервера fetch отклоняется с TypeError: это ожидаемо.
    if (!(error instanceof TypeError)) {
      console.warn('DocAtlas: не удалось обновить документацию', error);
    }
  } finally {
    state.refreshInFlight = false;
    if (state.refreshQueued) {
      state.refreshQueued = false;
      void refreshBundleFromServer();
    }
  }
}

function scheduleLiveRefresh() {
  window.clearTimeout(state.refreshTimer);
  state.refreshTimer = window.setTimeout(() => {
    state.refreshTimer = null;
    void refreshBundleFromServer();
  }, 150);
}

function connectLiveReload() {
  if (state.sseSource || !('EventSource' in globalThis)) {
    return;
  }
  window.setTimeout(() => {
    if (state.sseSource || !('EventSource' in globalThis)) {
      return;
    }
    try {
      const source = new EventSource('/api/events');
      state.sseSource = source;
      source.addEventListener('ready', () => {
        scheduleLiveRefresh();
      });
      source.addEventListener('reload', () => {
        scheduleLiveRefresh();
      });
      source.addEventListener('error', () => {
        // EventSource сам повторит подключение.
      });
    } catch {
      // Без live-reload интерфейс продолжает работать.
    }
  }, 800);
}

function init() {
  if (!globalThis.DocAtlasVendor) {
    const wrapper = document.createElement('div');
    wrapper.className = 'state-message state-error';
    wrapper.innerHTML =
      '<h1>Браузерный набор DocAtlas не загружен</h1><p>Проверьте файлы в public/vendor.</p>';
    elements.article.replaceChildren(wrapper);
    showArticle();
    return;
  }
  state.theme = loadTheme();
  applyTheme(state.theme, { rerenderDiagrams: false });
  state.contentWidth = loadContentWidth();
  applyContentWidth(state.contentWidth);
  state.searchHistory = loadSearchHistory();
  state.scrollPositions = loadScrollPositions();
  state.collapsedFolders = loadCollapsedFolders();
  sidebarController = createSidebarController({
    elements: {
      sidebar: elements.sidebar,
      menuToggle: elements.menuToggle,
      sidebarCollapse: elements.sidebarCollapse,
      sidebarResizer: elements.sidebarResizer,
      sidebarBackdrop: elements.sidebarBackdrop,
    },
  });
  tocController = createTocPanelController({
    elements: {
      panel: elements.toc,
      toggle: elements.tocToggle,
      collapse: elements.tocCollapse,
      resizer: elements.tocResizer,
    },
  });
  lightboxController = bindThemeAndLightboxEvents();
  bindSearchEvents();
  bindDiagnosticsEvents();
  bindThemeEvents();
  bindShutdownEvents();
  bindPrintEvents();
  bindNavigationEvents();
  initializeMermaid(state.theme);
  void loadBundle();
}

init();
