import {
  buildDocUrl,
  buildFileUrl,
  resolveContentTarget,
} from './routing.js';
import { createSlugger } from './slugger.js';

const vendor = globalThis.DocAtlasVendor;

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function plainTextFromInlineChildren(children) {
  if (!children) {
    return '';
  }
  let result = '';
  for (const child of children) {
    switch (child.type) {
      case 'text':
      case 'code_inline':
        result += child.content;
        break;
      case 'image':
        result += child.children
          ? plainTextFromInlineChildren(child.children)
          : child.content || '';
        break;
      case 'softbreak':
      case 'hardbreak':
        result += ' ';
        break;
      case 'html_inline':
        result += child.content.replace(/<[^>]*>/g, '');
        break;
      default:
        if (child.children) {
          result += plainTextFromInlineChildren(child.children);
        } else if (
          child.content &&
          child.type !== 'math_inline' &&
          child.type !== 'math_block'
        ) {
          result += child.content;
        }
    }
  }
  return result;
}

function mathPlugin(md, katex) {
  const renderMath = (content, displayMode) => {
    try {
      return katex.renderToString(content, {
        displayMode,
        throwOnError: false,
        strict: 'ignore',
        trust: false,
      });
    } catch {
      return `<code class="math-error">${escapeHtml(content)}</code>`;
    }
  };

  md.block.ruler.before(
    'fence',
    'math_block',
    (state, startLine, endLine, silent) => {
      if (state.sCount[startLine] - state.blkIndent >= 4) {
        return false;
      }
      const start = state.bMarks[startLine] + state.tShift[startLine];
      const max = state.eMarks[startLine];
      const lineText = state.src.slice(start, max);
      if (!lineText.startsWith('$$')) {
        return false;
      }
      if (silent) {
        return true;
      }
      const afterOpen = lineText.slice(2);
      const sameLineClose = afterOpen.indexOf('$$');
      let content = '';
      let closingLine = startLine;
      if (sameLineClose >= 0) {
        content = afterOpen.slice(0, sameLineClose);
      } else {
        const parts = [afterOpen];
        let found = false;
        for (
          closingLine = startLine + 1;
          closingLine < endLine;
          closingLine += 1
        ) {
          const lineStart =
            state.bMarks[closingLine] + state.tShift[closingLine];
          const lineEnd = state.eMarks[closingLine];
          const current = state.src.slice(lineStart, lineEnd);
          const closeIndex = current.indexOf('$$');
          if (closeIndex >= 0) {
            parts.push(current.slice(0, closeIndex));
            found = true;
            break;
          }
          parts.push(current);
        }
        if (!found) {
          return false;
        }
        content = parts.join('\n');
      }
      const token = state.push('math_block', 'math', 0);
      token.block = true;
      token.content = content.trim();
      token.markup = '$$';
      token.map = [startLine, closingLine + 1];
      state.line = closingLine + 1;
      return true;
    },
    { alt: ['paragraph', 'reference', 'blockquote', 'list'] },
  );

  md.renderer.rules.math_block = (tokens, index) =>
    `<div class="math-block">${renderMath(tokens[index].content, true)}</div>\n`;

  md.inline.ruler.before('escape', 'math_inline', (state, silent) => {
    const src = state.src;
    const pos = state.pos;
    const max = state.posMax;
    if (src.charCodeAt(pos) === 0x5c) {
      const next = src[pos + 1];
      if (next !== '(' && next !== '[') {
        return false;
      }
      const closeDelimiter = next === '(' ? '\\)' : '\\]';
      const end = src.indexOf(closeDelimiter, pos + 2);
      if (end < 0 || end + 2 > max) {
        return false;
      }
      const content = src.slice(pos + 2, end);
      if (!content.trim()) {
        return false;
      }
      if (!silent) {
        const token = state.push('math_inline', 'math', 0);
        token.content = content;
        token.markup = next === '(' ? '\\(...\\)' : '\\[...\\]';
        token.meta = { displayMode: next === '[' };
      }
      state.pos = end + 2;
      return true;
    }
    if (src.charCodeAt(pos) !== 0x24) {
      return false;
    }
    const isDouble = src[pos + 1] === '$';
    const marker = isDouble ? '$$' : '$';
    if (isDouble) {
      const after = src[pos + 2];
      if (!after || /\s/.test(after)) {
        return false;
      }
    } else {
      const after = src[pos + 1];
      if (!after || /\s/.test(after)) {
        return false;
      }
    }
    let search = pos + marker.length;
    let close = -1;
    while (search < max) {
      if (src[search] === '\\') {
        search += 2;
        continue;
      }
      if (src[search] === '\n' && src[search + 1] === '\n') {
        break;
      }
      if (src.startsWith(marker, search)) {
        if (
          marker === '$' &&
          src[search + 1] === '$' &&
          !isDouble
        ) {
          search += 1;
          continue;
        }
        const before = src[search - 1];
        if (before && !/\s/.test(before)) {
          close = search;
          break;
        }
      }
      search += 1;
    }
    if (close < 0) {
      return false;
    }
    const content = src.slice(pos + marker.length, close);
    if (!content.trim()) {
      return false;
    }
    if (!silent) {
      const token = state.push('math_inline', 'math', 0);
      token.content = content;
      token.markup = marker;
      token.meta = { displayMode: isDouble };
    }
    state.pos = close + marker.length;
    return true;
  });

  md.renderer.rules.math_inline = (tokens, index) =>
    renderMath(tokens[index].content, Boolean(tokens[index].meta?.displayMode));
}

function createMarkdown() {
  const md = new vendor.MarkdownIt({
    html: true,
    linkify: true,
    typographer: false,
    breaks: false,
    highlight(code, language) {
      if (language && vendor.hljs.getLanguage(language)) {
        try {
          return vendor.hljs.highlight(code, {
            language,
            ignoreIllegals: true,
          }).value;
        } catch {
          return escapeHtml(code);
        }
      }
      return escapeHtml(code);
    },
  });
  md.enable(['table', 'strikethrough']);
  md.use(vendor.footnote);
  md.use(vendor.taskLists, { enabled: false });
  md.use(mathPlugin, vendor.katex);

  md.core.ruler.after('inline', 'docatlas_heading_ids', (state) => {
    state.env.slugger ||= createSlugger();
    const tokens = state.tokens;
    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index];
      if (token.type !== 'heading_open') {
        continue;
      }
      const inline = tokens[index + 1];
      if (!inline || inline.type !== 'inline') {
        continue;
      }
      const text = plainTextFromInlineChildren(inline.children);
      token.attrSet('id', state.env.slugger(text));
    }
  });

  md.core.ruler.after('docatlas_heading_ids', 'docatlas_source_lines', (state) => {
    for (const token of state.tokens) {
      if (!token.map || token.nesting === -1 || !token.block) {
        continue;
      }
      token.attrSet('data-source-line', String(token.map[0] + 1));
      if (token.map[1] > token.map[0]) {
        token.attrSet('data-source-line-end', String(token.map[1]));
      }
    }
  });

  md.renderer.rules.fence = (tokens, index) => {
    const token = tokens[index];
    const info = token.info
      ? md.utils.unescapeAll(token.info).trim()
      : '';
    const language = info.split(/\s+/g)[0].toLowerCase();
    if (language === 'mermaid') {
      return `<div class="mermaid-diagram"><pre class="mermaid">${escapeHtml(
        token.content,
      )}</pre></div>\n`;
    }
    if (language === 'math' || language === 'tex' || language === 'katex') {
      try {
        const rendered = vendor.katex.renderToString(token.content.trim(), {
          displayMode: true,
          throwOnError: false,
          strict: 'ignore',
          trust: false,
        });
        return `<div class="math-block">${rendered}</div>\n`;
      } catch {
        return `<pre><code>${escapeHtml(token.content)}</code></pre>\n`;
      }
    }
    let highlighted;
    if (language && vendor.hljs.getLanguage(language)) {
      try {
        highlighted = vendor.hljs.highlight(token.content, {
          language,
          ignoreIllegals: true,
        }).value;
      } catch {
        highlighted = escapeHtml(token.content);
      }
    } else {
      highlighted = escapeHtml(token.content);
    }
    const languageClass = language
      ? ` language-${escapeHtml(language)}`
      : '';
    const languageAttribute = language
      ? ` data-language="${escapeHtml(language)}"`
      : '';
    return `<pre${languageAttribute}><code class="hljs${languageClass}">${highlighted}</code></pre>\n`;
  };

  return md;
}

let markdownInstance = null;

function getMarkdown() {
  if (!vendor) {
    throw new Error('Браузерный набор DocAtlas не загружен');
  }
  markdownInstance ||= createMarkdown();
  return markdownInstance;
}

const SANITIZE_CONFIG = {
  USE_PROFILES: { html: true, mathMl: true, svg: true },
  ADD_TAGS: [
    'details',
    'summary',
    'math',
    'semantics',
    'annotation',
    'annotation-xml',
    'mrow',
    'mi',
    'mn',
    'mo',
    'ms',
    'mtext',
    'msup',
    'msub',
    'msubsup',
    'mfrac',
    'msqrt',
    'mroot',
    'mtable',
    'mtr',
    'mtd',
    'munder',
    'mover',
    'munderover',
    'mspace',
    'mpadded',
    'mphantom',
    'menclose',
    'merror',
    'mfenced',
    'mmultiscripts',
    'mprescripts',
    'none',
  ],
  ALLOW_DATA_ATTR: true,
  ADD_ATTR: [
    'open',
    'disabled',
    'checked',
    'type',
    'align',
    'valign',
    'aria-hidden',
    'aria-label',
    'xmlns',
    'encoding',
  ],
  FORBID_TAGS: [
    'style',
    'script',
    'iframe',
    'object',
    'embed',
    'form',
    'textarea',
    'select',
    'button',
    'meta',
    'link',
    'base',
  ],
};

export function renderMarkdown(content) {
  const md = getMarkdown();
  const rawHtml = md.render(content, { slugger: createSlugger() });
  return vendor.DOMPurify.sanitize(rawHtml, SANITIZE_CONFIG);
}

export function parseSections(content, docPath) {
  const md = getMarkdown();
  const env = { slugger: createSlugger() };
  const tokens = md.parse(content, env);
  const lines = String(content).split(/\r?\n/);
  const headings = [];
  for (let index = 0; index < tokens.length; index += 1) {
    const token = tokens[index];
    if (token.type !== 'heading_open' || token.level !== 0) {
      continue;
    }
    const inline = tokens[index + 1];
    if (!inline || inline.type !== 'inline') {
      continue;
    }
    const lineIndex = token.map ? token.map[0] : 0;
    const level = Number(token.tag.slice(1));
    const title = inline.content;
    const plainTitle = plainTextFromInlineChildren(inline.children);
    const anchor = token.attrGet('id') || env.slugger(plainTitle);
    headings.push({
      lineIndex,
      level,
      title,
      plainTitle,
      anchor,
    });
  }
  if (headings.length === 0) {
    const text = lines.join('\n').trim();
    if (!text) {
      return [];
    }
    const baseName = docPath.split('/').pop().replace(/\.md$/i, '');
    return [
      {
        path: docPath,
        title: baseName,
        plainTitle: baseName,
        level: 1,
        headingPath: [baseName],
        line: 1,
        anchor: 'введение',
        identifier: `${docPath}#введение`,
        text,
      },
    ];
  }
  const sections = [];
  const headingStack = new Map();
  for (let position = 0; position < headings.length; position += 1) {
    const heading = headings[position];
    const endLine =
      position + 1 < headings.length
        ? headings[position + 1].lineIndex
        : lines.length;
    headingStack.set(heading.level, heading.title);
    for (const key of [...headingStack.keys()]) {
      if (key > heading.level) {
        headingStack.delete(key);
      }
    }
    const headingPath = [...headingStack.keys()]
      .sort((left, right) => left - right)
      .map((key) => headingStack.get(key));
    const text = lines
      .slice(heading.lineIndex, endLine)
      .join('\n')
      .trim();
    sections.push({
      path: docPath,
      title: heading.title,
      plainTitle: heading.plainTitle,
      level: heading.level,
      headingPath,
      line: heading.lineIndex + 1,
      anchor: heading.anchor,
      identifier: `${docPath}#${heading.anchor}`,
      text,
    });
  }
  return sections;
}

let mermaidTheme = null;
let mermaidInitialized = false;

export function initializeMermaid(theme = 'light') {
  if (!vendor) {
    return;
  }
  const resolvedTheme = theme === 'dark' ? 'dark' : 'default';
  if (mermaidInitialized && mermaidTheme === resolvedTheme) {
    return;
  }
  vendor.mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: resolvedTheme,
  });
  mermaidTheme = resolvedTheme;
  mermaidInitialized = true;
}

let mermaidQueue = Promise.resolve();
const MERMAID_MIN_ZOOM = 0.5;
const MERMAID_MAX_ZOOM = 4;
const MERMAID_ZOOM_STEP = 1.25;

export function setMermaidZoom(wrapper, zoom) {
  if (!wrapper) {
    return;
  }
  const numeric = Number(zoom);
  const value = Math.min(
    MERMAID_MAX_ZOOM,
    Math.max(MERMAID_MIN_ZOOM, Number.isFinite(numeric) ? numeric : 1),
  );
  wrapper.dataset.zoom = String(value);
  const svg = wrapper.querySelector('.mermaid-stage svg');
  if (svg) {
    svg.style.maxWidth = 'none';
    svg.style.width = `${Math.round(value * 100)}%`;
    svg.style.height = 'auto';
  }
  const reset = wrapper.querySelector('[data-mermaid-action="zoom-reset"]');
  if (reset) {
    reset.textContent = `${Math.round(value * 100)}%`;
  }
}

export function setMermaidFullscreen(wrapper, active) {
  if (!wrapper) {
    return;
  }
  const openWrappers = document.querySelectorAll('.mermaid-diagram.is-fullscreen');
  for (const openWrapper of openWrappers) {
    if (openWrapper !== wrapper) {
      setMermaidFullscreen(openWrapper, false);
    }
  }
  wrapper.classList.toggle('is-fullscreen', Boolean(active));
  const button = wrapper.querySelector('[data-mermaid-action="fullscreen"]');
  if (button) {
    button.setAttribute('aria-pressed', active ? 'true' : 'false');
    button.setAttribute('aria-label', active
      ? 'Выйти из полноэкранного режима'
      : 'Открыть диаграмму во весь экран');
    button.title = active
      ? 'Выйти из полноэкранного режима'
      : 'Открыть диаграмму во весь экран';
    button.textContent = active ? '✕' : '⛶';
  }
  if (active) {
    document.body.classList.add('has-fullscreen-diagram');
  } else if (!document.querySelector('.mermaid-diagram.is-fullscreen')) {
    document.body.classList.remove('has-fullscreen-diagram');
  }
}

function createMermaidToolbar(wrapper) {
  const toolbar = document.createElement('div');
  toolbar.className = 'mermaid-toolbar';
  toolbar.setAttribute('role', 'group');
  toolbar.setAttribute('aria-label', 'Управление диаграммой');
  const buttons = [
    ['zoom-out', '−', 'Уменьшить диаграмму'],
    ['zoom-reset', '100%', 'Сбросить масштаб диаграммы'],
    ['zoom-in', '+', 'Увеличить диаграмму'],
    ['fullscreen', '⛶', 'Открыть диаграмму во весь экран'],
  ];
  for (const [action, label, ariaLabel] of buttons) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'mermaid-tool';
    button.dataset.mermaidAction = action;
    button.textContent = label;
    button.setAttribute('aria-label', ariaLabel);
    button.title = ariaLabel;
    if (action === 'fullscreen') {
      button.setAttribute('aria-pressed', 'false');
    }
    toolbar.append(button);
  }
  toolbar.addEventListener('click', (event) => {
    const button = event.target.closest('[data-mermaid-action]');
    if (!button) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const action = button.dataset.mermaidAction;
    const current = Number(wrapper.dataset.zoom || '1') || 1;
    if (action === 'zoom-in') {
      setMermaidZoom(wrapper, current * MERMAID_ZOOM_STEP);
    } else if (action === 'zoom-out') {
      setMermaidZoom(wrapper, current / MERMAID_ZOOM_STEP);
    } else if (action === 'zoom-reset') {
      setMermaidZoom(wrapper, 1);
    } else if (action === 'fullscreen') {
      setMermaidFullscreen(
        wrapper,
        !wrapper.classList.contains('is-fullscreen'),
      );
    }
  });
  return toolbar;
}

function showMermaidError(wrapper, source) {
  wrapper.classList.add('mermaid-error');
  wrapper.innerHTML = `<div class="diagram-error"><p>Не удалось построить диаграмму Mermaid.</p><pre>${escapeHtml(
    source.trim(),
  )}</pre></div>`;
}

async function renderMermaidNodes(container, theme = 'light') {
  const nodes = [...container.querySelectorAll('pre.mermaid, .mermaid')].filter(
    (node) => !node.dataset.docatlasMermaidDone && node.isConnected,
  );
  if (nodes.length === 0) {
    return;
  }
  initializeMermaid(theme);
  let index = 0;
  for (const node of nodes) {
    node.dataset.docatlasMermaidDone = '1';
    index += 1;
    const source = node.textContent || '';
    const wrapper = node.closest('.mermaid-diagram') || node;
    wrapper.dataset.mermaidSource = source;
    try {
      const id = `docatlas-mermaid-${Date.now()}-${index}-${Math.random()
        .toString(36)
        .slice(2, 7)}`;
      const result = await vendor.mermaid.render(id, source);
      wrapper.classList.remove('mermaid-error');
      wrapper.innerHTML = '';
      const stage = document.createElement('div');
      stage.className = 'mermaid-stage';
      if (typeof result === 'string') {
        stage.innerHTML = result;
      } else {
        stage.innerHTML = result.svg || '';
        if (typeof result.bindFunctions === 'function') {
          result.bindFunctions(stage);
        }
      }
      wrapper.append(createMermaidToolbar(wrapper), stage);
      wrapper.classList.add('mermaid-rendered');
      setMermaidZoom(wrapper, 1);
    } catch (error) {
      showMermaidError(wrapper, source);
      console.warn('DocAtlas: ошибка Mermaid', error);
    }
  }
}

export function renderMermaidDiagrams(container, theme = 'light') {
  if (!vendor) {
    return Promise.resolve();
  }
  initializeMermaid(theme);
  const task = mermaidQueue.then(() => renderMermaidNodes(container, theme));
  mermaidQueue = task.catch(() => {});
  return task;
}

export function resetMermaidDiagrams(container, theme = 'light') {
  if (!vendor) {
    return Promise.resolve();
  }
  const wrappers = [
    ...container.querySelectorAll('.mermaid-diagram[data-mermaid-source]'),
  ];
  for (const wrapper of wrappers) {
    wrapper.classList.remove(
      'mermaid-rendered',
      'mermaid-error',
      'is-fullscreen',
    );
    wrapper.removeAttribute('data-zoom');
    wrapper.innerHTML = `<pre class="mermaid">${escapeHtml(
      wrapper.dataset.mermaidSource || '',
    )}</pre>`;
  }
  if (document.body.classList.contains('has-fullscreen-diagram')) {
    document.body.classList.remove('has-fullscreen-diagram');
  }
  return renderMermaidDiagrams(container, theme);
}

if (typeof document !== 'undefined') {
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') {
      return;
    }
    const fullscreen = document.querySelector('.mermaid-diagram.is-fullscreen');
    if (fullscreen) {
      event.preventDefault();
      setMermaidFullscreen(fullscreen, false);
    }
  });
}

export function rewriteDocumentUrls(container, docPath) {
  container.querySelectorAll('a[href]').forEach((anchor) => {
    const href = anchor.getAttribute('href');
    if (!href) {
      return;
    }
    const resolved = resolveContentTarget(docPath, href);
    if (!resolved) {
      return;
    }
    if (resolved.kind === 'external') {
      anchor.setAttribute('target', '_blank');
      anchor.setAttribute('rel', 'noopener noreferrer');
      return;
    }
    if (resolved.kind === 'anchor') {
      return;
    }
    if (resolved.kind === 'document') {
      anchor.setAttribute('href', buildDocUrl(resolved.path, resolved.anchor));
      anchor.removeAttribute('target');
      anchor.dataset.docatlasDocument = resolved.path;
      return;
    }
    if (resolved.kind === 'file') {
      anchor.setAttribute(
        'href',
        buildFileUrl(resolved.path, resolved.anchor),
      );
      anchor.setAttribute('target', '_blank');
      anchor.setAttribute('rel', 'noopener noreferrer');
    }
  });

  const rewriteResource = (element, attribute) => {
    const raw = element.getAttribute(attribute);
    if (!raw) {
      return;
    }
    if (
      /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(raw) ||
      raw.startsWith('//') ||
      raw.startsWith('#')
    ) {
      return;
    }
    const resolved = resolveContentTarget(docPath, raw);
    if (!resolved || (resolved.kind !== 'file' && resolved.kind !== 'document')) {
      return;
    }
    element.setAttribute(attribute, buildFileUrl(resolved.path));
  };
  container
    .querySelectorAll('img[src], source[src], video[poster]')
    .forEach((element) => {
      rewriteResource(
        element,
        element.tagName.toLowerCase() === 'video' ? 'poster' : 'src',
      );
    });
  container.querySelectorAll('img').forEach((image) => {
    image.setAttribute('loading', 'lazy');
    image.setAttribute('decoding', 'async');
  });
}
