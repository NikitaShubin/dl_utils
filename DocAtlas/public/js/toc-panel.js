export const TOC_WIDTH_KEY = 'docatlas:toc-width';
export const TOC_COLLAPSED_KEY = 'docatlas:toc-collapsed';
export const DEFAULT_TOC_WIDTH = 216;
export const MIN_TOC_WIDTH = 200;
export const MAX_TOC_WIDTH = 480;
export const TOC_KEYBOARD_STEP = 16;

export function clampTocWidth(
  width,
  min = MIN_TOC_WIDTH,
  max = MAX_TOC_WIDTH,
) {
  const numeric = Number(width);
  if (!Number.isFinite(numeric)) {
    return DEFAULT_TOC_WIDTH;
  }
  const lower = Math.min(min, max);
  const upper = Math.max(min, max);
  return Math.min(upper, Math.max(lower, Math.round(numeric)));
}

export function parseTocWidth(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  const text = String(raw).trim();
  if (!text) {
    return null;
  }
  const numeric = Number(text);
  if (!Number.isFinite(numeric)) {
    return null;
  }
  return clampTocWidth(numeric);
}

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadTocPreferences(storage = defaultStorage()) {
  let width = DEFAULT_TOC_WIDTH;
  let collapsed = false;
  if (!storage) {
    return { width, collapsed };
  }
  try {
    const savedWidth = parseTocWidth(storage.getItem(TOC_WIDTH_KEY));
    if (savedWidth !== null) {
      width = savedWidth;
    }
    collapsed = storage.getItem(TOC_COLLAPSED_KEY) === '1';
  } catch {
    // Хранилище может быть недоступно в приватном режиме.
  }
  return { width, collapsed };
}

export function saveTocWidth(storage, width) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(TOC_WIDTH_KEY, String(clampTocWidth(width)));
  } catch {
    // Ошибка хранилища не должна мешать чтению.
  }
}

export function loadTocCollapsed(storage = defaultStorage()) {
  return loadTocPreferences(storage).collapsed;
}

export function saveTocCollapsed(storage, collapsed) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(TOC_COLLAPSED_KEY, collapsed ? '1' : '0');
  } catch {
    // Ошибка хранилища не должна мешать чтению.
  }
}

export function createTocPanelController({
  elements,
  storage = defaultStorage(),
  root = document.documentElement,
}) {
  const {
    panel,
    toggle,
    collapse,
    resizer,
  } = elements;
  const preferences = loadTocPreferences(storage);
  let width = preferences.width;
  let collapsed = preferences.collapsed;
  let drag = null;

  function applyWidth(next, { persist = false } = {}) {
    width = clampTocWidth(next);
    root.style.setProperty('--toc-w', `${width}px`);
    if (resizer) {
      resizer.setAttribute('aria-valuemin', String(MIN_TOC_WIDTH));
      resizer.setAttribute('aria-valuemax', String(MAX_TOC_WIDTH));
      resizer.setAttribute('aria-valuenow', String(width));
      resizer.setAttribute('aria-valuetext', `${width} пикселей`);
    }
    if (persist) {
      saveTocWidth(storage, width);
    }
  }

  function sync() {
    document.body.classList.toggle('toc-collapsed', collapsed);
    panel.toggleAttribute('inert', collapsed);
    panel.setAttribute('aria-hidden', String(collapsed));
    toggle.setAttribute('aria-expanded', String(!collapsed));
    const label = collapsed
      ? 'Показать содержание'
      : 'Скрыть содержание';
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
  }

  function setCollapsed(next) {
    const hadFocus = panel.contains(document.activeElement);
    collapsed = Boolean(next);
    saveTocCollapsed(storage, collapsed);
    sync();
    if (collapsed && hadFocus) {
      toggle.focus();
    }
  }

  toggle.addEventListener('click', () => {
    setCollapsed(!collapsed);
  });

  collapse.addEventListener('click', () => {
    setCollapsed(true);
  });

  if (resizer) {
    resizer.addEventListener('pointerdown', (event) => {
      if (event.pointerType === 'mouse' && event.button !== 0) {
        return;
      }
      event.preventDefault();
      drag = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startWidth: width,
      };
      resizer.setPointerCapture?.(event.pointerId);
      document.body.classList.add('toc-resizing');
    });

    resizer.addEventListener('pointermove', (event) => {
      if (!drag || event.pointerId !== drag.pointerId) {
        return;
      }
      const next = drag.startWidth - (event.clientX - drag.startX);
      applyWidth(next);
    });

    function finishResize(event) {
      if (!drag || (event && event.pointerId !== drag.pointerId)) {
        return;
      }
      const pointerId = drag.pointerId;
      drag = null;
      document.body.classList.remove('toc-resizing');
      if (resizer.hasPointerCapture?.(pointerId)) {
        resizer.releasePointerCapture(pointerId);
      }
      saveTocWidth(storage, width);
    }

    resizer.addEventListener('pointerup', finishResize);
    resizer.addEventListener('pointercancel', finishResize);
    resizer.addEventListener('lostpointercapture', finishResize);

    resizer.addEventListener('keydown', (event) => {
      const step = event.shiftKey
        ? TOC_KEYBOARD_STEP * 3
        : TOC_KEYBOARD_STEP;
      let next = null;
      if (event.key === 'ArrowLeft') {
        next = width + step;
      } else if (event.key === 'ArrowRight') {
        next = width - step;
      } else if (event.key === 'Home') {
        next = MIN_TOC_WIDTH;
      } else if (event.key === 'End') {
        next = MAX_TOC_WIDTH;
      }
      if (next === null) {
        return;
      }
      event.preventDefault();
      applyWidth(next, { persist: true });
    });

    resizer.addEventListener('dblclick', (event) => {
      event.preventDefault();
      applyWidth(DEFAULT_TOC_WIDTH, { persist: true });
    });
  }

  applyWidth(width);
  sync();

  return {
    sync,
    setCollapsed,
    getWidth: () => width,
    isCollapsed: () => collapsed,
    isOpen: () => !collapsed,
  };
}
