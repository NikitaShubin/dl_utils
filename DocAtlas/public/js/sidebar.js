export const SIDEBAR_WIDTH_KEY = 'docatlas:sidebar-width';
export const SIDEBAR_COLLAPSED_KEY = 'docatlas:sidebar-collapsed';
export const DEFAULT_SIDEBAR_WIDTH = 292;
export const MIN_SIDEBAR_WIDTH = 220;
export const MAX_SIDEBAR_WIDTH = 520;
export const SIDEBAR_KEYBOARD_STEP = 16;

export function clampSidebarWidth(
  width,
  min = MIN_SIDEBAR_WIDTH,
  max = MAX_SIDEBAR_WIDTH,
) {
  const numeric = Number(width);
  if (!Number.isFinite(numeric)) {
    return DEFAULT_SIDEBAR_WIDTH;
  }
  const lower = Math.min(min, max);
  const upper = Math.max(min, max);
  return Math.min(upper, Math.max(lower, Math.round(numeric)));
}

export function parseSidebarWidth(raw) {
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
  return clampSidebarWidth(numeric);
}

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadSidebarPreferences(storage = defaultStorage()) {
  let width = DEFAULT_SIDEBAR_WIDTH;
  let collapsed = false;
  if (!storage) {
    return { width, collapsed };
  }
  try {
    const savedWidth = parseSidebarWidth(
      storage.getItem(SIDEBAR_WIDTH_KEY),
    );
    if (savedWidth !== null) {
      width = savedWidth;
    }
    collapsed = storage.getItem(SIDEBAR_COLLAPSED_KEY) === '1';
  } catch {
    // Хранилище может быть недоступно в приватном режиме.
  }
  return { width, collapsed };
}

export function saveSidebarWidth(storage, width) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(
      SIDEBAR_WIDTH_KEY,
      String(clampSidebarWidth(width)),
    );
  } catch {
    // Игнорируем ошибки записи: панель продолжает работать без сохранения.
  }
}

export function saveSidebarCollapsed(storage, collapsed) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(SIDEBAR_COLLAPSED_KEY, collapsed ? '1' : '0');
  } catch {
    // Игнорируем ошибки записи: панель продолжает работать без сохранения.
  }
}

export function createSidebarController({
  elements,
  storage = defaultStorage(),
  mediaQuery = window.matchMedia('(max-width: 980px)'),
  root = document.documentElement,
}) {
  const {
    sidebar,
    menuToggle,
    sidebarCollapse,
    sidebarResizer,
    sidebarBackdrop,
  } = elements;
  const preferences = loadSidebarPreferences(storage);
  let width = preferences.width;
  let collapsed = preferences.collapsed;
  let drag = null;

  function isMobile() {
    return mediaQuery.matches;
  }

  function isSidebarOpen() {
    return isMobile()
      ? document.body.classList.contains('sidebar-open')
      : !collapsed;
  }

  function syncSidebarState() {
    const visible = isSidebarOpen();
    document.body.classList.toggle('sidebar-collapsed', collapsed);
    sidebar.classList.toggle(
      'is-open',
      isMobile() && document.body.classList.contains('sidebar-open'),
    );
    sidebar.toggleAttribute('inert', !visible);
    sidebar.setAttribute('aria-hidden', String(!visible));
    menuToggle.setAttribute('aria-expanded', String(visible));
    const label = visible
      ? 'Скрыть панель документов'
      : 'Показать панель документов';
    menuToggle.setAttribute('aria-label', label);
    menuToggle.title = label;
  }

  function applyWidth(next, { persist = false } = {}) {
    width = clampSidebarWidth(next);
    root.style.setProperty('--sidebar-w', `${width}px`);
    sidebarResizer.setAttribute('aria-valuemin', String(MIN_SIDEBAR_WIDTH));
    sidebarResizer.setAttribute('aria-valuemax', String(MAX_SIDEBAR_WIDTH));
    sidebarResizer.setAttribute('aria-valuenow', String(width));
    sidebarResizer.setAttribute('aria-valuetext', `${width} пикселей`);
    if (persist) {
      saveSidebarWidth(storage, width);
    }
  }

  function closeMobile({ restoreFocus = false } = {}) {
    document.body.classList.remove('sidebar-open');
    sidebar.classList.remove('is-open');
    syncSidebarState();
    if (restoreFocus) {
      menuToggle.focus();
    }
  }

  function openMobile() {
    document.body.classList.add('sidebar-open');
    sidebar.classList.add('is-open');
    syncSidebarState();
  }

  function setCollapsed(next) {
    const hadFocus = sidebar.contains(document.activeElement);
    collapsed = Boolean(next);
    saveSidebarCollapsed(storage, collapsed);
    syncSidebarState();
    if (collapsed && hadFocus) {
      menuToggle.focus();
    }
  }

  menuToggle.addEventListener('click', () => {
    if (isMobile()) {
      if (document.body.classList.contains('sidebar-open')) {
        closeMobile({ restoreFocus: true });
      } else {
        openMobile();
      }
      return;
    }
    setCollapsed(!collapsed);
  });

  sidebarCollapse.addEventListener('click', () => {
    setCollapsed(true);
  });

  sidebarBackdrop.addEventListener('click', () => {
    closeMobile({ restoreFocus: true });
  });

  document.addEventListener('keydown', (event) => {
    if (
      event.key === 'Escape' &&
      isMobile() &&
      document.body.classList.contains('sidebar-open')
    ) {
      closeMobile({ restoreFocus: true });
    }
  });

  function handleMediaChange() {
    document.body.classList.remove('sidebar-open');
    sidebar.classList.remove('is-open');
    syncSidebarState();
  }

  if (typeof mediaQuery.addEventListener === 'function') {
    mediaQuery.addEventListener('change', handleMediaChange);
  } else if (typeof mediaQuery.addListener === 'function') {
    mediaQuery.addListener(handleMediaChange);
  }

  sidebarResizer.addEventListener('pointerdown', (event) => {
    if (isMobile()) {
      return;
    }
    if (event.pointerType === 'mouse' && event.button !== 0) {
      return;
    }
    event.preventDefault();
    drag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startWidth: width,
    };
    sidebarResizer.setPointerCapture?.(event.pointerId);
    document.body.classList.add('sidebar-resizing');
  });

  sidebarResizer.addEventListener('pointermove', (event) => {
    if (!drag || event.pointerId !== drag.pointerId) {
      return;
    }
    const next = drag.startWidth + (event.clientX - drag.startX);
    applyWidth(next);
  });

  function finishResize(event) {
    if (!drag || (event && event.pointerId !== drag.pointerId)) {
      return;
    }
    const pointerId = drag.pointerId;
    drag = null;
    document.body.classList.remove('sidebar-resizing');
    if (sidebarResizer.hasPointerCapture?.(pointerId)) {
      sidebarResizer.releasePointerCapture(pointerId);
    }
    saveSidebarWidth(storage, width);
  }

  sidebarResizer.addEventListener('pointerup', finishResize);
  sidebarResizer.addEventListener('pointercancel', finishResize);
  sidebarResizer.addEventListener('lostpointercapture', finishResize);

  sidebarResizer.addEventListener('keydown', (event) => {
    const step = event.shiftKey
      ? SIDEBAR_KEYBOARD_STEP * 3
      : SIDEBAR_KEYBOARD_STEP;
    let next = null;
    if (event.key === 'ArrowLeft') {
      next = width - step;
    } else if (event.key === 'ArrowRight') {
      next = width + step;
    } else if (event.key === 'Home') {
      next = MIN_SIDEBAR_WIDTH;
    } else if (event.key === 'End') {
      next = MAX_SIDEBAR_WIDTH;
    }
    if (next === null) {
      return;
    }
    event.preventDefault();
    applyWidth(next, { persist: true });
  });

  sidebarResizer.addEventListener('dblclick', (event) => {
    event.preventDefault();
    applyWidth(DEFAULT_SIDEBAR_WIDTH, { persist: true });
  });

  applyWidth(width);
  syncSidebarState();

  return {
    closeMobile,
    sync: syncSidebarState,
    getWidth: () => width,
    isCollapsed: () => collapsed,
    isOpen: isSidebarOpen,
  };
}
