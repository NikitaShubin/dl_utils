export const TOC_COLLAPSED_KEY = 'docatlas:toc-collapsed';

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadTocCollapsed(storage = defaultStorage()) {
  if (!storage) {
    return false;
  }
  try {
    return storage.getItem(TOC_COLLAPSED_KEY) === '1';
  } catch {
    // Хранилище может быть недоступно в приватном режиме.
    return false;
  }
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
}) {
  const { panel, toggle, collapse } = elements;
  let collapsed = loadTocCollapsed(storage);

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

  sync();

  return {
    sync,
    setCollapsed,
    isCollapsed: () => collapsed,
    isOpen: () => !collapsed,
  };
}
