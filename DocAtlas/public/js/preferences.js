export const THEME_KEY = 'docatlas:theme';
export const CONTENT_WIDTH_KEY = 'docatlas:content-width';
export const SCROLL_POSITIONS_KEY = 'docatlas:scroll-positions';
export const MAX_SCROLL_POSITIONS = 250;

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function parseTheme(raw) {
  const value = String(raw ?? '').trim().toLowerCase();
  return value === 'dark' ? 'dark' : 'light';
}

export function loadTheme(storage = defaultStorage()) {
  if (!storage) {
    return 'light';
  }
  try {
    const stored = storage.getItem(THEME_KEY);
    if (stored === 'dark' || stored === 'light') {
      return stored;
    }
  } catch {
    // Настройка темы необязательна.
  }
  return 'light';
}

export function saveTheme(theme, storage = defaultStorage()) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(THEME_KEY, parseTheme(theme));
  } catch {
    // Ошибка хранилища не должна мешать чтению.
  }
}

export function nextTheme(theme) {
  return parseTheme(theme) === 'dark' ? 'light' : 'dark';
}

export const CONTENT_WIDTHS = ['normal', 'wide', 'full'];

export function parseContentWidth(raw) {
  const value = String(raw ?? '').trim().toLowerCase();
  return CONTENT_WIDTHS.includes(value) ? value : 'normal';
}

export function nextContentWidth(width) {
  const current = parseContentWidth(width);
  const index = CONTENT_WIDTHS.indexOf(current);
  return CONTENT_WIDTHS[(index + 1) % CONTENT_WIDTHS.length];
}

export function loadContentWidth(storage = defaultStorage()) {
  if (!storage) {
    return 'normal';
  }
  try {
    const stored = storage.getItem(CONTENT_WIDTH_KEY);
    if (CONTENT_WIDTHS.includes(stored)) {
      return stored;
    }
  } catch {
    // Ширина колонки необязательна.
  }
  return 'normal';
}

export function saveContentWidth(width, storage = defaultStorage()) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(CONTENT_WIDTH_KEY, parseContentWidth(width));
  } catch {
    // Ошибка хранилища не должна мешать чтению.
  }
}

export function parseScrollPositions(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    return sanitizeScrollPositions(raw);
  }
  if (typeof raw !== 'string' || !raw.trim()) {
    return {};
  }
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {};
    }
    return sanitizeScrollPositions(parsed);
  } catch {
    return {};
  }
}

function sanitizeScrollPositions(source) {
  const result = {};
  for (const [key, value] of Object.entries(source)) {
    const path = String(key || '').trim();
    const position = Number(value);
    if (!path || !Number.isFinite(position) || position < 0) {
      continue;
    }
    result[path] = Math.round(position);
  }
  return result;
}

export function loadScrollPositions(storage = defaultStorage()) {
  if (!storage) {
    return {};
  }
  try {
    return parseScrollPositions(storage.getItem(SCROLL_POSITIONS_KEY));
  } catch {
    return {};
  }
}

export function rememberScrollPosition(positions, docPath, scrollY) {
  if (!docPath) {
    return positions;
  }
  const y = Number(scrollY);
  if (!Number.isFinite(y) || y < 0) {
    return positions;
  }
  const next = { ...positions, [docPath]: Math.round(y) };
  const keys = Object.keys(next);
  if (keys.length > MAX_SCROLL_POSITIONS) {
    keys
      .sort((left, right) => next[left] - next[right])
      .slice(0, keys.length - MAX_SCROLL_POSITIONS)
      .forEach((key) => {
        delete next[key];
      });
  }
  return next;
}

export function saveScrollPositions(positions, storage = defaultStorage()) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(SCROLL_POSITIONS_KEY, JSON.stringify(positions));
  } catch {
    // Позиции прокрутки необязательны.
  }
}
