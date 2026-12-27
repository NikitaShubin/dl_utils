export const SEARCH_HISTORY_KEY = 'docatlas:search-history';
export const MAX_SEARCH_HISTORY = 8;

function normalizeQuery(query) {
  return String(query || '')
    .trim()
    .replace(/\s+/g, ' ');
}

export function parseSearchHistory(raw) {
  if (Array.isArray(raw)) {
    return uniqueQueries(raw).slice(0, MAX_SEARCH_HISTORY);
  }
  if (typeof raw !== 'string' || !raw.trim()) {
    return [];
  }
  try {
    return parseSearchHistory(JSON.parse(raw));
  } catch {
    return [];
  }
}

function uniqueQueries(items) {
  const seen = new Set();
  const result = [];
  for (const item of items) {
    const query = normalizeQuery(item);
    if (!query) {
      continue;
    }
    const key = query.toLowerCase().replace(/ё/g, 'е');
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    result.push(query);
  }
  return result;
}

export function rememberSearch(history, query, limit = MAX_SEARCH_HISTORY) {
  const clean = normalizeQuery(query);
  if (!clean) {
    return [...history];
  }
  const key = clean.toLowerCase().replace(/ё/g, 'е');
  return [
    clean,
    ...history.filter(
      (item) => normalizeQuery(item).toLowerCase().replace(/ё/g, 'е') !== key,
    ),
  ].slice(0, limit);
}

export function removeSearch(history, query) {
  const key = normalizeQuery(query).toLowerCase().replace(/ё/g, 'е');
  return history.filter(
    (item) => normalizeQuery(item).toLowerCase().replace(/ё/g, 'е') !== key,
  );
}

function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export function loadSearchHistory(storage = defaultStorage()) {
  if (!storage) {
    return [];
  }
  try {
    return parseSearchHistory(storage.getItem(SEARCH_HISTORY_KEY));
  } catch {
    return [];
  }
}

export function saveSearchHistory(history, storage = defaultStorage()) {
  if (!storage) {
    return;
  }
  try {
    storage.setItem(SEARCH_HISTORY_KEY, JSON.stringify(history));
  } catch {
    // История необязательна: ошибки хранилища не должны ломать поиск.
  }
}
