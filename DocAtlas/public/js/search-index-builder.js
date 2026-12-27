import { createSearchIndex } from './search.js';

export const SEARCH_WORKER_DOCUMENT_THRESHOLD = 30;
export const SEARCH_WORKER_CHARACTER_THRESHOLD = 180000;
export const SEARCH_WORKER_TIMEOUT_MS = 12000;

export function shouldUseSearchWorker(documents) {
  const list = Array.isArray(documents) ? documents : [];
  if (list.length >= SEARCH_WORKER_DOCUMENT_THRESHOLD) {
    return true;
  }
  let characters = 0;
  for (const document of list) {
    const sections = document?.sections || [];
    for (const section of sections) {
      characters += String(section?.text || '').length;
      if (characters >= SEARCH_WORKER_CHARACTER_THRESHOLD) {
        return true;
      }
    }
  }
  return false;
}

export function buildSearchIndexSync(documents) {
  return createSearchIndex(Array.isArray(documents) ? documents : []);
}

export async function buildSearchIndex(documents, options = {}) {
  const list = Array.isArray(documents) ? documents : [];
  const WorkerImpl = options.WorkerImpl ?? globalThis.Worker;
  const useWorker =
    typeof WorkerImpl === 'function' &&
    (options.forceWorker || shouldUseSearchWorker(list));
  if (!useWorker) {
    return buildSearchIndexSync(list);
  }
  const workerUrl = options.workerUrl || '/assets/js/search-worker.js';
  const timeoutMs = options.timeoutMs ?? SEARCH_WORKER_TIMEOUT_MS;
  return new Promise((resolve) => {
    let worker;
    let settled = false;
    let timer = null;
    const finish = (index) => {
      if (settled) {
        return;
      }
      settled = true;
      if (timer) {
        clearTimeout(timer);
      }
      try {
        worker?.terminate();
      } catch {
        // Воркер уже завершён.
      }
      resolve(index);
    };
    const fallback = () => finish(buildSearchIndexSync(list));
    try {
      worker = new WorkerImpl(workerUrl, { type: 'module' });
    } catch {
      fallback();
      return;
    }
    worker.onmessage = (event) => {
      const payload = event?.data;
      if (payload?.type === 'index' && payload.index) {
        finish(payload.index);
        return;
      }
      if (payload?.type === 'error') {
        fallback();
      }
    };
    worker.onerror = fallback;
    worker.onmessageerror = fallback;
    timer = setTimeout(fallback, timeoutMs);
    try {
      worker.postMessage({ type: 'build', id: 1, documents: list });
    } catch {
      fallback();
    }
  });
}
