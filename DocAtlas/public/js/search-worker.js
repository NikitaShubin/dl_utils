import { createSearchIndex } from './search.js';

self.onmessage = (event) => {
  const payload = event.data;
  if (!payload || payload.type !== 'build') {
    return;
  }
  try {
    const index = createSearchIndex(payload.documents || []);
    self.postMessage({ type: 'index', id: payload.id, index });
  } catch (error) {
    self.postMessage({
      type: 'error',
      id: payload.id,
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
