import assert from 'node:assert/strict';
import test from 'node:test';

import {
  TOC_COLLAPSED_KEY,
  loadTocCollapsed,
  saveTocCollapsed,
} from '../public/js/toc-panel.js';

function makeStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return data.has(key) ? data.get(key) : null;
    },
    setItem(key, value) {
      data.set(key, String(value));
    },
    data,
  };
}

test('состояние панели содержания сохраняется и переживает сбой хранилища', () => {
  const storage = makeStorage();
  assert.equal(loadTocCollapsed(storage), false);

  saveTocCollapsed(storage, true);
  assert.equal(storage.getItem(TOC_COLLAPSED_KEY), '1');
  assert.equal(loadTocCollapsed(storage), true);

  saveTocCollapsed(storage, false);
  assert.equal(storage.getItem(TOC_COLLAPSED_KEY), '0');
  assert.equal(loadTocCollapsed(storage), false);

  const broken = {
    getItem() {
      throw new Error('storage disabled');
    },
    setItem() {
      throw new Error('storage disabled');
    },
  };
  assert.equal(loadTocCollapsed(broken), false);
  assert.doesNotThrow(() => saveTocCollapsed(broken, true));
  assert.equal(loadTocCollapsed(null), false);
});
