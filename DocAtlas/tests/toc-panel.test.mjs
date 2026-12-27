import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEFAULT_TOC_WIDTH,
  MAX_TOC_WIDTH,
  MIN_TOC_WIDTH,
  TOC_COLLAPSED_KEY,
  TOC_WIDTH_KEY,
  clampTocWidth,
  loadTocCollapsed,
  loadTocPreferences,
  parseTocWidth,
  saveTocCollapsed,
  saveTocWidth,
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

test('ширина панели содержания ограничена пределами и округляется', () => {
  assert.equal(clampTocWidth(100), MIN_TOC_WIDTH);
  assert.equal(clampTocWidth(9999), MAX_TOC_WIDTH);
  assert.equal(clampTocWidth(250.6), 251);
  assert.equal(clampTocWidth('abc'), DEFAULT_TOC_WIDTH);
  assert.equal(clampTocWidth(undefined), DEFAULT_TOC_WIDTH);
});

test('разбор сохранённой ширины содержания отклоняет мусор', () => {
  assert.equal(parseTocWidth(null), null);
  assert.equal(parseTocWidth(''), null);
  assert.equal(parseTocWidth('   '), null);
  assert.equal(parseTocWidth('wide'), null);
  assert.equal(parseTocWidth('Infinity'), null);
  assert.equal(parseTocWidth('320'), 320);
  assert.equal(parseTocWidth('10'), MIN_TOC_WIDTH);
});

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

test('настройки ширины и сворачивания содержания читаются и сохраняются', () => {
  const storage = makeStorage();
  assert.deepEqual(loadTocPreferences(storage), {
    width: DEFAULT_TOC_WIDTH,
    collapsed: false,
  });

  saveTocWidth(storage, 360);
  saveTocCollapsed(storage, true);
  assert.equal(storage.getItem(TOC_WIDTH_KEY), '360');
  assert.deepEqual(loadTocPreferences(storage), {
    width: 360,
    collapsed: true,
  });

  saveTocWidth(storage, 9999);
  assert.equal(storage.getItem(TOC_WIDTH_KEY), String(MAX_TOC_WIDTH));

  const broken = {
    getItem() {
      throw new Error('storage disabled');
    },
    setItem() {
      throw new Error('storage disabled');
    },
  };
  assert.deepEqual(loadTocPreferences(broken), {
    width: DEFAULT_TOC_WIDTH,
    collapsed: false,
  });
  assert.doesNotThrow(() => saveTocWidth(broken, 300));
  assert.deepEqual(loadTocPreferences(null), {
    width: DEFAULT_TOC_WIDTH,
    collapsed: false,
  });
});
