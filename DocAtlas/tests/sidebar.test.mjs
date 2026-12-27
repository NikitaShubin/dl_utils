import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEFAULT_SIDEBAR_WIDTH,
  MAX_SIDEBAR_WIDTH,
  MIN_SIDEBAR_WIDTH,
  SIDEBAR_COLLAPSED_KEY,
  SIDEBAR_WIDTH_KEY,
  clampSidebarWidth,
  loadSidebarPreferences,
  parseSidebarWidth,
  saveSidebarCollapsed,
  saveSidebarWidth,
} from '../public/js/sidebar.js';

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

test('ширина панели ограничена пределами и округляется', () => {
  assert.equal(clampSidebarWidth(100), MIN_SIDEBAR_WIDTH);
  assert.equal(clampSidebarWidth(9999), MAX_SIDEBAR_WIDTH);
  assert.equal(clampSidebarWidth(318.6), 319);
  assert.equal(clampSidebarWidth('abc'), DEFAULT_SIDEBAR_WIDTH);
  assert.equal(clampSidebarWidth(undefined), DEFAULT_SIDEBAR_WIDTH);
});

test('разбор сохранённой ширины отклоняет мусор и пустые значения', () => {
  assert.equal(parseSidebarWidth(null), null);
  assert.equal(parseSidebarWidth(''), null);
  assert.equal(parseSidebarWidth('   '), null);
  assert.equal(parseSidebarWidth('wide'), null);
  assert.equal(parseSidebarWidth('Infinity'), null);
  assert.equal(parseSidebarWidth('350'), 350);
  assert.equal(parseSidebarWidth('10'), MIN_SIDEBAR_WIDTH);
});

test('настройки панели читаются, сохраняются и переживают сбой хранилища', () => {
  const storage = makeStorage();
  assert.deepEqual(loadSidebarPreferences(storage), {
    width: DEFAULT_SIDEBAR_WIDTH,
    collapsed: false,
  });

  saveSidebarWidth(storage, 420);
  saveSidebarCollapsed(storage, true);
  assert.equal(storage.getItem(SIDEBAR_WIDTH_KEY), '420');
  assert.equal(storage.getItem(SIDEBAR_COLLAPSED_KEY), '1');
  assert.deepEqual(loadSidebarPreferences(storage), {
    width: 420,
    collapsed: true,
  });

  saveSidebarCollapsed(storage, false);
  assert.equal(storage.getItem(SIDEBAR_COLLAPSED_KEY), '0');
  assert.equal(loadSidebarPreferences(storage).collapsed, false);

  const broken = {
    getItem() {
      throw new Error('storage disabled');
    },
    setItem() {
      throw new Error('storage disabled');
    },
  };
  assert.deepEqual(loadSidebarPreferences(broken), {
    width: DEFAULT_SIDEBAR_WIDTH,
    collapsed: false,
  });
  assert.doesNotThrow(() => saveSidebarWidth(broken, 400));
  assert.doesNotThrow(() => saveSidebarCollapsed(broken, true));
  assert.deepEqual(loadSidebarPreferences(null), {
    width: DEFAULT_SIDEBAR_WIDTH,
    collapsed: false,
  });
});
