import assert from 'node:assert/strict';
import test from 'node:test';

import {
  CONTENT_WIDTH_KEY,
  MAX_SCROLL_POSITIONS,
  SCROLL_POSITIONS_KEY,
  THEME_KEY,
  loadContentWidth,
  loadScrollPositions,
  loadTheme,
  nextContentWidth,
  nextTheme,
  parseContentWidth,
  parseScrollPositions,
  parseTheme,
  rememberScrollPosition,
  saveContentWidth,
  saveScrollPositions,
  saveTheme,
} from '../public/js/preferences.js';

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

test('тема читается, сохраняется и отклоняет неизвестные значения', () => {
  assert.equal(parseTheme('dark'), 'dark');
  assert.equal(parseTheme(' DARK '), 'dark');
  assert.equal(parseTheme('light'), 'light');
  assert.equal(parseTheme(' LIGHT '), 'light');
  assert.equal(parseTheme('auto'), 'dark');
  assert.equal(parseTheme(null), 'dark');

  const storage = makeStorage();
  assert.equal(loadTheme(storage), 'dark');
  saveTheme('light', storage);
  assert.equal(storage.getItem(THEME_KEY), 'light');
  assert.equal(loadTheme(storage), 'light');
  saveTheme('invalid', storage);
  assert.equal(storage.getItem(THEME_KEY), 'dark');
  assert.equal(loadTheme(null), 'dark');
});

test('ширина колонки читается, сохраняется и отклоняет неизвестные значения', () => {
  assert.equal(parseContentWidth('wide'), 'wide');
  assert.equal(parseContentWidth(' WIDE '), 'wide');
  assert.equal(parseContentWidth('full'), 'full');
  assert.equal(parseContentWidth(' FULL '), 'full');
  assert.equal(parseContentWidth('normal'), 'normal');
  assert.equal(parseContentWidth('narrow'), 'normal');
  assert.equal(parseContentWidth(null), 'normal');

  const storage = makeStorage();
  assert.equal(loadContentWidth(storage), 'normal');
  saveContentWidth('wide', storage);
  assert.equal(storage.getItem(CONTENT_WIDTH_KEY), 'wide');
  assert.equal(loadContentWidth(storage), 'wide');
  saveContentWidth('full', storage);
  assert.equal(storage.getItem(CONTENT_WIDTH_KEY), 'full');
  assert.equal(loadContentWidth(storage), 'full');
  saveContentWidth('invalid', storage);
  assert.equal(storage.getItem(CONTENT_WIDTH_KEY), 'normal');
  assert.equal(loadContentWidth(null), 'normal');
});

test('кнопки переключают тему и ширину по кругу', () => {
  assert.equal(nextTheme('light'), 'dark');
  assert.equal(nextTheme('dark'), 'light');
  assert.equal(nextContentWidth('normal'), 'wide');
  assert.equal(nextContentWidth('wide'), 'full');
  assert.equal(nextContentWidth('full'), 'normal');
});

test('позиции прокрутки очищаются от мусора и сохраняются', () => {
  assert.deepEqual(parseScrollPositions(null), {});
  assert.deepEqual(parseScrollPositions('не json'), {});
  assert.deepEqual(parseScrollPositions('[]'), {});
  assert.deepEqual(
    parseScrollPositions(
      JSON.stringify({
        'docs/a.md': 120.4,
        'docs/b.md': 0,
        'docs/c.md': -5,
        'docs/d.md': 'abc',
        '  ': 10,
      }),
    ),
    { 'docs/a.md': 120, 'docs/b.md': 0 },
  );
  assert.deepEqual(parseScrollPositions({ 'x.md': '15' }), { 'x.md': 15 });

  const storage = makeStorage();
  assert.deepEqual(loadScrollPositions(storage), {});
  saveScrollPositions({ 'docs/a.md': 240 }, storage);
  assert.equal(
    storage.getItem(SCROLL_POSITIONS_KEY),
    JSON.stringify({ 'docs/a.md': 240 }),
  );
  assert.deepEqual(loadScrollPositions(storage), { 'docs/a.md': 240 });
  assert.deepEqual(loadScrollPositions(null), {});
});

test('позиция прокрутки документа обновляется и ограничена лимитом', () => {
  const positions = { 'docs/a.md': 40 };
  assert.deepEqual(rememberScrollPosition(positions, 'docs/b.md', 95.6), {
    'docs/a.md': 40,
    'docs/b.md': 96,
  });
  assert.equal(rememberScrollPosition(positions, '', 10), positions);
  assert.equal(rememberScrollPosition(positions, 'docs/a.md', -1), positions);
  assert.equal(rememberScrollPosition(positions, 'docs/a.md', 'abc'), positions);

  let limited = {};
  for (let index = 0; index < MAX_SCROLL_POSITIONS + 3; index += 1) {
    limited = rememberScrollPosition(limited, `docs/${index}.md`, index + 1);
  }
  assert.equal(Object.keys(limited).length, MAX_SCROLL_POSITIONS);
  assert.equal('docs/0.md' in limited, false);
  assert.equal('docs/1.md' in limited, false);
  assert.equal('docs/2.md' in limited, false);
  assert.equal(limited[`docs/${MAX_SCROLL_POSITIONS + 2}.md`], MAX_SCROLL_POSITIONS + 3);
});

test('настройки переживают ошибки localStorage', () => {
  const broken = {
    getItem() {
      throw new Error('storage disabled');
    },
    setItem() {
      throw new Error('storage disabled');
    },
  };
  assert.equal(loadTheme(broken), 'dark');
  assert.equal(loadContentWidth(broken), 'normal');
  assert.doesNotThrow(() => saveTheme('dark', broken));
  assert.doesNotThrow(() => saveContentWidth('wide', broken));
  assert.deepEqual(loadScrollPositions(broken), {});
  assert.doesNotThrow(() => saveScrollPositions({ 'a.md': 1 }, broken));
});
