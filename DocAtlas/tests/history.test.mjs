import assert from 'node:assert/strict';
import test from 'node:test';

import {
  MAX_SEARCH_HISTORY,
  SEARCH_HISTORY_KEY,
  loadSearchHistory,
  parseSearchHistory,
  removeSearch,
  rememberSearch,
  saveSearchHistory,
} from '../public/js/history.js';

test('история поиска очищает пробелы и убирает повторы без учёта регистра', () => {
  const parsed = parseSearchHistory(
    JSON.stringify([
      '  Полигон   в BBox ',
      'полигон в bbox',
      'Ёжик',
      'ежик',
      '',
      null,
      'Дистилляция',
    ]),
  );
  assert.deepEqual(parsed, [
    'Полигон в BBox',
    'Ёжик',
    'Дистилляция',
  ]);
  assert.deepEqual(parseSearchHistory('не json'), []);
  assert.deepEqual(parseSearchHistory(null), []);
});

test('история хранит последний запрос первым и ограничивает длину', () => {
  let history = [];
  for (let index = 1; index <= MAX_SEARCH_HISTORY + 2; index += 1) {
    history = rememberSearch(history, `Запрос ${index}`);
  }
  assert.equal(history.length, MAX_SEARCH_HISTORY);
  assert.equal(history[0], `Запрос ${MAX_SEARCH_HISTORY + 2}`);
  assert.equal(history.includes('Запрос 1'), false);

  history = rememberSearch(history, '  запрос 8  ');
  assert.equal(history.length, MAX_SEARCH_HISTORY);
  assert.equal(history[0], 'запрос 8');
  assert.equal(
    history.filter((item) => item.toLowerCase() === 'запрос 8').length,
    1,
  );
  assert.deepEqual(rememberSearch(history, '   '), history);
});

test('запись удаляется из истории поиска', () => {
  const history = ['Полигон', 'Дистилляция', 'Контур'];
  assert.deepEqual(removeSearch(history, '  ДИСТИЛЛЯЦИЯ '), [
    'Полигон',
    'Контур',
  ]);
  assert.deepEqual(removeSearch(history, 'нет такого'), history);
});

test('сохранение истории переживает ошибки хранилища', () => {
  const calls = [];
  const storage = {
    getItem(key) {
      calls.push(['get', key]);
      return JSON.stringify(['Полигон', 'Контур']);
    },
    setItem(key, value) {
      calls.push(['set', key, value]);
    },
  };
  assert.deepEqual(loadSearchHistory(storage), ['Полигон', 'Контур']);
  saveSearchHistory(['Дистилляция'], storage);
  assert.deepEqual(calls[0], ['get', SEARCH_HISTORY_KEY]);
  assert.deepEqual(calls[1], [
    'set',
    SEARCH_HISTORY_KEY,
    JSON.stringify(['Дистилляция']),
  ]);

  const broken = {
    getItem() {
      throw new Error('нет доступа');
    },
    setItem() {
      throw new Error('нет доступа');
    },
  };
  assert.deepEqual(loadSearchHistory(broken), []);
  saveSearchHistory(['Запрос'], broken);
  assert.deepEqual(loadSearchHistory(null), []);
  saveSearchHistory(['Запрос'], null);
});
