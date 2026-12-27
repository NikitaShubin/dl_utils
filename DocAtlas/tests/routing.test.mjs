import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildDocUrl,
  buildFileUrl,
  normalizeContentPath,
  parseRoute,
  resolveContentTarget,
} from '../public/js/routing.js';
import { createSlugger, slugify } from '../public/js/slugger.js';

test('слаги заголовков сохраняют ведущий дефис после эмодзи', () => {
  assert.equal(
    slugify('🧠 dl_utils: Утилиты для глубокого обучения'),
    '-dl_utils-утилиты-для-глубокого-обучения',
  );
  assert.equal(slugify('🕸 Граф зависимостей'), '-граф-зависимостей');
  assert.equal(slugify('!!!'), '');

  const slugger = createSlugger();
  assert.equal(slugger('Раздел'), 'раздел');
  assert.equal(slugger('Раздел'), 'раздел-1');
  assert.equal(slugger('Раздел'), 'раздел-2');
  assert.equal(slugger('!!!'), 'раздел-3');
});

test('разрешение ссылок: документы, файлы, якоря и внешние адреса', () => {
  assert.deepEqual(resolveContentTarget('docs/guide.md', '#раздел'), {
    kind: 'anchor',
    anchor: 'раздел',
  });
  assert.deepEqual(
    resolveContentTarget('docs/guide.md', '../README.md#начало'),
    { kind: 'document', path: 'README.md', anchor: 'начало' },
  );
  assert.deepEqual(
    resolveContentTarget('docs/guide.md', 'files/схема%20A.png?raw=1#x'),
    { kind: 'file', path: 'docs/files/схема A.png', anchor: 'x' },
  );
  assert.deepEqual(resolveContentTarget('docs/guide.md', '/assets/a.svg'), {
    kind: 'file',
    path: 'assets/a.svg',
    anchor: '',
  });
  assert.deepEqual(
    resolveContentTarget('docs/guide.md', 'other.MD#part'),
    { kind: 'document', path: 'docs/other.MD', anchor: 'part' },
  );
  assert.deepEqual(
    resolveContentTarget('docs/guide.md', 'https://example.com/a.md'),
    { kind: 'external' },
  );
  assert.deepEqual(
    resolveContentTarget('docs/guide.md', '//example.com/a.md'),
    { kind: 'external' },
  );
  assert.deepEqual(resolveContentTarget('docs/guide.md', '../../../etc/passwd'), {
    kind: 'invalid',
  });
  assert.equal(normalizeContentPath('docs/../README.md'), 'README.md');
  assert.equal(normalizeContentPath('../README.md'), null);
});

test('адреса документов и файлов кодируют сегменты пути и якорь', () => {
  assert.equal(
    buildDocUrl('docs/мой файл.md', 'раздел 1'),
    '/doc/docs/%D0%BC%D0%BE%D0%B9%20%D1%84%D0%B0%D0%B9%D0%BB.md#%D1%80%D0%B0%D0%B7%D0%B4%D0%B5%D0%BB%201',
  );
  assert.equal(buildFileUrl('img/схема.png'), '/files/img/%D1%81%D1%85%D0%B5%D0%BC%D0%B0.png');
});

test('маршрут определяет главную, документ, якорь и битое кодирование', () => {
  assert.deepEqual(
    parseRoute({ pathname: '/', hash: '' }, 'README.md'),
    { docPath: 'README.md', anchor: '', isRoot: true },
  );
  assert.deepEqual(
    parseRoute(
      { pathname: '/doc/docs/guide.md', hash: '#%D1%80%D0%B0%D0%B7%D0%B4%D0%B5%D0%BB' },
      'README.md',
    ),
    { docPath: 'docs/guide.md', anchor: 'раздел', isRoot: false },
  );
  assert.deepEqual(
    parseRoute(
      { pathname: '/doc/docs/%D1%84%D0%B0%D0%B9%D0%BB.md', hash: '#x' },
      'README.md',
    ),
    { docPath: 'docs/файл.md', anchor: 'x', isRoot: false },
  );
  assert.equal(
    parseRoute({ pathname: '/doc/%E0%A4%A', hash: '' }, 'README.md').docPath,
    '%E0%A4%A',
  );
});
