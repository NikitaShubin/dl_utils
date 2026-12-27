import assert from 'node:assert/strict';
import test from 'node:test';

import {
  TREE_COLLAPSED_KEY,
  loadCollapsedFolders,
  orderedDocumentPaths,
  parseCollapsedFolders,
  saveCollapsedFolders,
} from '../public/js/tree.js';

function makeStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return data.has(key) ? data.get(key) : null;
    },
    setItem(key, value) {
      data.set(key, String(value));
    },
  };
}

test('порядок документов: README первым, файлы раньше вложенных папок', () => {
  const paths = [
    'docs/sub/deep.md',
    'docs/guide.md',
    'README.md',
    'docs/second.md',
    'AGENTS.md',
    'docs/sub/alpha.md',
  ];
  assert.deepEqual(orderedDocumentPaths(paths), [
    'README.md',
    'AGENTS.md',
    'docs/guide.md',
    'docs/second.md',
    'docs/sub/alpha.md',
    'docs/sub/deep.md',
  ]);
  assert.deepEqual(orderedDocumentPaths([]), []);
  assert.deepEqual(orderedDocumentPaths(null), []);
});

test('состояние свёрнутых папок разбирается из массива, Set и JSON', () => {
  assert.deepEqual(
    [...parseCollapsedFolders(['docs', 'docs/sub', '', 42])].sort(),
    ['42', 'docs', 'docs/sub'],
  );
  assert.deepEqual(
    [...parseCollapsedFolders(new Set(['docs', null]))],
    ['docs'],
  );
  assert.deepEqual(
    [...parseCollapsedFolders('["docs","docs/sub","docs"]')].sort(),
    ['docs', 'docs/sub'],
  );
  assert.deepEqual([...parseCollapsedFolders('{"docs":true}')], []);
  assert.deepEqual([...parseCollapsedFolders('не json')], []);
  assert.deepEqual([...parseCollapsedFolders(null)], []);
});

test('свёрнутые папки сохраняются и переживают сбой хранилища', () => {
  const storage = makeStorage();
  assert.deepEqual([...loadCollapsedFolders(storage)], []);

  const folders = new Set(['docs/sub', 'docs']);
  saveCollapsedFolders(folders, storage);
  assert.equal(storage.getItem(TREE_COLLAPSED_KEY), '["docs","docs/sub"]');
  assert.deepEqual([...loadCollapsedFolders(storage)], ['docs', 'docs/sub']);

  const broken = {
    getItem() {
      throw new Error('storage disabled');
    },
    setItem() {
      throw new Error('storage disabled');
    },
  };
  assert.deepEqual([...loadCollapsedFolders(broken)], []);
  assert.doesNotThrow(() => saveCollapsedFolders(folders, broken));
  assert.deepEqual([...loadCollapsedFolders(null)], []);
});
