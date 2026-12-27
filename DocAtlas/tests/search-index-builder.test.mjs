import assert from 'node:assert/strict';
import test from 'node:test';

import {
  SEARCH_WORKER_CHARACTER_THRESHOLD,
  SEARCH_WORKER_DOCUMENT_THRESHOLD,
  buildSearchIndex,
  buildSearchIndexSync,
  shouldUseSearchWorker,
} from '../public/js/search-index-builder.js';

function makeDocuments(count, textLength = 20) {
  return Array.from({ length: count }, (_, index) => ({
    path: `docs/doc-${index}.md`,
    sections: [
      {
        path: `docs/doc-${index}.md`,
        title: `Документ ${index}`,
        anchor: `документ-${index}`,
        headingPath: [`Документ ${index}`],
        line: 1,
        text: `# Документ ${index}\n\n${'текст '.repeat(Math.ceil(textLength / 6))}`,
      },
    ],
  }));
}

test('Web Worker включается для больших наборов по числу документов или символов', () => {
  assert.equal(
    shouldUseSearchWorker(
      makeDocuments(SEARCH_WORKER_DOCUMENT_THRESHOLD - 1, 10),
    ),
    false,
  );
  assert.equal(
    shouldUseSearchWorker(makeDocuments(SEARCH_WORKER_DOCUMENT_THRESHOLD, 10)),
    true,
  );
  const longDocument = makeDocuments(1, SEARCH_WORKER_CHARACTER_THRESHOLD + 1);
  assert.equal(shouldUseSearchWorker(longDocument), true);
  assert.equal(shouldUseSearchWorker([]), false);
  assert.equal(shouldUseSearchWorker(null), false);
});

test('buildSearchIndex использует Worker и возвращает собранный индекс', async () => {
  let created = null;
  class GoodWorker {
    constructor(url, options) {
      created = { url, options, worker: this, terminated: false };
    }
    postMessage(message) {
      const index = buildSearchIndexSync(message.documents);
      queueMicrotask(() => {
        this.onmessage?.({ data: { type: 'index', id: message.id, index } });
      });
    }
    terminate() {
      created.terminated = true;
    }
  }
  const documents = makeDocuments(2);
  const index = await buildSearchIndex(documents, {
    WorkerImpl: GoodWorker,
    workerUrl: '/assets/js/search-worker.js',
    forceWorker: true,
  });
  assert.ok(created);
  assert.equal(created.url, '/assets/js/search-worker.js');
  assert.deepEqual(created.options, { type: 'module' });
  assert.equal(created.terminated, true);
  assert.deepEqual(index.paths, ['docs/doc-0.md', 'docs/doc-1.md']);
  assert.deepEqual(index, buildSearchIndexSync(documents));
});

test('buildSearchIndex переходит на синхронную сборку при сбое Worker', async () => {
  const documents = makeDocuments(1);
  const expected = buildSearchIndexSync(documents);

  const syncWithoutWorker = await buildSearchIndex(documents, {
    WorkerImpl: undefined,
    forceWorker: false,
  });
  assert.deepEqual(syncWithoutWorker, expected);

  class ThrowingWorker {
    constructor() {
      throw new Error('worker disabled');
    }
  }
  assert.deepEqual(
    await buildSearchIndex(documents, {
      WorkerImpl: ThrowingWorker,
      forceWorker: true,
    }),
    expected,
  );

  class ErrorWorker {
    postMessage() {
      queueMicrotask(() => this.onerror?.(new Error('worker error')));
    }
    terminate() {}
  }
  assert.deepEqual(
    await buildSearchIndex(documents, {
      WorkerImpl: ErrorWorker,
      forceWorker: true,
    }),
    expected,
  );

  class SlowWorker {
    postMessage() {}
    terminate() {}
  }
  assert.deepEqual(
    await buildSearchIndex(documents, {
      WorkerImpl: SlowWorker,
      forceWorker: true,
      timeoutMs: 10,
    }),
    expected,
  );
});
