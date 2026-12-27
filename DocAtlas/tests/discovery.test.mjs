import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  discoverDocuments,
  localMarkdownTargets,
  readDocuments,
} from '../src/discovery.js';

async function makeTempDir(t) {
  const directory = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-test-'));
  t.after(() => fsp.rm(directory, { recursive: true, force: true }));
  return directory;
}

async function writeFiles(root, files) {
  for (const [relativePath, content] of Object.entries(files)) {
    const fullPath = path.join(root, relativePath);
    await fsp.mkdir(path.dirname(fullPath), { recursive: true });
    await fsp.writeFile(fullPath, content, 'utf8');
  }
}

test('файловая система: обход от README и исключение служебных папок', async (t) => {
  const root = await makeTempDir(t);
  await writeFiles(root, {
    'README.md': [
      '# Корень',
      '',
      '[Руководство](docs/guide.md#раздел)',
      '[Цикл](docs/cycle.md)',
      '[Нет файла](docs/missing.md)',
      '[Снаружи](../../etc/passwd.md)',
    ].join('\n'),
    'docs/guide.md': [
      '# Руководство',
      '',
      '[Назад](../README.md) и [ещё](cycle.md?x=1#начало)',
    ].join('\n'),
    'docs/cycle.md': '# Цикл\n\n[Туда](guide.md)\n',
    'docs/orphan.md': '# Сирота\n',
    'AGENTS.md': '# Агент\n',
    'node_modules/pkg/README.md': '# Пакет\n',
    '.hidden/secret.md': '# Секрет\n',
  });

  const result = await discoverDocuments(root);
  assert.equal(result.mode, 'filesystem');
  assert.equal(result.selection, 'readme');
  assert.equal(result.homeDocument, 'README.md');
  assert.deepEqual(result.documents, [
    'README.md',
    'docs/cycle.md',
    'docs/guide.md',
  ]);
});

test('без README и без ссылок берутся все найденные документы', async (t) => {
  const root = await makeTempDir(t);
  await writeFiles(root, {
    'docs/b.md': '# Б\n',
    'docs/a.md': '# А\n',
  });
  const withoutReadme = await discoverDocuments(root);
  assert.equal(withoutReadme.selection, 'fallback-no-readme');
  assert.equal(withoutReadme.homeDocument, 'docs/a.md');
  assert.deepEqual(withoutReadme.documents, ['docs/a.md', 'docs/b.md']);

  await writeFiles(root, {
    'README.md': '# Корень\n\nТекст без ссылок на Markdown.\n',
  });
  const withoutLinks = await discoverDocuments(root);
  assert.equal(withoutLinks.selection, 'fallback-no-links');
  assert.equal(withoutLinks.homeDocument, 'README.md');
  assert.deepEqual(withoutLinks.documents, [
    'README.md',
    'docs/a.md',
    'docs/b.md',
  ]);

  const allMode = await discoverDocuments(root, { all: true });
  assert.equal(allMode.selection, 'all');
  assert.deepEqual(allMode.documents, [
    'README.md',
    'docs/a.md',
    'docs/b.md',
  ]);
});

test('git-режим берёт только отслеживаемые файлы, --all включает остальные', async (t) => {
  const root = await makeTempDir(t);
  const initialized = spawnSync('git', ['init', '-q'], { cwd: root });
  if (initialized.status !== 0) {
    t.skip('git недоступен');
    return;
  }
  await writeFiles(root, {
    'README.md': '# Корень\n\n[Гайд](docs/guide.md)\n',
    'docs/guide.md': '# Гайд\n',
    'docs/untracked.md': '# Без индекса\n',
    'AGENTS.md': '# Агент\n',
  });
  spawnSync('git', ['add', 'README.md', 'docs/guide.md', 'AGENTS.md'], {
    cwd: root,
    encoding: 'utf8',
  });

  const selected = await discoverDocuments(root);
  assert.equal(selected.mode, 'git');
  assert.equal(selected.selection, 'readme');
  assert.deepEqual(selected.documents, ['README.md', 'docs/guide.md']);

  const allMode = await discoverDocuments(root, { all: true });
  assert.equal(allMode.mode, 'git');
  assert.equal(allMode.selection, 'all');
  assert.deepEqual(allMode.documents, [
    'AGENTS.md',
    'README.md',
    'docs/guide.md',
  ]);
});

test('корень через символьную ссылку и чтение документов', async (t) => {
  const root = await makeTempDir(t);
  await writeFiles(root, {
    'README.md': '# Корень\n\n[Гайд](guide.md)\n',
    'guide.md': '# Гайд\n\nТекст.\n',
  });
  const linkParent = await makeTempDir(t);
  const link = path.join(linkParent, 'docs-link');
  await fsp.symlink(root, link, 'dir');

  const result = await discoverDocuments(link);
  assert.equal(result.selection, 'readme');
  assert.deepEqual(result.documents, ['README.md', 'guide.md']);

  const documents = await readDocuments(result.root, result.documents);
  assert.equal(documents.length, 2);
  assert.equal(documents[0].content, '# Корень\n\n[Гайд](guide.md)\n');
  assert.ok(documents[0].mtimeMs > 0);
});

test('разбор ссылок Markdown: кодовые блоки, ссылки, HTML и якоря', () => {
  const markdown = [
    '# Корень',
    '',
    '`[Не ссылка](inline.md)`',
    '',
    '```md',
    '[Тоже нет](fence.md)',
    '```',
    '',
    '![Картинка](image.md)',
    '[Обычная](<docs/with space.md#часть>)',
    '[Ссылка][ref] и [Короткая][]',
    '<a href="docs/html.md?raw=1#x">HTML</a>',
    '[Внешняя](https://example.com/a.md)',
    '[Корневая](/root.md)',
    '[Выход](../outside.md)',
    '',
    '[ref]: docs/ref.md "Заголовок"',
    '[Короткая]: docs/short.md',
  ].join('\n');

  const result = localMarkdownTargets(markdown, 'README.md');
  assert.equal(result.sawMarkdownLink, true);
  assert.deepEqual([...result.targets].sort(), [
    'docs/html.md',
    'docs/ref.md',
    'docs/short.md',
    'docs/with space.md',
    'root.md',
  ]);
});

test('явный стартовый документ задаёт ветку обхода и главную страницу', async (t) => {
  const root = await makeTempDir(t);
  await writeFiles(root, {
    'README.md': '# Корень\n\n[Только корень](root-only.md)\n',
    'root-only.md': '# Только корень\n',
    'docs/README.md': [
      '# Документация',
      '',
      '[Руководство](guide.md) и [Глубоко](sub/deep.md)',
    ].join('\n'),
    'docs/guide.md': '# Руководство\n',
    'docs/sub/deep.md': '# Глубоко\n',
    'docs/orphan.md': '# Сирота\n',
  });

  const result = await discoverDocuments(root, {
    homeDocument: 'docs/README.md',
  });
  assert.equal(result.selection, 'readme');
  assert.equal(result.homeDocument, 'docs/README.md');
  assert.deepEqual(result.documents, [
    'docs/README.md',
    'docs/guide.md',
    'docs/sub/deep.md',
  ]);

  await writeFiles(root, {
    'docs/README.md': '# Документация без ссылок\n',
  });
  const fallback = await discoverDocuments(root, {
    homeDocument: 'docs/README.md',
  });
  assert.equal(fallback.selection, 'fallback-no-links');
  assert.equal(fallback.homeDocument, 'docs/README.md');
  assert.deepEqual(fallback.documents, [
    'README.md',
    'docs/README.md',
    'docs/guide.md',
    'docs/orphan.md',
    'docs/sub/deep.md',
    'root-only.md',
  ]);

  await assert.rejects(
    () => discoverDocuments(root, { homeDocument: 'docs/missing.md' }),
    /Стартовый документ не найден/,
  );
  await assert.rejects(
    () => discoverDocuments(root, { homeDocument: '../outside.md' }),
    /Некорректный стартовый документ/,
  );
});

test('README без ссылок на .md не включает режим обхода по ссылкам', () => {
  const result = localMarkdownTargets(
    '# Корень\n\n[Текст](notes.txt) и [Сайт](https://example.com/a.md)\n',
    'README.md',
  );
  assert.equal(result.sawMarkdownLink, false);
  assert.deepEqual([...result.targets], []);
});
