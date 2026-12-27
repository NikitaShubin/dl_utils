import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const DOCATLAS_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
);
const VENDOR_DIR = path.join(DOCATLAS_DIR, 'public', 'vendor');

test('версии браузерного бандла закреплены и совпадают с lock-файлом', async () => {
  const manifest = JSON.parse(
    await fs.readFile(path.join(DOCATLAS_DIR, 'package.json'), 'utf8'),
  );
  const lock = JSON.parse(
    await fs.readFile(path.join(DOCATLAS_DIR, 'package-lock.json'), 'utf8'),
  );
  const declared = {
    ...(manifest.dependencies || {}),
    ...(manifest.devDependencies || {}),
  };
  assert.ok(Object.keys(declared).length > 0);
  for (const [name, version] of Object.entries(declared)) {
    assert.match(version, /^\d+\.\d+\.\d+$/, `${name} должен быть закреплён`);
    const locked = lock.packages?.[`node_modules/${name}`];
    assert.ok(locked, `В package-lock нет пакета ${name}`);
    assert.equal(locked.version, version, `Версия ${name} в lock не совпадает`);
  }
  assert.equal(manifest.scripts['check-bundle'], 'node ./tools/build-bundle.mjs --check');
});

test('public/vendor содержит собираемый рантайм, стили и шрифты', async () => {
  const runtime = await fs.readFile(path.join(VENDOR_DIR, 'runtime.js'), 'utf8');
  assert.ok(runtime.length > 1_000_000, 'runtime.js слишком маленький');
  assert.match(runtime, /window\.DocAtlasVendor=\{/);
  for (const name of [
    'MarkdownIt',
    'taskLists',
    'footnote',
    'katex',
    'hljs',
    'DOMPurify',
    'mermaid',
  ]) {
    assert.match(
      runtime,
      new RegExp(`DocAtlasVendor=\\{[^}]*\\b${name}\\b`),
      `В рантайме нет ${name}`,
    );
  }
  assert.doesNotMatch(runtime, /sourceMappingURL=/);

  for (const file of ['highlight.css', 'katex.min.css']) {
    const stat = await fs.stat(path.join(VENDOR_DIR, file));
    assert.ok(stat.size > 0, `${file} пуст`);
  }

  const katexCss = await fs.readFile(path.join(VENDOR_DIR, 'katex.min.css'), 'utf8');
  const fontFiles = [
    ...new Set(
      [...katexCss.matchAll(/url\(fonts\/([^)]+\.woff2)\)/g)].map(
        (match) => match[1],
      ),
    ),
  ];
  assert.ok(fontFiles.length > 0, 'katex.min.css не ссылается на шрифты');
  for (const fontFile of fontFiles) {
    const stat = await fs.stat(path.join(VENDOR_DIR, 'fonts', fontFile));
    assert.ok(stat.size > 0, `Шрифт ${fontFile} пуст`);
  }
});
