import assert from 'node:assert/strict';
import fsp from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';

import { DIAGNOSTICS_CONTRACT } from '../src/brand.js';
import { createDocAtlasServer } from '../src/server.js';

const PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgQIAH8k6WQAAAABJRU5ErkJggg==',
  'base64',
);

async function makeFixture(t, { all = false, ...serverOptions } = {}) {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-server-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.mkdir(path.join(root, 'docs'), { recursive: true });
  await fsp.writeFile(
    path.join(root, 'README.md'),
    '# Корень\n\n[Гайд](docs/guide.md)\n\n![Картинка](image.png)\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    '# Гайд\n\nТекст гайда.\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'other.md'),
    '# Другой\n',
    'utf8',
  );
  await fsp.writeFile(path.join(root, 'image.png'), PNG_BYTES);
  await fsp.writeFile(
    path.join(root, 'LICENSE'),
    'MIT License\n\nТекст лицензии.\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'notes.log'),
    'строка лога\n',
    'utf8',
  );
  await fsp.writeFile(path.join(root, 'archive.bin'), Buffer.from([0, 1, 2, 3]));
  await fsp.writeFile(
    path.join(root, 'page.html'),
    '<script>alert(1)</script>',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'script.py'),
    'print("ok")\n',
    'utf8',
  );

  const outsideDir = await fsp.mkdtemp(
    path.join(os.tmpdir(), 'docatlas-outside-'),
  );
  t.after(() => fsp.rm(outsideDir, { recursive: true, force: true }));
  const outsideFile = path.join(outsideDir, 'secret.txt');
  await fsp.writeFile(outsideFile, 'secret', 'utf8');
  await fsp.symlink(outsideFile, path.join(root, 'outside-link.txt'));

  const server = createDocAtlasServer({ root, all, ...serverOptions });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  t.after(
    () =>
      new Promise((resolve) => {
        server.close(() => resolve());
        server.closeAllConnections?.();
      }),
  );
  const address = server.address();
  const origin = `http://127.0.0.1:${address.port}`;
  return { root, origin, server };
}

function rawRequest(origin, requestPath, method = 'GET', headers = {}) {
  const url = new URL(origin);
  return new Promise((resolve, reject) => {
    const request = http.request(
      {
        host: url.hostname,
        port: url.port,
        path: requestPath,
        method,
        headers,
      },
      (response) => {
        const chunks = [];
        response.on('data', (chunk) => chunks.push(chunk));
        response.on('end', () => {
          resolve({
            status: response.statusCode,
            headers: response.headers,
            body: Buffer.concat(chunks),
          });
        });
      },
    );
    request.on('error', reject);
    request.end();
  });
}

test('API отдаёт документы и перечитывает изменения без перезапуска', async (t) => {
  const { root, origin } = await makeFixture(t);
  const first = await fetch(`${origin}/api/bundle`);
  assert.equal(first.status, 200);
  assert.match(first.headers.get('content-type'), /application\/json/);
  assert.equal(first.headers.get('cache-control'), 'no-store');
  const bundle = await first.json();
  assert.equal(bundle.appName, 'DocAtlas');
  assert.equal(bundle.schemaVersion, 1);
  assert.equal(bundle.mode, 'filesystem');
  assert.equal(bundle.selection, 'readme');
  assert.equal(bundle.homeDocument, 'README.md');
  assert.deepEqual(
    bundle.documents.map((document) => document.path),
    ['README.md', 'docs/guide.md'],
  );
  for (const document of bundle.documents) {
    assert.equal(document.content, undefined);
    assert.match(document.etag, /^"[0-9a-f]{40}"$/);
    assert.equal(typeof document.size, 'number');
  }

  const guideResponse = await fetch(`${origin}/api/document/docs/guide.md`);
  assert.equal(guideResponse.status, 200);
  assert.equal(guideResponse.headers.get('cache-control'), 'no-cache');
  const guideEtag = guideResponse.headers.get('etag');
  assert.match(guideEtag, /^"[0-9a-f]{40}"$/);
  const guide = await guideResponse.json();
  assert.equal(guide.path, 'docs/guide.md');
  assert.match(guide.content, /Текст гайда/);
  assert.equal(guide.etag, guideEtag);

  const notModified = await rawRequest(
    origin,
    '/api/document/docs/guide.md',
    'GET',
    { 'If-None-Match': guideEtag },
  );
  assert.equal(notModified.status, 304);
  assert.equal(notModified.body.length, 0);
  assert.equal(notModified.headers.etag, guideEtag);

  const missingDocument = await fetch(`${origin}/api/document/docs/other.md`);
  assert.equal(missingDocument.status, 404);
  const traversalDocument = await rawRequest(
    origin,
    '/api/document/%2e%2e%2fetc%2fpasswd',
  );
  assert.equal(traversalDocument.status, 404);

  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    '# Гайд\n\nНовый текст.\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'new.md'),
    '# Новый\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'README.md'),
    '# Корень\n\n[Гайд](docs/guide.md) и [Новый](docs/new.md)\n',
    'utf8',
  );

  const second = await (await fetch(`${origin}/api/bundle`)).json();
  assert.deepEqual(
    second.documents.map((document) => document.path),
    ['README.md', 'docs/guide.md', 'docs/new.md'],
  );
  const secondGuideMeta = second.documents.find(
    (document) => document.path === 'docs/guide.md',
  );
  assert.notEqual(secondGuideMeta.etag, guideEtag);
  const secondGuide = await (
    await fetch(`${origin}/api/document/docs/guide.md`)
  ).json();
  assert.match(secondGuide.content, /Новый текст/);
});

test('режим --all возвращает все найденные документы', async (t) => {
  const { origin } = await makeFixture(t, { all: true });
  const bundle = await (await fetch(`${origin}/api/bundle`)).json();
  assert.equal(bundle.allMode, true);
  assert.equal(bundle.selection, 'all');
  assert.deepEqual(
    bundle.documents.map((document) => document.path),
    ['README.md', 'docs/guide.md', 'docs/other.md'],
  );
});

test('сервер строит набор документов от указанного README-файла', async (t) => {
  const { root, origin } = await makeFixture(t, {
    homeDocument: 'docs/README.md',
  });
  await fsp.writeFile(
    path.join(root, 'docs', 'README.md'),
    '# Документация\n\n[Гайд](guide.md) и [Другой](other.md)\n',
    'utf8',
  );
  const bundle = await (await fetch(`${origin}/api/bundle`)).json();
  assert.equal(bundle.homeDocument, 'docs/README.md');
  assert.equal(bundle.selection, 'readme');
  assert.deepEqual(
    bundle.documents.map((document) => document.path),
    ['docs/README.md', 'docs/guide.md', 'docs/other.md'],
  );
});

test('диагностика считает ссылки, якоря, заголовки и alt-тексты', async (t) => {
  const { root, origin } = await makeFixture(t);
  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    [
      '# Гайд',
      '',
      'Текст гайда. [Битый якорь](#нет-якоря) и [нет файла](missing.pdf).',
      'См. [раздел](#раздел), [профиль](#-профиль-dl_utils), [код](#foo_bar-и-жирный),',
      '[повтор](#повтор), [второй повтор](#повтор-1), [закрывающий](#закрывающий),',
      '[setext](#заголовок-с-_-и-dl_utils) и [другой](other.md#часть).',
      '',
      '## Раздел',
      '',
      '## 🧰 Профиль dl_utils',
      '',
      '## `foo_bar` и **жирный**',
      '',
      '## Повтор',
      '',
      '## Повтор',
      '',
      '## Закрывающий ##',
      '',
      'Заголовок с \\_ и dl_utils',
      '-------------------------',
      '',
      '![](image.png)',
      'TODO: дописать пример',
      '',
    ].join('\n'),
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'other.md'),
    '# Другой\n\n## Часть\n\nТекст.\n',
    'utf8',
  );
  const response = await fetch(`${origin}/api/diagnostics`);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('cache-control'), 'no-store');
  const payload = await response.json();
  assert.equal(payload.contract, DIAGNOSTICS_CONTRACT);
  assert.equal(payload.status, 'ready');
  assert.equal(typeof payload.generatedAt, 'string');
  assert.equal(payload.data.generatedAt, payload.generatedAt);
  assert.equal(payload.data.documents['README.md'].title, 'Корень');
  const guide = payload.data.documents['docs/guide.md'];
  assert.equal(guide.title, 'Гайд');
  assert.equal(guide.incomingLinks, 1);
  assert.ok(guide.anchors === undefined);
  assert.ok(payload.data.issues.some((issue) => issue.kind === 'broken-anchor'));
  assert.ok(payload.data.issues.some((issue) => issue.kind === 'missing-file'));
  assert.ok(payload.data.issues.some((issue) => issue.kind === 'missing-alt'));
  assert.ok(payload.data.issues.some((issue) => issue.kind === 'todo'));
  const other = payload.data.documents['docs/other.md'];
  assert.equal(other.incomingLinks, 1);
  assert.equal(payload.data.summary.brokenAnchors, 1);
  assert.equal(payload.data.summary.missingFiles, 1);
  assert.equal(payload.data.summary.missingAlt, 1);
  assert.equal(payload.data.summary.todos, 1);
  assert.equal(payload.data.summary.errors, payload.data.summary.issues);
  assert.equal(payload.data.summary.warnings, 0);
  assert.equal(payload.data.codeCoverage.examples, 0);
  assert.equal(payload.data.codeCoverage.coverage, 1);
  assert.equal(payload.data.summary.staleCodeExamples, 0);
});

test('диагностика находит устаревшие примеры кода и считает их предупреждением', async (t) => {
  const { root, origin } = await makeFixture(t);
  await fsp.mkdir(path.join(root, 'src'), { recursive: true });
  await fsp.writeFile(path.join(root, 'src', 'existing.py'), 'VALUE = 1\n', 'utf8');
  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    [
      '# Гайд',
      '',
      '```python',
      'load("src/existing.py")',
      'load("src/missing.py")',
      '```',
      '',
    ].join('\n'),
    'utf8',
  );
  const payload = await (await fetch(`${origin}/api/diagnostics`)).json();
  const stale = payload.data.issues.filter((issue) => issue.kind === 'stale-code');
  assert.equal(stale.length, 1);
  assert.equal(stale[0].path, 'docs/guide.md');
  assert.equal(stale[0].target, 'src/missing.py');
  assert.equal(stale[0].line, 5);
  assert.equal(stale[0].severity, 'warning');
  assert.equal(payload.data.summary.staleCodeExamples, 1);
  assert.equal(payload.data.summary.errors, 0);
  assert.equal(payload.data.summary.warnings, 1);
  assert.equal(payload.data.codeCoverage.examples, 1);
  assert.equal(payload.data.codeCoverage.references, 2);
  assert.equal(payload.data.codeCoverage.validReferences, 1);
  assert.equal(payload.data.codeCoverage.staleReferences, 1);
  assert.equal(payload.data.codeCoverage.staleExamples, 1);
  assert.equal(payload.data.codeCoverage.coverage, 0.5);
});

test('stale-code пропускает команды, блоки данных, комментарии и внешние проекты', async (t) => {
  const { root, origin } = await makeFixture(t);
  await fsp.mkdir(path.join(root, 'src'), { recursive: true });
  await fsp.writeFile(path.join(root, 'src', 'keep.py'), 'VALUE = 1\n', 'utf8');
  await fsp.mkdir(path.join(root, 'tests'), { recursive: true });
  await fsp.writeFile(path.join(root, 'tests', 'test_keep.py'), 'pass\n', 'utf8');
  await fsp.writeFile(path.join(root, 'config.json'), '{}\n', 'utf8');
  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    [
      '# Гайд',
      '',
      '```bash',
      './check.sh my_utils.py tests/test_my_utils.py src/old.py',
      '```',
      '',
      '```json',
      '{"path": "src/ignored.py"}',
      '```',
      '',
      '```text',
      '# <module.py> — шаблон',
      '```',
      '',
      '```python',
      '# scripts/experiment.py',
      'config = load("config.json")',
      'external = load("vendor_project/missing.py")',
      'template = "<module.py>"',
      "spaced = open('exports/Task 1.xml')",
      'source = load("src/missing.py")',
      '```',
      '',
    ].join('\n'),
    'utf8',
  );
  const payload = await (await fetch(`${origin}/api/diagnostics`)).json();
  const stale = payload.data.issues.filter((issue) => issue.kind === 'stale-code');
  assert.deepEqual(
    stale.map((issue) => issue.target),
    ['src/missing.py'],
  );
  assert.equal(stale[0].severity, 'warning');
  assert.equal(payload.data.codeCoverage.examples, 1);
  assert.equal(payload.data.codeCoverage.references, 2);
  assert.equal(payload.data.codeCoverage.validReferences, 1);
  assert.equal(payload.data.codeCoverage.staleReferences, 1);
  assert.equal(payload.data.codeCoverage.coverage, 0.5);
});

test('статика и клиентские маршруты отдают SPA', async (t) => {
  const { origin } = await makeFixture(t);
  for (const route of ['/', '/index.html', '/doc/docs/guide.md']) {
    const response = await fetch(`${origin}${route}`);
    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-type'), /text\/html/);
    const html = await response.text();
    assert.match(html, /<div class="layout">/);
    assert.match(html, /<html lang="ru" data-theme="dark">/);
    assert.match(html, /id="shutdown-button"/);
  }
  const script = await fetch(`${origin}/assets/js/app.js`);
  assert.equal(script.status, 200);
  assert.match(script.headers.get('content-type'), /text\/javascript/);
  const vendor = await fetch(`${origin}/assets/vendor/runtime.js`);
  assert.equal(vendor.status, 200);
  assert.match(vendor.headers.get('content-type'), /text\/javascript/);
  const styles = await fetch(`${origin}/assets/vendor/katex.min.css`);
  assert.equal(styles.status, 200);
  assert.match(styles.headers.get('content-type'), /text\/css/);
});

test('файлы отдаются безопасно: типы, вложения и запрет выхода из корня', async (t) => {
  const { origin } = await makeFixture(t);

  const markdown = await fetch(`${origin}/files/docs/guide.md`);
  assert.equal(markdown.status, 200);
  assert.match(markdown.headers.get('content-type'), /text\/plain/);
  assert.equal(await markdown.text(), '# Гайд\n\nТекст гайда.\n');

  const image = await fetch(`${origin}/files/image.png`);
  assert.equal(image.status, 200);
  assert.equal(image.headers.get('content-type'), 'image/png');
  assert.equal(image.headers.get('content-disposition'), null);
  assert.deepEqual(Buffer.from(await image.arrayBuffer()), PNG_BYTES);

  const html = await fetch(`${origin}/files/page.html`);
  assert.equal(html.status, 200);
  assert.match(html.headers.get('content-type'), /text\/plain/);
  assert.equal(await html.text(), '<script>alert(1)</script>');

  const python = await fetch(`${origin}/files/script.py`);
  assert.equal(python.status, 200);
  assert.match(python.headers.get('content-type'), /text\/plain/);

  const license = await fetch(`${origin}/files/LICENSE`);
  assert.equal(license.status, 200);
  assert.match(license.headers.get('content-type'), /text\/plain/);
  assert.equal(license.headers.get('content-disposition'), null);

  const log = await fetch(`${origin}/files/notes.log`);
  assert.equal(log.status, 200);
  assert.match(log.headers.get('content-type'), /text\/plain/);
  assert.equal(log.headers.get('content-disposition'), null);

  const binary = await fetch(`${origin}/files/archive.bin`);
  assert.equal(binary.status, 200);
  assert.equal(binary.headers.get('content-type'), 'application/octet-stream');
  assert.match(
    binary.headers.get('content-disposition'),
    /^attachment; filename="archive\.bin"/,
  );

  const head = await rawRequest(origin, '/files/README.md', 'HEAD');
  assert.equal(head.status, 200);
  assert.equal(head.body.length, 0);
  assert.ok(Number(head.headers['content-length']) > 0);

  const outsideLink = await fetch(`${origin}/files/outside-link.txt`);
  assert.equal(outsideLink.status, 404);

  for (const requestPath of [
    '/files/%2e%2e/%2e%2e/etc/passwd',
    '/files/..%2f..%2fetc%2fpasswd',
    '/files/%2fetc%2fpasswd',
    '/assets/..%2fsrc%2fserver.js',
    '/assets/%2e%2e/src/server.js',
  ]) {
    const response = await rawRequest(origin, requestPath);
    assert.notEqual(response.status, 200, requestPath);
    assert.doesNotMatch(response.body.toString('utf8'), /root:/);
  }
});

test('неподдерживаемый метод возвращает 405', async (t) => {
  const { origin } = await makeFixture(t);
  const response = await fetch(`${origin}/api/bundle`, { method: 'POST' });
  assert.equal(response.status, 405);
});

test('POST /api/shutdown останавливает сервер', async (t) => {
  const { origin, server } = await makeFixture(t);
  const getResponse = await rawRequest(origin, '/api/shutdown');
  assert.equal(getResponse.status, 405);
  assert.equal(getResponse.headers.allow, 'POST');
  assert.equal(server.listening, true);

  const closed = new Promise((resolve) => server.once('close', resolve));
  const response = await rawRequest(origin, '/api/shutdown', 'POST');
  assert.equal(response.status, 200);
  assert.deepEqual(JSON.parse(response.body.toString('utf8')), {
    appName: 'DocAtlas',
    status: 'shutting-down',
  });
  await Promise.race([
    closed,
    new Promise((_, reject) =>
      setTimeout(() => reject(new Error('Сервер не завершился')), 2000),
    ),
  ]);
  assert.equal(server.listening, false);
});

test('POST /api/shutdown требует токен доступа', async (t) => {
  const { origin, server } = await makeFixture(t, { token: 's3cret' });
  const anonymous = await rawRequest(origin, '/api/shutdown', 'POST');
  assert.equal(anonymous.status, 401);
  assert.equal(server.listening, true);
});

test('сервер добавляет CSP и защитные заголовки, сжимает ответы и отдаёт 304', async (t) => {
  const { root, origin } = await makeFixture(t);
  for (const requestPath of ['/', '/api/bundle', '/assets/js/app.js']) {
    const response = await fetch(`${origin}${requestPath}`);
    const csp = response.headers.get('content-security-policy') || '';
    assert.match(csp, /default-src 'self'/);
    assert.match(csp, /frame-ancestors 'none'/);
    assert.match(csp, /object-src 'none'/);
    assert.equal(response.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(response.headers.get('x-frame-options'), 'DENY');
    assert.equal(response.headers.get('referrer-policy'), 'no-referrer');
    assert.match(
      response.headers.get('permissions-policy') || '',
      /camera=\(\)/,
    );
  }

  const plain = await rawRequest(origin, '/assets/js/app.js');
  assert.equal(plain.status, 200);
  assert.equal(plain.headers['content-encoding'], undefined);
  assert.match(plain.headers.vary || '', /Accept-Encoding/);
  assert.match(plain.headers.etag || '', /^"[0-9a-f]+-[0-9a-f]+"$/);

  const compressed = await rawRequest(
    origin,
    '/assets/js/app.js',
    'GET',
    { 'Accept-Encoding': 'gzip' },
  );
  assert.equal(compressed.status, 200);
  assert.equal(compressed.headers['content-encoding'], 'gzip');
  assert.match(compressed.headers.vary || '', /Accept-Encoding/);
  assert.deepEqual(
    zlib.gunzipSync(compressed.body),
    plain.body,
  );

  const notModified = await rawRequest(
    origin,
    '/assets/js/app.js',
    'GET',
    { 'If-None-Match': plain.headers.etag },
  );
  assert.equal(notModified.status, 304);
  assert.equal(notModified.body.length, 0);
  assert.equal(notModified.headers.etag, plain.headers.etag);
  assert.match(
    notModified.headers['content-security-policy'] || '',
    /default-src 'self'/,
  );

  const noGzip = await rawRequest(
    origin,
    '/assets/vendor/favicon.svg',
    'GET',
    { 'Accept-Encoding': 'gzip' },
  );
  assert.equal(noGzip.headers['content-encoding'], undefined);

  const bigText = 'Большой текстовый файл для проверки сжатия.\n'.repeat(120);
  await fsp.writeFile(path.join(root, 'big.txt'), bigText, 'utf8');
  const fileCompressed = await rawRequest(
    origin,
    '/files/big.txt',
    'GET',
    { 'Accept-Encoding': 'gzip' },
  );
  assert.equal(fileCompressed.status, 200);
  assert.equal(fileCompressed.headers['content-encoding'], 'gzip');
  assert.equal(
    zlib.gunzipSync(fileCompressed.body).toString('utf8'),
    bigText,
  );
  const filePlain = await rawRequest(origin, '/files/big.txt');
  assert.equal(filePlain.headers['content-encoding'], undefined);
  assert.equal(filePlain.body.toString('utf8'), bigText);
  assert.match(filePlain.headers.etag || '', /^".+"$/);
  const fileNotModified = await rawRequest(
    origin,
    '/files/big.txt',
    'GET',
    { 'If-None-Match': filePlain.headers.etag },
  );
  assert.equal(fileNotModified.status, 304);
  assert.equal(fileNotModified.body.length, 0);
});

test('опциональный токен защищает страницы, API, файлы и SSE', async (t) => {
  const { origin } = await makeFixture(t, { token: 's3cret' });

  const anonymous = await rawRequest(origin, '/api/bundle');
  assert.equal(anonymous.status, 401);
  assert.match(anonymous.headers['www-authenticate'] || '', /^Bearer /);
  assert.match(
    anonymous.headers['content-security-policy'] || '',
    /default-src 'self'/,
  );

  const wrong = await rawRequest(origin, '/api/bundle', 'GET', {
    Authorization: 'Bearer wrong',
  });
  assert.equal(wrong.status, 401);

  const bearer = await rawRequest(origin, '/api/bundle', 'GET', {
    Authorization: 'Bearer s3cret',
  });
  assert.equal(bearer.status, 200);
  assert.equal(JSON.parse(bearer.body.toString('utf8')).appName, 'DocAtlas');

  const page = await rawRequest(origin, '/?token=s3cret');
  assert.equal(page.status, 302);
  assert.equal(page.headers.location, '/');
  const setCookie = Array.isArray(page.headers['set-cookie'])
    ? page.headers['set-cookie'].join('\n')
    : String(page.headers['set-cookie'] || '');
  assert.match(setCookie, /docatlas_token=s3cret/);
  assert.match(setCookie, /HttpOnly/);
  assert.doesNotMatch(page.headers.location || '', /s3cret/);

  const cookieHeader = setCookie.split(';')[0];
  const withCookie = await rawRequest(origin, '/api/bundle', 'GET', {
    Cookie: cookieHeader,
  });
  assert.equal(withCookie.status, 200);

  const documentWithCookie = await rawRequest(
    origin,
    '/api/document/README.md',
    'GET',
    { Cookie: cookieHeader },
  );
  assert.equal(documentWithCookie.status, 200);
  assert.match(
    JSON.parse(documentWithCookie.body.toString('utf8')).content,
    /Корень/,
  );

  const apiWithQueryToken = await rawRequest(
    origin,
    '/api/bundle?token=s3cret',
  );
  assert.equal(apiWithQueryToken.status, 200);
  const queryCookie = Array.isArray(apiWithQueryToken.headers['set-cookie'])
    ? apiWithQueryToken.headers['set-cookie'].join('\n')
    : String(apiWithQueryToken.headers['set-cookie'] || '');
  assert.match(queryCookie, /docatlas_token=s3cret/);

  const fileWithoutToken = await rawRequest(origin, '/files/LICENSE');
  assert.equal(fileWithoutToken.status, 401);
  const fileWithToken = await rawRequest(origin, '/files/LICENSE', 'GET', {
    Authorization: 'Bearer s3cret',
  });
  assert.equal(fileWithToken.status, 200);
});

test('SSE сообщает об изменении документов после события ready', async (t) => {
  const { root, origin } = await makeFixture(t, {
    liveReloadIntervalMs: 50,
  });
  const url = new URL(origin);
  const events = [];
  let buffer = '';
  const response = await new Promise((resolve, reject) => {
    const request = http.request(
      {
        host: url.hostname,
        port: url.port,
        path: '/api/events',
        method: 'GET',
      },
      (res) => {
        assert.equal(res.statusCode, 200);
        assert.match(
          res.headers['content-type'] || '',
          /text\/event-stream/,
        );
        res.setEncoding('utf8');
        res.on('data', (chunk) => {
          buffer += chunk;
          while (buffer.includes('\n\n')) {
            const end = buffer.indexOf('\n\n');
            const block = buffer.slice(0, end);
            buffer = buffer.slice(end + 2);
            const eventName = /event: (.+)/.exec(block)?.[1];
            const data = /data: (.+)/.exec(block)?.[1];
            if (eventName) {
              events.push({
                event: eventName,
                data: data ? JSON.parse(data) : null,
              });
            }
          }
        });
        resolve({ request, response: res });
      },
    );
    request.once('error', reject);
    request.end();
  });
  t.after(() => {
    response.request.destroy();
    response.response.destroy();
  });

  const deadline = Date.now() + 4000;
  while (events.length === 0 && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  assert.equal(events[0]?.event, 'ready');
  assert.equal(events[0].data.intervalMs, 50);

  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    '# Гайд\n\nИзменённый текст гайда.\n',
    'utf8',
  );
  while (
    !events.some((item) => item.event === 'reload') &&
    Date.now() < deadline
  ) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  const reload = events.find((item) => item.event === 'reload');
  assert.ok(reload, `Нет события reload: ${JSON.stringify(events)}`);
  assert.equal(typeof reload.data.generatedAt, 'string');

  response.request.destroy();
  response.response.destroy();
});
