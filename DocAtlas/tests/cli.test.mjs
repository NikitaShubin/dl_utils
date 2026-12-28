import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fsp from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { DEFAULT_PORT } from '../src/brand.js';
import { parseArguments } from '../src/cli.js';
import { startDocAtlasServer } from './helpers/docatlas.mjs';

const DOCATLAS_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
);
const DOCATLAS_BIN = path.join(DOCATLAS_DIR, 'docatlas');

test('разбор аргументов CLI и ошибки флагов', () => {
  assert.deepEqual(parseArguments([]), {
    path: null,
    host: '0.0.0.0',
    port: DEFAULT_PORT,
    all: false,
    open: false,
    token: null,
    detach: false,
    diagnostics: false,
    help: false,
    version: false,
  });
  assert.deepEqual(
    parseArguments([
      '--host=0.0.0.0',
      '--port',
      '9000',
      '--all',
      '--open',
      '--token',
      'secret',
      '-d',
      'docs',
    ]),
    {
      path: 'docs',
      host: '0.0.0.0',
      port: 9000,
      all: true,
      open: true,
      token: 'secret',
      detach: true,
      diagnostics: false,
      help: false,
      version: false,
    },
  );
  assert.equal(parseArguments(['docs', '--all']).path, 'docs');
  assert.equal(parseArguments(['--detach']).detach, true);
  assert.equal(parseArguments(['--diagnostics']).diagnostics, true);
  assert.throws(
    () => parseArguments(['--detach', '--diagnostics']),
    /несовместимы/,
  );
  assert.throws(() => parseArguments(['--no-open']), /Неизвестный флаг/);
  assert.throws(() => parseArguments(['--token']), /требует значение/);
  assert.throws(() => parseArguments(['--port', '0']), /диапазоне 1\.\.65535/);
  assert.throws(() => parseArguments(['--port', 'abc']), /Некорректный порт/);
  assert.throws(() => parseArguments(['--unknown']), /Неизвестный флаг/);
  assert.throws(() => parseArguments(['a', 'b']), /только один путь/);
  assert.throws(() => parseArguments(['--host']), /требует значение/);
});

function runCli(args, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(DOCATLAS_BIN, args, {
      cwd: options.cwd || DOCATLAS_DIR,
      env: { ...process.env, ...(options.env || {}) },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8');
    });
    child.on('error', reject);
    child.on('close', (code, signal) => resolve({ code, signal, stdout, stderr }));
  });
}

async function getFreePort() {
  const probe = net.createServer();
  await new Promise((resolve, reject) => {
    probe.once('error', reject);
    probe.listen(0, '127.0.0.1', resolve);
  });
  const port = probe.address().port;
  await new Promise((resolve, reject) => {
    probe.close((error) => (error ? reject(error) : resolve()));
  });
  return port;
}

async function waitForExit(pid, timeoutMs = 3000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      process.kill(pid, 0);
    } catch (error) {
      if (error?.code === 'ESRCH') {
        return;
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  throw new Error(`Процесс ${pid} не завершился`);
}

test('CLI печатает справку и версию', async () => {
  const help = await runCli(['--help']);
  assert.equal(help.code, 0);
  assert.match(help.stdout, /Использование: docatlas .*\[путь\]$/m);
  assert.match(help.stdout, /--open/);
  assert.doesNotMatch(help.stdout, /--no-open/);
  assert.match(help.stdout, /-d, --detach/);

  const version = await runCli(['--version']);
  assert.equal(version.code, 0);
  assert.equal(version.stdout.trim(), 'DocAtlas 0.1.0');
});

test('CLI сообщает, если Node.js не найден в PATH', async (t) => {
  const emptyPath = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-no-node-'));
  t.after(() => fsp.rm(emptyPath, { recursive: true, force: true }));
  const result = await runCli(['--help'], { env: { PATH: emptyPath } });
  assert.equal(result.code, 127);
  assert.equal(result.stdout, '');
  assert.match(result.stderr, /DocAtlas: не найден Node\.js/);
  assert.match(result.stderr, /версия 18 или новее/);
  assert.match(result.stderr, /добавьте команду node в PATH/);
});

test('CLI сообщает о занятом порте и предлагает --port', async (t) => {
  const blocker = net.createServer();
  await new Promise((resolve, reject) => {
    blocker.once('error', reject);
    blocker.listen(0, '127.0.0.1', resolve);
  });
  t.after(
    () =>
      new Promise((resolve) => {
        blocker.close(() => resolve());
      }),
  );
  const port = blocker.address().port;
  const result = await runCli(['--port', String(port)]);
  assert.equal(result.code, 1);
  assert.match(result.stderr, new RegExp(`Порт ${port} уже занят`));
  assert.match(result.stderr, /--port/);
});

test('CLI обслуживает папку без git и корректно завершается по SIGTERM', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-cli-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.mkdir(path.join(root, 'docs'));
  await fsp.writeFile(
    path.join(root, 'README.md'),
    '# Привет\n\n[Страница](docs/page.md)\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'page.md'),
    '# Страница\n\nТекст.\n',
    'utf8',
  );

  const probe = net.createServer();
  await new Promise((resolve) => probe.listen(0, '127.0.0.1', resolve));
  const port = probe.address().port;
  await new Promise((resolve) => probe.close(resolve));

  const child = spawn(
    DOCATLAS_BIN,
    ['--port', String(port), root],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );
  t.after(() => {
    if (!child.killed) {
      child.kill('SIGKILL');
    }
  });

  let stdout = '';
  let stderr = '';
  child.stderr.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });
  const started = await new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`Сервер не запустился: ${stderr}`)),
      10000,
    );
    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
      if (stdout.includes('DocAtlas запущен')) {
        clearTimeout(timer);
        resolve(stdout);
      }
    });
    child.on('error', (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Сервер завершился раньше времени: код ${code}, ${stderr}`));
    });
  });
  assert.match(started, /Удалённый доступ: http:\/\/<IP-сервера>:/);

  const response = await fetch(`http://127.0.0.1:${port}/api/bundle`);
  assert.equal(response.status, 200);
  const bundle = await response.json();
  assert.equal(bundle.mode, 'filesystem');
  assert.deepEqual(
    bundle.documents.map((document) => document.path),
    ['README.md', 'docs/page.md'],
  );

  const exited = new Promise((resolve) => child.once('exit', (code) => resolve(code)));
  child.kill('SIGTERM');
  assert.equal(await exited, 0);
});

test('CLI -d запускает сервер в фоне и переживает выход родителя', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-detach-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.writeFile(path.join(root, 'README.md'), '# Фон\n\nТекст.\n', 'utf8');
  const port = await getFreePort();
  const result = await runCli(
    ['--port', String(port), '-d'],
    { cwd: root },
  );
  assert.equal(result.code, 0, result.stderr);
  assert.match(result.stdout, /Удалённый доступ: http:\/\/<IP-сервера>:/);
  const pidMatch = /Фоновый процесс: PID (\d+)/.exec(result.stdout);
  assert.ok(pidMatch, result.stdout);
  const pid = Number(pidMatch[1]);
  const logMatch = /^Лог: (.+)$/m.exec(result.stdout);
  assert.ok(logMatch, result.stdout);
  const logPath = logMatch[1];
  t.after(async () => {
    try {
      process.kill(pid, 'SIGKILL');
    } catch {
      // Процесс уже завершился.
    }
    await fsp.rm(path.dirname(logPath), { recursive: true, force: true });
  });

  const response = await fetch(`http://127.0.0.1:${port}/api/bundle`);
  assert.equal(response.status, 200);
  const bundle = await response.json();
  assert.equal(bundle.appName, 'DocAtlas');
  const log = await fsp.readFile(logPath, 'utf8');
  assert.match(log, /DocAtlas запущен/);

  const stop = await fetch(`http://127.0.0.1:${port}/api/shutdown`, {
    method: 'POST',
  });
  assert.equal(stop.status, 200);
  await waitForExit(pid);
});

test('CLI --detach сообщает о занятом порте', async (t) => {
  const blocker = net.createServer();
  await new Promise((resolve, reject) => {
    blocker.once('error', reject);
    blocker.listen(0, '127.0.0.1', resolve);
  });
  t.after(
    () =>
      new Promise((resolve) => {
        blocker.close(() => resolve());
      }),
  );
  const port = blocker.address().port;
  const result = await runCli(['--port', String(port), '--detach']);
  assert.equal(result.code, 1);
  assert.match(result.stderr, new RegExp(`Порт ${port} уже занят`));
  assert.match(result.stderr, /--port/);
});

test('CLI --diagnostics без пути берёт текущую папку, а с README-файлом строит ветку от него', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-cli-readme-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.mkdir(path.join(root, 'docs'), { recursive: true });
  await fsp.writeFile(
    path.join(root, 'README.md'),
    '# Корень\n\n[Корневой раздел](root-only.md)\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'root-only.md'),
    '# Корневой раздел\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'README.md'),
    '# Документация\n\n[Руководство](guide.md)\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'guide.md'),
    '# Руководство\n',
    'utf8',
  );
  await fsp.writeFile(
    path.join(root, 'docs', 'other.md'),
    '# Другое\n',
    'utf8',
  );

  const fromCwd = await runCli(['--diagnostics'], { cwd: root });
  assert.equal(fromCwd.code, 0, fromCwd.stderr);
  assert.deepEqual(
    Object.keys(JSON.parse(fromCwd.stdout).data.documents).sort(),
    ['README.md', 'root-only.md'],
  );

  const fromReadme = await runCli(['--diagnostics', 'docs/README.md'], {
    cwd: root,
  });
  assert.equal(fromReadme.code, 0, fromReadme.stderr);
  assert.deepEqual(
    Object.keys(JSON.parse(fromReadme.stdout).data.documents).sort(),
    ['docs/README.md', 'docs/guide.md'],
  );
});

test('CLI --diagnostics печатает JSON и код возврата зависит от проблем', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-diag-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));

  await fsp.writeFile(path.join(root, 'README.md'), '# Корень\n\nТекст.\n', 'utf8');
  const clean = await runCli(['--diagnostics', root]);
  assert.equal(clean.code, 0, clean.stderr);
  assert.equal(clean.stderr, '');
  const cleanPayload = JSON.parse(clean.stdout);
  assert.equal(cleanPayload.contract, 'docatlas.diagnostics/v1');
  assert.equal(cleanPayload.status, 'ready');
  assert.equal(typeof cleanPayload.generatedAt, 'string');
  assert.equal(cleanPayload.data.summary.documents, 1);
  assert.equal(cleanPayload.data.summary.issues, 0);
  assert.deepEqual(cleanPayload.data.issues, []);

  await fsp.writeFile(
    path.join(root, 'README.md'),
    '# Корень\n\n[Битая ссылка](missing.md) и TODO: дописать.\n',
    'utf8',
  );
  const broken = await runCli(['--diagnostics', root]);
  assert.equal(broken.code, 1);
  const brokenPayload = JSON.parse(broken.stdout);
  assert.equal(brokenPayload.contract, 'docatlas.diagnostics/v1');
  assert.ok(brokenPayload.data.summary.issues > 0);
  assert.ok(brokenPayload.data.summary.errors > 0);
  assert.ok(brokenPayload.data.issues.some((issue) => issue.kind === 'broken-link'));
  assert.ok(brokenPayload.data.issues.some((issue) => issue.kind === 'todo'));
});

test('CLI --diagnostics считает stale-code предупреждением и возвращает 0', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-cli-warning-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.mkdir(path.join(root, 'src'), { recursive: true });
  await fsp.writeFile(path.join(root, 'src', 'keep.py'), 'VALUE = 1\n', 'utf8');
  await fsp.writeFile(
    path.join(root, 'README.md'),
    [
      '# Корень',
      '',
      '```python',
      'load("src/keep.py")',
      'load("src/missing.py")',
      '```',
      '',
    ].join('\n'),
    'utf8',
  );
  const result = await runCli(['--diagnostics', root]);
  assert.equal(result.code, 0, result.stderr);
  const payload = JSON.parse(result.stdout);
  assert.equal(payload.data.summary.errors, 0);
  assert.equal(payload.data.summary.warnings, 1);
  assert.equal(payload.data.summary.issues, 1);
  const stale = payload.data.issues.filter((issue) => issue.kind === 'stale-code');
  assert.equal(stale.length, 1);
  assert.equal(stale[0].severity, 'warning');
});

test('CLI --token требует токен для API и печатает адрес с токеном', async (t) => {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'docatlas-token-cli-'));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  await fsp.writeFile(path.join(root, 'README.md'), '# Закрыто\n', 'utf8');
  const server = await startDocAtlasServer(root, ['--token', 'top-secret'], t);
  assert.match(server.stdout(), /top-secret/);
  assert.match(server.stdout(), /Доступ защищён токеном/);

  const anonymous = await fetch(`${server.origin}/api/bundle`);
  assert.equal(anonymous.status, 401);
  assert.match(anonymous.headers.get('www-authenticate'), /^Bearer /);

  const authorized = await fetch(`${server.origin}/api/bundle`, {
    headers: { Authorization: 'Bearer top-secret' },
  });
  assert.equal(authorized.status, 200);
  assert.equal((await authorized.json()).appName, 'DocAtlas');
});
