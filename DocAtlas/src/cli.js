import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  APP_NAME,
  CLI_NAME,
  DEFAULT_HOST,
  DEFAULT_PORT,
  DIAGNOSTICS_CONTRACT,
  VERSION,
} from './brand.js';
import { computeDiagnostics } from './diagnostics.js';
import { discoverDocuments, readDocuments } from './discovery.js';
import { createDocAtlasServer } from './server.js';

function usage() {
  return [
    `${APP_NAME}: локальный просмотр Markdown-документации`,
    '',
    `Использование: ${CLI_NAME} [путь] [--host HOST] [--port PORT] [--all] [--no-open] [--token TOKEN] [-d|--detach] [--diagnostics]`,
    '',
    'Аргументы:',
    '  путь          папка проекта или путь к стартовому Markdown; по умолчанию текущая папка',
    `  --host HOST   адрес прослушивания; по умолчанию ${DEFAULT_HOST}`,
    `  --port PORT   порт; по умолчанию ${DEFAULT_PORT}`,
    '  --all         показывать все .md, а не только достижимые от README.md',
    '  --no-open     не открывать браузер',
    '  -d, --detach  запустить сервер в фоне и выйти',
    '  --token TOKEN требовать токен доступа к серверу',
    '  --diagnostics напечатать JSON-отчёт диагностики для CI',
    '  -h, --help    показать справку',
    '  -v, --version показать версию',
    '',
    'Примеры:',
    `  ${CLI_NAME}`,
    `  ${CLI_NAME} docs/README.md`,
    `  ${CLI_NAME} /path/to/repo --port 8766`,
    `  ${CLI_NAME} --host 0.0.0.0 --port 8765 --no-open --token secret`,
    `  ${CLI_NAME} . --host 0.0.0.0 --no-open --token secret -d`,
    `  ${CLI_NAME} --diagnostics .`,
  ].join('\n');
}

function parsePort(rawValue) {
  if (!/^\d+$/.test(rawValue)) {
    throw new Error(`Некорректный порт: ${rawValue}`);
  }
  const port = Number(rawValue);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Порт должен быть в диапазоне 1..65535: ${rawValue}`);
  }
  return port;
}

export function parseArguments(argv) {
  const options = {
    path: null,
    host: DEFAULT_HOST,
    port: DEFAULT_PORT,
    all: false,
    open: true,
    token: null,
    detach: false,
    diagnostics: false,
    help: false,
    version: false,
  };
  let positionalSeen = false;
  for (let index = 0; index < argv.length; index += 1) {
    const argument = argv[index];
    if (argument === '--') {
      const rest = argv.slice(index + 1);
      if (rest.length > 1 || (rest.length === 1 && positionalSeen)) {
        throw new Error('Можно указать только один путь');
      }
      if (rest.length === 1) {
        options.path = rest[0];
        positionalSeen = true;
      }
      break;
    }
    if (argument === '-h' || argument === '--help') {
      options.help = true;
      continue;
    }
    if (argument === '-v' || argument === '--version') {
      options.version = true;
      continue;
    }
    if (argument === '--all') {
      options.all = true;
      continue;
    }
    if (argument === '--no-open') {
      options.open = false;
      continue;
    }
    if (argument === '-d' || argument === '--detach') {
      options.detach = true;
      continue;
    }
    if (argument === '--diagnostics') {
      options.diagnostics = true;
      continue;
    }
    if (argument === '--host' || argument.startsWith('--host=')) {
      const value =
        argument === '--host' ? argv[++index] : argument.slice('--host='.length);
      if (!value) {
        throw new Error('Флаг --host требует значение');
      }
      options.host = value;
      continue;
    }
    if (argument === '--port' || argument.startsWith('--port=')) {
      const value =
        argument === '--port' ? argv[++index] : argument.slice('--port='.length);
      if (!value) {
        throw new Error('Флаг --port требует значение');
      }
      options.port = parsePort(value);
      continue;
    }
    if (argument === '--token' || argument.startsWith('--token=')) {
      const value =
        argument === '--token'
          ? argv[++index]
          : argument.slice('--token='.length);
      if (!value) {
        throw new Error('Флаг --token требует значение');
      }
      options.token = value;
      continue;
    }
    if (argument.startsWith('-')) {
      throw new Error(`Неизвестный флаг: ${argument}`);
    }
    if (positionalSeen) {
      throw new Error('Можно указать только один путь');
    }
    options.path = argument;
    positionalSeen = true;
  }
  if (options.detach && options.diagnostics) {
    throw new Error('Флаги --detach и --diagnostics несовместимы');
  }
  return options;
}

function formatHost(host) {
  if (host.includes(':') && !host.startsWith('[')) {
    return `[${host}]`;
  }
  return host;
}

function buildUrl(host, port) {
  const normalized = host === '0.0.0.0' || host === '::' ? '127.0.0.1' : host;
  return `http://${formatHost(normalized)}:${port}/`;
}

function canOpenBrowser() {
  if (process.platform === 'darwin' || process.platform === 'win32') {
    return true;
  }
  return Boolean(
    process.env.DISPLAY || process.env.WAYLAND_DISPLAY || process.env.BROWSER,
  );
}

function openBrowser(url) {
  if (!canOpenBrowser()) {
    return;
  }
  let command;
  let args;
  if (process.platform === 'darwin') {
    command = 'open';
    args = [url];
  } else if (process.platform === 'win32') {
    command = 'cmd';
    args = ['/c', 'start', '', url];
  } else {
    command = 'xdg-open';
    args = [url];
  }
  try {
    const child = spawn(command, args, {
      detached: true,
      stdio: 'ignore',
    });
    child.on('error', () => {});
    child.unref();
  } catch {
    // Браузер необязателен: ошибка открытия не должна останавливать сервер.
  }
}

const MAIN_SCRIPT = fileURLToPath(new URL('./main.js', import.meta.url));

function detachArguments(argv) {
  const result = [];
  let positionalEnded = false;
  for (const argument of argv) {
    if (positionalEnded) {
      result.push(argument);
    } else if (argument === '--') {
      positionalEnded = true;
      result.push(argument);
    } else if (argument !== '-d' && argument !== '--detach') {
      result.push(argument);
    }
  }
  return result;
}

function formatServerError(error, options) {
  if (error && error.code === 'EADDRINUSE') {
    const suggestedPort = options.port < 65535 ? options.port + 1 : 8765;
    return (
      `Порт ${options.port} уже занят. Укажите другой порт: ` +
      `${CLI_NAME} --port ${suggestedPort}`
    );
  }
  if (error && error.code === 'EACCES') {
    return `Нет доступа к адресу ${options.host}:${options.port}: ${error.message}`;
  }
  return `Не удалось запустить сервер: ${
    error instanceof Error ? error.message : String(error)
  }`;
}

function notifyParent(message) {
  if (!process.send || !process.connected) {
    return;
  }
  try {
    process.send(message, () => {
      try {
        process.disconnect();
      } catch {
        // Родитель уже закрыл канал.
      }
    });
  } catch {
    // Канал уже закрыт.
  }
}

async function runDetached(argv, options) {
  const logDir = fs.mkdtempSync(path.join(os.tmpdir(), 'docatlas-'));
  const logPath = path.join(logDir, 'docatlas.log');
  const logFd = fs.openSync(logPath, 'a', 0o600);
  let child;
  try {
    child = spawn(process.execPath, [MAIN_SCRIPT, ...detachArguments(argv)], {
      cwd: process.cwd(),
      detached: true,
      stdio: ['ignore', logFd, logFd, 'ipc'],
    });
  } catch (error) {
    fs.closeSync(logFd);
    process.stderr.write(
      `Не удалось запустить фоновый сервер: ${
        error instanceof Error ? error.message : String(error)
      }\n`,
    );
    return 1;
  }
  fs.closeSync(logFd);

  return await new Promise((resolve) => {
    let settled = false;
    let timer = null;
    const settle = (code) => {
      if (settled) {
        return;
      }
      settled = true;
      if (timer) {
        clearTimeout(timer);
      }
      child.removeAllListeners('message');
      child.removeAllListeners('error');
      child.removeAllListeners('exit');
      resolve(code);
    };
    timer = setTimeout(() => {
      process.stderr.write(
        `Фоновый сервер не сообщил о готовности за 15 секунд. Лог: ${logPath}\n`,
      );
      try {
        child.kill('SIGTERM');
      } catch {
        // Процесс уже завершился.
      }
      settle(1);
    }, 15000);
    child.on('message', (message) => {
      if (!message || typeof message !== 'object') {
        return;
      }
      if (message.type === 'ready') {
        const lines = Array.isArray(message.lines) ? message.lines : [];
        process.stdout.write(
          [
            ...lines,
            `Фоновый процесс: PID ${child.pid}`,
            `Лог: ${logPath}`,
          ].join('\n') + '\n',
        );
        try {
          child.disconnect();
        } catch {
          // Канал уже закрыт.
        }
        child.unref();
        settle(0);
      } else if (message.type === 'error') {
        process.stderr.write(
          `${String(message.message || 'Не удалось запустить сервер')}\n`,
        );
        settle(1);
      }
    });
    child.on('error', (error) => {
      process.stderr.write(
        `Не удалось запустить фоновый сервер: ${
          error instanceof Error ? error.message : String(error)
        }\n`,
      );
      settle(1);
    });
    child.on('exit', (code, signal) => {
      if (settled) {
        return;
      }
      process.stderr.write(
        `Фоновый сервер завершился до запуска (код ${
          code ?? 'нет'
        }, сигнал ${signal ?? 'нет'}). Лог: ${logPath}\n`,
      );
      settle(1);
    });
  });
}

async function runDiagnosticsMode(root, { all, homeDocument }) {
  const discovery = await discoverDocuments(root, { all, homeDocument });
  const documents = await readDocuments(discovery.root, discovery.documents);
  const data = await computeDiagnostics({
    rootReal: fs.realpathSync(discovery.root),
    documents,
    homeDocument: discovery.homeDocument,
  });
  const payload = {
    contract: DIAGNOSTICS_CONTRACT,
    status: 'ready',
    generatedAt: data.generatedAt,
    data,
  };
  process.stdout.write(`${JSON.stringify(payload)}\n`);
  return data.summary.errors > 0 ? 1 : 0;
}

function resolveProjectPath(rawPath) {
  const target = path.resolve(rawPath || '.');
  let stat;
  try {
    stat = fs.statSync(target);
  } catch {
    process.stderr.write(`Папка не найдена: ${target}\n`);
    return null;
  }
  if (stat.isDirectory()) {
    return { root: target, homeDocument: null };
  }
  if (!stat.isFile() || !target.toLowerCase().endsWith('.md')) {
    process.stderr.write(`Ожидалась папка или Markdown-файл: ${target}\n`);
    return null;
  }
  const cwd = path.resolve(process.cwd());
  const relativeToCwd = path.relative(cwd, target);
  const insideCwd =
    relativeToCwd === '' ||
    (!relativeToCwd.startsWith('..') && !path.isAbsolute(relativeToCwd));
  if (insideCwd) {
    return {
      root: cwd,
      homeDocument: relativeToCwd.split(path.sep).join('/'),
    };
  }
  return {
    root: path.dirname(target),
    homeDocument: path.basename(target),
  };
}

export async function runCli(argv) {
  let options;
  try {
    options = parseArguments(argv);
  } catch (error) {
    process.stderr.write(
      `${error instanceof Error ? error.message : String(error)}\n\n${usage()}\n`,
    );
    return 1;
  }
  if (options.help) {
    process.stdout.write(`${usage()}\n`);
    return 0;
  }
  if (options.version) {
    process.stdout.write(`${APP_NAME} ${VERSION}\n`);
    return 0;
  }

  const project = resolveProjectPath(options.path);
  if (!project) {
    return 1;
  }
  const { root, homeDocument } = project;

  if (options.diagnostics) {
    try {
      return await runDiagnosticsMode(root, {
        all: options.all,
        homeDocument,
      });
    } catch (error) {
      process.stderr.write(
        `Не удалось выполнить диагностику: ${
          error instanceof Error ? error.message : String(error)
        }\n`,
      );
      return 2;
    }
  }

  if (options.detach) {
    return await runDetached(argv, options);
  }

  let server;
  try {
    server = createDocAtlasServer({
      root,
      all: options.all,
      token: options.token,
      homeDocument,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    process.stderr.write(`${message}\n`);
    notifyParent({ type: 'error', message });
    return 1;
  }

  return await new Promise((resolve) => {
    let settled = false;
    const finish = (code) => {
      if (!settled) {
        settled = true;
        resolve(code);
      }
    };

    server.once('close', () => finish(0));

    server.on('error', (error) => {
      const message = formatServerError(error, options);
      process.stderr.write(`${message}\n`);
      notifyParent({ type: 'error', message });
      finish(1);
    });

    server.listen(options.port, options.host, () => {
      const address = server.address();
      const actualPort =
        address && typeof address === 'object' ? address.port : options.port;
      const tokenQuery = options.token
        ? `?token=${encodeURIComponent(options.token)}`
        : '';
      const localUrl = `${buildUrl(options.host, actualPort)}${tokenQuery}`;
      const lines = [
        `${APP_NAME} запущен: ${localUrl}`,
        `Корень: ${root}`,
      ];
      if (options.host === '0.0.0.0' || options.host === '::') {
        lines.push(
          `Удалённый доступ: http://<IP-сервера>:${actualPort}/${tokenQuery}`,
        );
      }
      if (options.token) {
        lines.push('Доступ защищён токеном из --token.');
      }
      process.stdout.write(`${lines.join('\n')}\n`);
      notifyParent({ type: 'ready', lines });
      if (options.open) {
        openBrowser(localUrl);
      }
      const shutdown = () => {
        server.shutdown();
      };
      process.once('SIGINT', shutdown);
      process.once('SIGTERM', shutdown);
    });
  });
}
