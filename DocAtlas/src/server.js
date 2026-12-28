import crypto from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

import { APP_NAME, DIAGNOSTICS_CONTRACT } from './brand.js';
import { computeDiagnostics } from './diagnostics.js';
import { discoverDocuments, readDocuments } from './discovery.js';
import {
  acceptsGzip,
  applySecurityHeaders,
  etagForContent,
  etagForStat,
  isCompressibleContentType,
  matchesEtag,
  sendBuffer,
} from './http-utils.js';

const PUBLIC_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
  'public',
);

const STATIC_MIME_TYPES = new Map([
  ['.css', 'text/css; charset=utf-8'],
  ['.html', 'text/html; charset=utf-8'],
  ['.ico', 'image/x-icon'],
  ['.js', 'text/javascript; charset=utf-8'],
  ['.json', 'application/json; charset=utf-8'],
  ['.mjs', 'text/javascript; charset=utf-8'],
  ['.png', 'image/png'],
  ['.svg', 'image/svg+xml'],
  ['.ttf', 'font/ttf'],
  ['.woff', 'font/woff'],
  ['.woff2', 'font/woff2'],
]);

const IMAGE_MIME_TYPES = new Map([
  ['.avif', 'image/avif'],
  ['.bmp', 'image/bmp'],
  ['.gif', 'image/gif'],
  ['.ico', 'image/x-icon'],
  ['.jpeg', 'image/jpeg'],
  ['.jpg', 'image/jpeg'],
  ['.png', 'image/png'],
  ['.svg', 'image/svg+xml'],
  ['.webp', 'image/webp'],
]);

const BINARY_EXTENSIONS = new Set([
  '.7z',
  '.avi',
  '.bin',
  '.bz2',
  '.dll',
  '.doc',
  '.docx',
  '.dylib',
  '.exe',
  '.flac',
  '.gz',
  '.mkv',
  '.mov',
  '.mp3',
  '.mp4',
  '.ogg',
  '.otf',
  '.pdf',
  '.ppt',
  '.pptx',
  '.rar',
  '.so',
  '.tar',
  '.ttf',
  '.wav',
  '.webm',
  '.woff',
  '.woff2',
  '.xls',
  '.xlsx',
  '.xz',
  '.zip',
]);

const TEXT_EXTENSIONS = new Set([
  '.bash',
  '.bib',
  '.c',
  '.cfg',
  '.conf',
  '.cpp',
  '.css',
  '.csv',
  '.dot',
  '.go',
  '.h',
  '.hpp',
  '.htm',
  '.html',
  '.ini',
  '.ipynb',
  '.java',
  '.js',
  '.json',
  '.jsx',
  '.less',
  '.lua',
  '.markdown',
  '.md',
  '.mjs',
  '.mmd',
  '.php',
  '.pl',
  '.py',
  '.rb',
  '.rs',
  '.scss',
  '.sh',
  '.sql',
  '.tex',
  '.toml',
  '.ts',
  '.tsv',
  '.tsx',
  '.txt',
  '.xml',
  '.yaml',
  '.yml',
  '.zsh',
]);

const AUTH_COOKIE_NAME = 'docatlas_token';

function sendJson(response, request, status, payload, options = {}) {
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  sendBuffer(response, request, status, body, 'application/json; charset=utf-8', {
    cacheControl: options.cacheControl || 'no-store',
    headers: options.headers || {},
    headOnly: options.headOnly,
  });
}

function sendText(response, request, status, text, options = {}) {
  sendBuffer(
    response,
    request,
    status,
    Buffer.from(text, 'utf8'),
    'text/plain; charset=utf-8',
    {
      cacheControl: options.cacheControl || 'no-store',
      headers: options.headers || {},
      headOnly: options.headOnly,
      compress: options.compress !== false,
    },
  );
}

function sendNotFound(response, request, message = 'Файл не найден', headOnly = false) {
  sendText(response, request, 404, message, { headOnly });
}

function safeRelativePath(rawPath) {
  if (!rawPath || rawPath.includes('\0') || rawPath.startsWith('/')) {
    return null;
  }
  const normalized = path.posix.normalize(rawPath);
  if (normalized === '..' || normalized.startsWith('../') || normalized === '.') {
    return null;
  }
  return normalized;
}

function isInside(parent, candidate) {
  const relative = path.relative(parent, candidate);
  return relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative);
}

function parseIntOption(value, fallback, min = 1) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric) || numeric < min) {
    return fallback;
  }
  return Math.round(numeric);
}

function tokensEqual(left, right) {
  const leftDigest = crypto.createHash('sha256').update(String(left)).digest();
  const rightDigest = crypto.createHash('sha256').update(String(right)).digest();
  return crypto.timingSafeEqual(leftDigest, rightDigest);
}

function parseCookies(header) {
  const result = new Map();
  for (const part of String(header || '').split(';')) {
    const index = part.indexOf('=');
    if (index <= 0) {
      continue;
    }
    const name = part.slice(0, index).trim();
    const rawValue = part.slice(index + 1).trim();
    try {
      result.set(name, decodeURIComponent(rawValue));
    } catch {
      result.set(name, rawValue);
    }
  }
  return result;
}

async function serveStaticFile(
  response,
  request,
  relativePath,
  method,
  compressionCache,
) {
  const safePath = safeRelativePath(relativePath);
  if (!safePath) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  const fullPath = path.resolve(PUBLIC_DIR, safePath);
  if (!isInside(PUBLIC_DIR, fullPath) || path.isAbsolute(relativePath)) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  let stat;
  try {
    stat = await fsp.stat(fullPath);
  } catch {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  if (!stat.isFile()) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  const extension = path.extname(fullPath).toLowerCase();
  const contentType =
    STATIC_MIME_TYPES.get(extension) || 'application/octet-stream';
  const etag = etagForStat(stat);
  if (matchesEtag(request.headers['if-none-match'], etag)) {
    response.writeHead(304, {
      ETag: etag,
      'Cache-Control': 'no-cache',
      Vary: 'Accept-Encoding',
    });
    response.end();
    return;
  }
  const compressible = isCompressibleContentType(contentType);
  const shouldGzip =
    compressible &&
    stat.size >= 1024 &&
    acceptsGzip(request);
  if (shouldGzip) {
    let entry = compressionCache.get(fullPath);
    if (!entry || entry.etag !== etag) {
      const source = await fsp.readFile(fullPath);
      entry = {
        etag,
        body: zlib.gzipSync(source, { level: 6 }),
      };
      compressionCache.set(fullPath, entry);
      if (compressionCache.size > 32) {
        const oldest = compressionCache.keys().next().value;
        compressionCache.delete(oldest);
      }
    }
    response.writeHead(200, {
      'Content-Type': contentType,
      'Content-Length': entry.body.length,
      'Content-Encoding': 'gzip',
      Vary: 'Accept-Encoding',
      ETag: etag,
      'Cache-Control': 'no-cache',
    });
    if (method === 'HEAD') {
      response.end();
      return;
    }
    response.end(entry.body);
    return;
  }
  const headers = {
    'Content-Type': contentType,
    'Content-Length': stat.size,
    ETag: etag,
    'Cache-Control': 'no-cache',
  };
  if (compressible) {
    headers.Vary = 'Accept-Encoding';
  }
  response.writeHead(200, headers);
  if (method === 'HEAD') {
    response.end();
    return;
  }
  fs.createReadStream(fullPath).pipe(response);
}

async function isProbablyTextFile(fullPath) {
  let handle;
  try {
    handle = await fsp.open(fullPath, 'r');
    const buffer = Buffer.alloc(8192);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
    const sample = buffer.subarray(0, bytesRead);
    if (sample.includes(0)) {
      return false;
    }
    new TextDecoder('utf-8', { fatal: true }).decode(sample, {
      stream: true,
    });
    return true;
  } catch {
    return false;
  } finally {
    await handle?.close().catch(() => {});
  }
}

function encodedFileName(value) {
  return encodeURIComponent(value).replace(/['()*]/g, (character) =>
    `%${character.charCodeAt(0).toString(16).toUpperCase()}`,
  );
}

async function serveContentFile(
  response,
  request,
  rootReal,
  relativePath,
  method,
) {
  const safePath = safeRelativePath(relativePath);
  if (!safePath) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  const fullPath = path.resolve(rootReal, safePath);
  if (!isInside(rootReal, fullPath)) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  let realPath;
  let stat;
  try {
    realPath = await fsp.realpath(fullPath);
    if (!isInside(rootReal, realPath)) {
      sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
      return;
    }
    stat = await fsp.stat(realPath);
  } catch {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  if (!stat.isFile()) {
    sendNotFound(response, request, 'Файл не найден', method === 'HEAD');
    return;
  }
  const extension = path.extname(realPath).toLowerCase();
  const headers = {
    'Cache-Control': 'no-cache',
    ETag: etagForStat(stat),
  };
  let contentType;
  if (IMAGE_MIME_TYPES.has(extension)) {
    contentType = IMAGE_MIME_TYPES.get(extension);
  } else if (
    TEXT_EXTENSIONS.has(extension) ||
    (!BINARY_EXTENSIONS.has(extension) &&
      (await isProbablyTextFile(realPath)))
  ) {
    contentType = 'text/plain; charset=utf-8';
  } else {
    contentType = 'application/octet-stream';
    const name = path.basename(realPath);
    headers['Content-Disposition'] =
      `attachment; filename="${name.replace(/["\\\r\n]/g, '_')}"; ` +
      `filename*=UTF-8''${encodedFileName(name)}`;
  }
  headers['Content-Type'] = contentType;
  if (matchesEtag(request.headers['if-none-match'], headers.ETag)) {
    response.writeHead(304, headers);
    response.end();
    return;
  }
  const compressible = isCompressibleContentType(contentType);
  const shouldGzip =
    compressible && stat.size >= 1024 && acceptsGzip(request);
  if (compressible) {
    headers.Vary = 'Accept-Encoding';
  }
  if (shouldGzip) {
    headers['Content-Encoding'] = 'gzip';
    response.writeHead(200, headers);
    if (method === 'HEAD') {
      response.end();
      return;
    }
    const stream = fs.createReadStream(realPath);
    stream.on('error', () => response.destroy());
    stream.pipe(zlib.createGzip({ level: 6 })).pipe(response);
    return;
  }
  headers['Content-Length'] = stat.size;
  response.writeHead(200, headers);
  if (method === 'HEAD') {
    response.end();
    return;
  }
  fs.createReadStream(realPath).pipe(response);
}

function unavailableDiagnosticsEnvelope() {
  return {
    contract: DIAGNOSTICS_CONTRACT,
    status: 'unavailable',
    reason: 'not-computed-in-mvp',
    generatedAt: null,
    data: null,
  };
}

export function createDocAtlasServer(options) {
  const requestedRoot = path.resolve(options.root);
  let rootReal;
  try {
    rootReal = fs.realpathSync(requestedRoot);
    if (!fs.statSync(rootReal).isDirectory()) {
      throw new Error('not a directory');
    }
  } catch {
    throw new Error(`Папка не найдена: ${requestedRoot}`);
  }
  const includeAll = Boolean(options.all);
  const homeDocument = options.homeDocument || null;
  const accessToken = options.token ? String(options.token) : null;
  const liveReloadIntervalMs = parseIntOption(
    options.liveReloadIntervalMs,
    1000,
    50,
  );
  const compressionCache = new Map();
  const sseClients = new Set();
  let pollTimer = null;
  let heartbeatTimer = null;
  let lastSignature = null;
  let signatureInFlight = false;
  let shutdownStarted = false;

  async function documentSnapshotSignature() {
    const discovery = await discoverDocuments(requestedRoot, {
      all: includeAll,
      homeDocument,
    });
    const entries = await Promise.all(
      discovery.documents.map(async (relativePath) => {
        const fullPath = path.resolve(discovery.root, relativePath);
        try {
          const stat = await fsp.stat(fullPath);
          return `${relativePath}:${Math.trunc(stat.mtimeMs)}:${stat.size}`;
        } catch {
          return `${relativePath}:missing`;
        }
      }),
    );
    return entries.join('|');
  }

  async function pollDocuments() {
    if (signatureInFlight || sseClients.size === 0) {
      return;
    }
    signatureInFlight = true;
    try {
      const signature = await documentSnapshotSignature();
      if (lastSignature === null) {
        lastSignature = signature;
        return;
      }
      if (signature !== lastSignature) {
        lastSignature = signature;
        const event = `event: reload\ndata: ${JSON.stringify({
          generatedAt: new Date().toISOString(),
        })}\n\n`;
        for (const client of sseClients) {
          client.write(event);
        }
      }
    } catch {
      // Ошибка опроса не должна закрывать уже открытые соединения.
    } finally {
      signatureInFlight = false;
    }
  }

  function startLiveReload() {
    if (pollTimer) {
      return;
    }
    if (lastSignature === null) {
      void documentSnapshotSignature()
        .then((signature) => {
          if (lastSignature === null) {
            lastSignature = signature;
          }
        })
        .catch(() => {});
    }
    pollTimer = setInterval(() => {
      void pollDocuments();
    }, liveReloadIntervalMs);
    pollTimer.unref?.();
    heartbeatTimer = setInterval(() => {
      for (const client of sseClients) {
        client.write(': ping\n\n');
      }
    }, 15000);
    heartbeatTimer.unref?.();
  }

  function stopLiveReload() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (heartbeatTimer) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
    lastSignature = null;
  }

  const server = http.createServer(async (request, response) => {
    applySecurityHeaders(response);
    const method = request.method || 'GET';
    const headOnly = method === 'HEAD';
    let url;
    try {
      url = new URL(request.url || '/', 'http://localhost');
    } catch {
      sendText(response, request, 400, 'Некорректный запрос');
      return;
    }
    let pathname;
    try {
      pathname = decodeURIComponent(url.pathname);
    } catch {
      sendText(response, request, 400, 'Некорректный путь');
      return;
    }
    const isShutdownEndpoint = pathname === '/api/shutdown';
    const methodAllowed =
      method === 'GET' ||
      method === 'HEAD' ||
      (isShutdownEndpoint && method === 'POST');
    if (!methodAllowed) {
      sendText(response, request, 405, 'Метод не поддерживается');
      return;
    }

    if (accessToken) {
      const authorization = String(request.headers.authorization || '');
      const bearerMatch = /^Bearer\s+(.+)$/i.exec(authorization);
      const cookieToken = parseCookies(request.headers.cookie).get(
        AUTH_COOKIE_NAME,
      );
      const queryToken = url.searchParams.get('token');
      const validHeader = Boolean(
        bearerMatch && tokensEqual(bearerMatch[1].trim(), accessToken),
      );
      const validCookie = Boolean(
        cookieToken && tokensEqual(cookieToken, accessToken),
      );
      const validQuery = Boolean(
        queryToken && tokensEqual(queryToken, accessToken),
      );
      if (validQuery) {
        response.setHeader(
          'Set-Cookie',
          `${AUTH_COOKIE_NAME}=${encodeURIComponent(
            accessToken,
          )}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000`,
        );
        const isApiOrAsset =
          pathname.startsWith('/api/') ||
          pathname.startsWith('/files/') ||
          pathname.startsWith('/assets/');
        if (!isApiOrAsset && !headOnly) {
          const redirectUrl = new URL(url.toString());
          redirectUrl.searchParams.delete('token');
          response.writeHead(302, {
            Location: `${redirectUrl.pathname}${redirectUrl.search}${redirectUrl.hash}`,
            'Cache-Control': 'no-store',
          });
          response.end();
          return;
        }
      } else if (!validHeader && !validCookie) {
        response.setHeader(
          'WWW-Authenticate',
          'Bearer realm="DocAtlas"',
        );
        sendText(response, request, 401, 'Требуется токен доступа', {
          headOnly,
        });
        return;
      }
    }

    if (isShutdownEndpoint) {
      if (method !== 'POST') {
        response.setHeader('Allow', 'POST');
        sendText(response, request, 405, 'Метод не поддерживается');
        return;
      }
      response.once('finish', () => {
        setImmediate(() => server.shutdown());
      });
      sendJson(
        response,
        request,
        200,
        { appName: APP_NAME, status: 'shutting-down' },
        { headers: { Connection: 'close' } },
      );
      return;
    }

    if (pathname === '/api/bundle') {
      try {
        const discovery = await discoverDocuments(requestedRoot, {
          all: includeAll,
          homeDocument,
        });
        const documents = await readDocuments(
          discovery.root,
          discovery.documents,
        );
        sendJson(
          response,
          request,
          200,
          {
            appName: APP_NAME,
            schemaVersion: 1,
            generatedAt: new Date().toISOString(),
            rootName: path.basename(discovery.root) || discovery.root,
            mode: discovery.mode,
            selection: discovery.selection,
            allMode: includeAll,
            homeDocument: discovery.homeDocument,
            documentCount: documents.length,
            documents: documents.map((document) => ({
              path: document.path,
              etag: etagForContent(document.content),
              size: document.size,
              mtimeMs: document.mtimeMs,
            })),
          },
          { headOnly },
        );
      } catch (error) {
        sendJson(
          response,
          request,
          500,
          { error: error instanceof Error ? error.message : String(error) },
          { headOnly },
        );
      }
      return;
    }

    if (pathname.startsWith('/api/document/')) {
      const relativePath = pathname.slice('/api/document/'.length);
      const safePath = safeRelativePath(relativePath);
      if (!safePath) {
        sendJson(
          response,
          request,
          404,
          { error: 'Документ не найден' },
          { headOnly },
        );
        return;
      }
      try {
        const discovery = await discoverDocuments(requestedRoot, {
          all: includeAll,
          homeDocument,
        });
        if (!discovery.documents.includes(safePath)) {
          sendJson(
            response,
            request,
            404,
            { error: 'Документ не найден' },
            { headOnly },
          );
          return;
        }
        const document = (
          await readDocuments(discovery.root, [safePath])
        )[0];
        if (!document || document.error) {
          sendJson(
            response,
            request,
            404,
            { error: 'Документ не найден' },
            { headOnly },
          );
          return;
        }
        const etag = etagForContent(document.content);
        if (matchesEtag(request.headers['if-none-match'], etag)) {
          response.writeHead(304, {
            ETag: etag,
            'Cache-Control': 'no-cache',
            Vary: 'Accept-Encoding',
          });
          response.end();
          return;
        }
        sendJson(
          response,
          request,
          200,
          {
            path: document.path,
            content: document.content,
            etag,
            mtimeMs: document.mtimeMs,
            size: document.size,
          },
          {
            headOnly,
            cacheControl: 'no-cache',
            headers: { ETag: etag },
          },
        );
      } catch (error) {
        sendJson(
          response,
          request,
          500,
          { error: error instanceof Error ? error.message : String(error) },
          { headOnly },
        );
      }
      return;
    }

    if (pathname === '/api/events') {
      if (lastSignature === null) {
        try {
          lastSignature = await documentSnapshotSignature();
        } catch {
          lastSignature = '';
        }
      }
      response.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no',
      });
      response.write('retry: 1000\n\n');
      response.write(
        `event: ready\ndata: ${JSON.stringify({
          intervalMs: liveReloadIntervalMs,
        })}\n\n`,
      );
      sseClients.add(response);
      startLiveReload();
      const cleanup = () => {
        sseClients.delete(response);
        if (sseClients.size === 0) {
          stopLiveReload();
        }
      };
      request.on('close', cleanup);
      response.on('close', cleanup);
      return;
    }

    if (pathname === '/api/diagnostics') {
      try {
        const discovery = await discoverDocuments(requestedRoot, {
          all: includeAll,
          homeDocument,
        });
        const documents = await readDocuments(
          discovery.root,
          discovery.documents,
        );
        const data = await computeDiagnostics({
          rootReal,
          documents,
          homeDocument: discovery.homeDocument,
        });
        sendJson(
          response,
          request,
          200,
          {
            contract: DIAGNOSTICS_CONTRACT,
            status: 'ready',
            generatedAt: data.generatedAt,
            data,
          },
          { headOnly },
        );
      } catch (error) {
        sendJson(
          response,
          request,
          200,
          {
            ...unavailableDiagnosticsEnvelope(),
            reason: 'computation-failed',
          },
          { headOnly },
        );
      }
      return;
    }

    if (pathname.startsWith('/files/')) {
      const relativePath = pathname.slice('/files/'.length);
      try {
        await serveContentFile(
          response,
          request,
          rootReal,
          relativePath,
          method,
        );
      } catch (error) {
        sendText(
          response,
          request,
          500,
          error instanceof Error ? error.message : 'Ошибка чтения файла',
          { headOnly },
        );
      }
      return;
    }

    if (pathname.startsWith('/assets/')) {
      const relativePath = pathname.slice('/assets/'.length);
      await serveStaticFile(
        response,
        request,
        relativePath,
        method,
        compressionCache,
      );
      return;
    }

    if (pathname === '/' || pathname === '/index.html' || pathname.startsWith('/doc/')) {
      await serveStaticFile(
        response,
        request,
        'index.html',
        method,
        compressionCache,
      );
      return;
    }

    sendNotFound(response, request, 'Страница не найдена', headOnly);
  });

  server.closeEventStreams = () => {
    for (const client of sseClients) {
      try {
        client.end();
      } catch {
        // Соединение уже закрыто.
      }
    }
    sseClients.clear();
    stopLiveReload();
  };

  server.shutdown = () => {
    if (shutdownStarted) {
      return;
    }
    shutdownStarted = true;
    server.closeEventStreams();
    if (server.listening) {
      server.close();
    }
    const timer = setTimeout(() => {
      server.closeAllConnections?.();
    }, 60);
    timer.unref?.();
  };

  server.on('close', () => {
    server.closeEventStreams();
  });

  return server;
}
