import crypto from 'node:crypto';
import zlib from 'node:zlib';

export const CONTENT_SECURITY_POLICY = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob: https: http:",
  "font-src 'self' data:",
  "connect-src 'self'",
  "worker-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "frame-ancestors 'none'",
  "form-action 'none'",
].join('; ');

const COMPRESSIBLE_MIME_PATTERN =
  /^(?:text\/|application\/(?:json|javascript|xml)|image\/svg\+xml)/i;

export function applySecurityHeaders(response) {
  response.setHeader('Content-Security-Policy', CONTENT_SECURITY_POLICY);
  response.setHeader('X-Content-Type-Options', 'nosniff');
  response.setHeader('Referrer-Policy', 'no-referrer');
  response.setHeader('X-Frame-Options', 'DENY');
  response.setHeader(
    'Permissions-Policy',
    'camera=(), microphone=(), geolocation=()',
  );
}

export function acceptsGzip(request) {
  const header = String(request?.headers?.['accept-encoding'] || '');
  for (const part of header.split(',')) {
    const [rawName, ...rawParams] = part.trim().toLowerCase().split(';');
    const name = rawName.trim();
    if (name !== 'gzip' && name !== '*') {
      continue;
    }
    let rejected = false;
    for (const param of rawParams) {
      const trimmed = param.trim();
      if (!trimmed.startsWith('q=')) {
        continue;
      }
      const quality = Number(trimmed.slice(2));
      if (Number.isFinite(quality) && quality <= 0) {
        rejected = true;
      }
    }
    if (!rejected) {
      return true;
    }
  }
  return false;
}

export function isCompressibleContentType(contentType) {
  return COMPRESSIBLE_MIME_PATTERN.test(String(contentType || ''));
}

export function etagForContent(content) {
  const hash = crypto
    .createHash('sha1')
    .update(Buffer.isBuffer(content) ? content : Buffer.from(String(content), 'utf8'))
    .digest('hex');
  return `"${hash}"`;
}

export function etagForStat(stat) {
  return `"${stat.size.toString(16)}-${Math.trunc(stat.mtimeMs).toString(16)}"`;
}

export function matchesEtag(ifNoneMatch, etag) {
  if (!ifNoneMatch || !etag) {
    return false;
  }
  const header = Array.isArray(ifNoneMatch)
    ? ifNoneMatch.join(',')
    : String(ifNoneMatch);
  for (const part of header.split(',')) {
    const value = part.trim();
    if (value === '*') {
      return true;
    }
    if (value.replace(/^W\//, '') === etag) {
      return true;
    }
  }
  return false;
}

export function sendBuffer(
  response,
  request,
  status,
  buffer,
  contentType,
  {
    headOnly = false,
    cacheControl = 'no-store',
    headers = {},
    compress = true,
  } = {},
) {
  const source = Buffer.isBuffer(buffer) ? buffer : Buffer.from(String(buffer));
  const compressible = isCompressibleContentType(contentType);
  const useGzip =
    compress && compressible && source.length >= 1024 && acceptsGzip(request);
  const body = useGzip ? zlib.gzipSync(source, { level: 6 }) : source;
  const responseHeaders = {
    'Content-Type': contentType,
    'Content-Length': body.length,
    'Cache-Control': cacheControl,
    ...headers,
  };
  if (compressible) {
    responseHeaders.Vary = 'Accept-Encoding';
  }
  if (useGzip) {
    responseHeaders['Content-Encoding'] = 'gzip';
  }
  response.writeHead(status, responseHeaders);
  if (headOnly) {
    response.end();
    return;
  }
  response.end(body);
}
