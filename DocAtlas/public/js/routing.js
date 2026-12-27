export function encodePathSegments(path) {
  return path
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/');
}

export function normalizeContentPath(input) {
  const parts = String(input).replace(/\\/g, '/').split('/');
  const stack = [];
  for (const part of parts) {
    if (!part || part === '.') {
      continue;
    }
    if (part === '..') {
      if (stack.length === 0) {
        return null;
      }
      stack.pop();
      continue;
    }
    stack.push(part);
  }
  return stack.join('/');
}

function decodeHash(value) {
  if (!value) {
    return '';
  }
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export function buildDocUrl(docPath, anchor = '') {
  const base = `/doc/${encodePathSegments(docPath)}`;
  return anchor ? `${base}#${encodeURIComponent(anchor)}` : base;
}

export function buildFileUrl(filePath, anchor = '') {
  const base = `/files/${encodePathSegments(filePath)}`;
  return anchor ? `${base}#${encodeURIComponent(anchor)}` : base;
}

export function resolveContentTarget(docPath, href) {
  if (!href) {
    return { kind: 'invalid' };
  }
  if (href.startsWith('#')) {
    return { kind: 'anchor', anchor: decodeHash(href.slice(1)) };
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(href) || href.startsWith('//')) {
    return { kind: 'external' };
  }
  const hashIndex = href.indexOf('#');
  const beforeHash = hashIndex >= 0 ? href.slice(0, hashIndex) : href;
  const anchor = hashIndex >= 0 ? decodeHash(href.slice(hashIndex + 1)) : '';
  const queryIndex = beforeHash.indexOf('?');
  const rawPath = queryIndex >= 0 ? beforeHash.slice(0, queryIndex) : beforeHash;
  let decoded;
  try {
    decoded = decodeURIComponent(rawPath);
  } catch {
    decoded = rawPath;
  }
  decoded = decoded.replace(/\\/g, '/');
  let resolved;
  if (!decoded) {
    resolved = docPath;
  } else if (decoded.startsWith('/')) {
    resolved = normalizeContentPath(decoded.slice(1));
  } else {
    const directory = docPath.includes('/')
      ? docPath.slice(0, docPath.lastIndexOf('/'))
      : '';
    resolved = normalizeContentPath(
      directory ? `${directory}/${decoded}` : decoded,
    );
  }
  if (!resolved) {
    return { kind: 'invalid' };
  }
  if (resolved.toLowerCase().endsWith('.md')) {
    return { kind: 'document', path: resolved, anchor };
  }
  return { kind: 'file', path: resolved, anchor };
}

export function parseRoute(location, homeDocument) {
  const pathname = location.pathname;
  if (pathname.startsWith('/doc/') && pathname.length > '/doc/'.length) {
    const encoded = pathname.slice('/doc/'.length);
    let docPath;
    try {
      docPath = encoded
        .split('/')
        .map((segment) => decodeURIComponent(segment))
        .join('/');
    } catch {
      docPath = encoded;
    }
    const normalized = normalizeContentPath(docPath);
    return {
      docPath: normalized || docPath,
      anchor: decodeHash(location.hash.slice(1)),
      isRoot: false,
    };
  }
  return {
    docPath: homeDocument || null,
    anchor: decodeHash(location.hash.slice(1)),
    isRoot: true,
  };
}
