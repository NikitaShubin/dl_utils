function encodePathSegments(path) {
  return String(path)
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/');
}

async function readErrorMessage(response, fallback) {
  let message = fallback || `Сервер вернул код ${response.status}`;
  try {
    const payload = await response.json();
    if (payload && payload.error) {
      message = payload.error;
    }
  } catch {
    // Ответ не JSON: оставляем сообщение по коду.
  }
  return message;
}

export async function fetchBundle() {
  const response = await fetch('/api/bundle', {
    cache: 'no-store',
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    throw new Error(
      await readErrorMessage(
        response,
        `Сервер вернул код ${response.status}`,
      ),
    );
  }
  return response.json();
}

export async function requestShutdown() {
  const response = await fetch('/api/shutdown', {
    method: 'POST',
    cache: 'no-store',
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    throw new Error(
      await readErrorMessage(
        response,
        `Сервер вернул код ${response.status}`,
      ),
    );
  }
  return response.json();
}

export async function fetchDocument(docPath, options = {}) {
  const headers = { Accept: 'application/json' };
  if (options.etag) {
    headers['If-None-Match'] = options.etag;
  }
  const response = await fetch(
    `/api/document/${encodePathSegments(docPath)}`,
    {
      cache: 'no-store',
      headers,
    },
  );
  if (response.status === 304) {
    return {
      notModified: true,
      etag: response.headers.get('etag') || options.etag || null,
    };
  }
  if (!response.ok) {
    throw new Error(
      await readErrorMessage(
        response,
        `Не удалось загрузить ${docPath}: код ${response.status}`,
      ),
    );
  }
  return response.json();
}
