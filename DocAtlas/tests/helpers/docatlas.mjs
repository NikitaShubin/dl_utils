import { spawn } from 'node:child_process';
import fsp from 'node:fs/promises';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DOCATLAS_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
  '..',
);
export const DOCATLAS_BIN = path.join(DOCATLAS_DIR, 'docatlas');

export function getFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const port = server.address().port;
      server.close(() => resolve(port));
    });
  });
}

export async function makeTempDocs(t, prefix = 'docatlas-e2e-') {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), prefix));
  t.after(() => fsp.rm(root, { recursive: true, force: true }));
  return root;
}

export async function writeDocs(root, files) {
  for (const [relativePath, content] of Object.entries(files)) {
    const fullPath = path.join(root, relativePath);
    await fsp.mkdir(path.dirname(fullPath), { recursive: true });
    await fsp.writeFile(fullPath, content);
  }
}

export async function startDocAtlasServer(root, extraArgs = [], t) {
  const port = await getFreePort();
  const child = spawn(
    process.execPath,
    [DOCATLAS_BIN, root, '--port', String(port), '--no-open', ...extraArgs],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  );
  let stdout = '';
  let stderr = '';
  child.stdout.on('data', (chunk) => {
    stdout += chunk.toString('utf8');
  });
  child.stderr.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });
  const stop = async () => {
    if (child.exitCode !== null) {
      return;
    }
    const exited = new Promise((resolve) => child.once('exit', resolve));
    child.kill('SIGTERM');
    await Promise.race([
      exited,
      new Promise((resolve) => setTimeout(resolve, 3000)),
    ]);
    if (child.exitCode === null) {
      child.kill('SIGKILL');
      await exited;
    }
  };
  if (t) {
    t.after(stop);
  }
  await new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`Сервер не запустился: ${stderr}\n${stdout}`)),
      10000,
    );
    const interval = setInterval(() => {
      if (stdout.includes('DocAtlas запущен')) {
        clearTimeout(timer);
        clearInterval(interval);
        resolve();
      }
    }, 20);
    child.once('error', (error) => {
      clearTimeout(timer);
      clearInterval(interval);
      reject(error);
    });
    child.once('exit', (code) => {
      clearTimeout(timer);
      clearInterval(interval);
      reject(
        new Error(`Сервер завершился раньше времени: код ${code}\n${stderr}`),
      );
    });
  });
  return {
    port,
    origin: `http://127.0.0.1:${port}`,
    stdout: () => stdout,
    stderr: () => stderr,
    stop,
  };
}
