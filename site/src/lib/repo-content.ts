import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const repoRoot = resolve(process.cwd(), '..');

export async function readRepoMarkdown(relativePath: string): Promise<string> {
  return readFile(resolve(repoRoot, relativePath), 'utf8');
}

export async function readMzxExports(): Promise<Array<{ name: string; arity: number }>> {
  const raw = await readFile(resolve(repoRoot, 'module/metadata.json'), 'utf8');
  const metadata = JSON.parse(raw) as { exports?: Array<{ name: string; arity: number }> };
  return metadata.exports ?? [];
}
