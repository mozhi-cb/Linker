import type { Metadata } from 'next';
import { compileMDX } from 'next-mdx-remote/rsc';
import { readRepoMarkdown } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'Native backend' };

export default async function NativeBackendPage() {
  const source = await readRepoMarkdown('docs/native-backend.md');
  const { content } = await compileMDX({ source });
  return <article className="prose shell prose-shell">{content}</article>;
}
