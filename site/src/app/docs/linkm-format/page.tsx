import type { Metadata } from 'next';
import { compileMDX } from 'next-mdx-remote/rsc';
import { readRepoMarkdown } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'LINKM format design' };

export default async function LinkmFormatPage() {
  const source = await readRepoMarkdown('docs/linkm-format.md');
  const { content } = await compileMDX({ source });
  return <article className="prose shell prose-shell">{content}</article>;
}
