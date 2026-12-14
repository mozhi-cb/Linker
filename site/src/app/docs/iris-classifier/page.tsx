import type { Metadata } from 'next';
import { compileMDX } from 'next-mdx-remote/rsc';
import { readRepoMarkdown } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'Iris classifier' };

export default async function IrisClassifierPage() {
  const source = await readRepoMarkdown('docs/iris-classifier.md');
  const { content } = await compileMDX({ source });
  return <article className="prose shell prose-shell">{content}</article>;
}
