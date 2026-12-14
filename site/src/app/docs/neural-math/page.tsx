import type { Metadata } from 'next';
import { compileMDX } from 'next-mdx-remote/rsc';
import { readRepoMarkdown } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'Neural math example' };

export default async function NeuralMathPage() {
  const source = await readRepoMarkdown('docs/neural-math.md');
  const { content } = await compileMDX({ source });
  return <article className="prose shell prose-shell">{content}</article>;
}
