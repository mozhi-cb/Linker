import type { Metadata } from 'next';
import { compileMDX } from 'next-mdx-remote/rsc';
import { readRepoMarkdown } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'LLM roadmap' };

export default async function LlmRoadmapPage() {
  const source = await readRepoMarkdown('docs/llm-roadmap.md');
  const { content } = await compileMDX({ source });
  return <article className="prose shell prose-shell">{content}</article>;
}
