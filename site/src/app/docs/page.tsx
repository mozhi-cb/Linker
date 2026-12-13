import type { Metadata } from 'next';
import Link from 'next/link';

export const metadata: Metadata = { title: 'Documentation' };

const pages = [
  {
    href: '/docs/getting-started/',
    title: 'Getting started',
    text: 'Build without Python, import linker in Mozhi, run tensor operations, and manage native handle lifetimes.',
    tag: 'START HERE',
  },
  {
    href: '/docs/api/',
    title: 'MZX export reference',
    text: 'The live export names and arities read from module/metadata.json.',
    tag: 'API',
  },
  {
    href: '/docs/native-backend/',
    title: 'Native backend',
    text: 'Tensor semantics, shape limits, gradients, CPU dispatch, ownership, and benchmarks.',
    tag: 'ENGINE',
  },
  {
    href: '/docs/llm-roadmap/',
    title: 'LLM roadmap',
    text: 'What exists, what does not, and the test gates before a real tiny-GPT acceptance run.',
    tag: 'ROADMAP',
  },
];

export default function DocsIndexPage() {
  return (
    <div className="docs-index shell">
      <div className="eyebrow">LINKER DOCUMENTATION</div>
      <h1>Build from the math up.</h1>
      <p className="page-lede">Reference material is generated from the repository docs and package metadata. The roadmap calls out unsupported features plainly.</p>
      <div className="doc-card-grid">
        {pages.map((page) => (
          <Link className="doc-card" href={page.href} key={page.href}>
            <span className="doc-tag">{page.tag}</span>
            <h2>{page.title}<span aria-hidden="true"> ↗</span></h2>
            <p>{page.text}</p>
          </Link>
        ))}
      </div>
      <div className="notice"><strong>Development release.</strong> v0.4.0 is not published. The current public release is older and does not contain these tensor exports.</div>
    </div>
  );
}
