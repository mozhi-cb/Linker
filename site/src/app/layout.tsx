import type { Metadata } from 'next';
import Link from 'next/link';
import './globals.css';

export const metadata: Metadata = {
  title: {
    default: 'Linker — Native ML for Mozhi',
    template: '%s · Linker',
  },
  description: 'Native float32 tensors, autograd, and CPU neural-network primitives for Mozhi MZX.',
};

const navigation = [
  { href: '/', label: 'Overview' },
  { href: '/docs/', label: 'Documentation' },
  { href: '/docs/api/', label: 'MZX API' },
  { href: '/docs/llm-roadmap/', label: 'LLM roadmap' },
];

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <header className="site-header">
          <Link className="brand" href="/" aria-label="Linker home">
            <span className="brand-mark">L</span>
            <span>Linker</span>
            <span className="version-pill">0.4.0 · development</span>
          </Link>
          <nav aria-label="Main navigation">
            {navigation.map((item) => (
              <Link key={item.href} href={item.href}>{item.label}</Link>
            ))}
          </nav>
          <a className="github-link" href="https://github.com/mozhi-cb/Linker" target="_blank" rel="noreferrer">
            GitHub <span aria-hidden="true">↗</span>
          </a>
        </header>
        <main>{children}</main>
        <footer className="site-footer">
          <span>Linker · Native C tensor engine · MZX ABI v1</span>
          <span>CPU only today. No GPU or trained-LLM claims.</span>
        </footer>
      </body>
    </html>
  );
}
