import Link from 'next/link';

export default function NotFound() {
  return (
    <section className="shell docs-index">
      <div className="eyebrow">404 · NOT FOUND</div>
      <h1>This page is not in the graph.</h1>
      <p className="page-lede">The Linker docs route you requested does not exist.</p>
      <Link className="button button-primary" href="/docs/">Back to documentation <span>→</span></Link>
    </section>
  );
}
