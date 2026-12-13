import type { Metadata } from 'next';
import { readMzxExports } from '@/lib/repo-content';

export const metadata: Metadata = { title: 'MZX API' };

export default async function ApiPage() {
  const exports = await readMzxExports();
  return (
    <section className="shell api-page">
      <div className="eyebrow">GENERATED FROM module/metadata.json</div>
      <h1>MZX ABI v1 exports</h1>
      <p className="page-lede">These names and declared arities come directly from the package export manifest. A negative arity of -1 means the export accepts variable arguments; each implementation still validates its supported forms.</p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Export</th><th>Arity</th><th>Group</th></tr></thead>
          <tbody>
            {exports.map(({ name, arity }) => (
              <tr key={name}><td><code>linker.{name}()</code></td><td>{arity}</td><td>{groupFor(name)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="notice"><strong>Opaque tensor handles.</strong> Tensor calls return native handles. Copy values with tensor_data/tensor_grad and release handles with tensor_free or tensor_free_all.</div>
    </section>
  );
}

function groupFor(name: string): string {
  if (name === 'matmul' || name === 'relu' || name === 'squared_error' || name === 'version') return 'Legacy';
  if (name === 'cpu_backend') return 'Runtime';
  if (name.startsWith('optimizer_')) return 'Optimizer';
  if (name.startsWith('tensor_')) return 'Tensor';
  return 'Other';
}
