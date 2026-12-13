import Link from 'next/link';

const capabilities = [
  {
    number: '01',
    title: 'Owned float32 tensors',
    detail: 'Contiguous row-major storage, bounded dimensions, explicit handles, and NumPy-style trailing-axis broadcasting.',
  },
  {
    number: '02',
    title: 'Real reverse-mode autodiff',
    detail: 'Dynamic operation graph, chain-rule gradients, accumulation, broadcast reduction, slicing, reshape, and scalar-loss backward.',
  },
  {
    number: '03',
    title: 'Runtime CPU kernels',
    detail: 'Portable scalar matmul plus guarded AVX2 and AArch64 NEON dispatch. No unsupported instructions and no GPU claims.',
  },
];

export default function HomePage() {
  return (
    <>
      <section className="hero shell">
        <div className="hero-copy">
          <div className="eyebrow"><span className="status-dot" /> MOZHI · NATIVE COMPUTE</div>
          <h1>Mathematics that<br /><em>runs native.</em></h1>
          <p className="hero-lede">
            Linker is a C tensor and autograd engine exposed through Mozhi MZX ABI v1.
            Build with real operators today; grow toward language models one verified phase at a time.
          </p>
          <div className="hero-actions">
            <Link className="button button-primary" href="/docs/">Read the docs <span>→</span></Link>
            <Link className="button button-quiet" href="/docs/llm-roadmap/">See what is next</Link>
          </div>
          <div className="hero-note">Current scope: float32 tensors · MZX ABI v1 · CPU-only</div>
        </div>
        <div className="code-panel" aria-label="Mozhi native tensor code example">
          <div className="code-topline"><span /><span /><span /><b>train.mz</b></div>
          <pre><code><span className="code-muted">import</span> linker

<span className="code-muted">let</span> weights = linker.tensor_parameter([[2.0]])
<span className="code-muted">let</span> input = linker.tensor_create([[1.0]], <span className="code-bool">false</span>)
<span className="code-muted">let</span> target = linker.tensor_create([[0.0]], <span className="code-bool">false</span>)
<span className="code-muted">let</span> loss = linker.tensor_mse(
  linker.tensor_matmul(input, weights), target
)

linker.tensor_backward(loss)
linker.optimizer_sgd_step(weights, <span className="code-number">0.25</span>)
linker.tensor_free_all()</code></pre>
          <div className="code-caption"><span className="status-dot" /> Operations execute in native C — not Python.</div>
        </div>
      </section>

      <section className="proof-strip">
        <div><strong>8</strong><span>maximum tensor rank</span></div>
        <div><strong>16M</strong><span>maximum elements / tensor</span></div>
        <div><strong>3</strong><span>safe CPU matmul paths</span></div>
        <div><strong>0</strong><span>GPU support claimed</span></div>
      </section>

      <section className="section shell">
        <div className="section-heading">
          <div><div className="eyebrow">BUILT, NOT MOCKED</div><h2>A small core with real gradients.</h2></div>
          <p>Existing exports stay intact. New operations arrive with forward/backward math and tests—not placeholder names.</p>
        </div>
        <div className="capability-grid">
          {capabilities.map((feature) => (
            <article className="capability-card" key={feature.number}>
              <span className="card-number">{feature.number}</span>
              <h3>{feature.title}</h3>
              <p>{feature.detail}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="status-band">
        <div className="shell status-content">
          <div>
            <div className="eyebrow">HONEST STATUS</div>
            <h2>Not a GPT engine yet.</h2>
            <p>Transformer blocks, tokenizers, checkpointing, and trained-model generation are roadmap work. No LLM loss-reduction run has been completed.</p>
          </div>
          <Link className="button button-outline" href="/docs/llm-roadmap/">Read the staged roadmap <span>→</span></Link>
        </div>
      </section>
    </>
  );
}
