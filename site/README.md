# Linker documentation site

This is a static-export Next.js site for GitHub Pages. It renders the repository's `docs/*.md` files as MDX at build time and reads the MZX API table from `module/metadata.json`; feature documentation does not need to be manually copied into the site.

## Local development

```sh
npm ci
npm run dev
```

For a production-style project-site build:

```sh
NEXT_PUBLIC_BASE_PATH=/Linker npm run build
```

The static export is written to `out/`. The `Mz-linker.yml` workflow builds and verifies the site on pull requests and deploys to `https://mozhi-cb.github.io/Linker/` from `main`. It uses the repository's configured GitHub Pages workflow deployment.

The site deliberately distinguishes implemented float32/autograd features from planned Transformer/LLM capabilities. Update the repository docs first; the MDX pages read them during static generation.
