import { readFileSync, writeFileSync } from 'node:fs'
import { marked } from 'marked'

const folder = 'dist/rebuilt-qwen4/'
const siteUrl = new URL(process.env.BENCHLAB_SITE_URL || 'https://benchlab.example/')
if (!['http:', 'https:'].includes(siteUrl.protocol) || siteUrl.search || siteUrl.hash || siteUrl.username || siteUrl.password) {
  throw new Error('BENCHLAB_SITE_URL must be an absolute HTTP(S) site base URL without credentials, query or fragment.')
}
if (!siteUrl.pathname.endsWith('/')) siteUrl.pathname += '/'

function escapeHtml(value) {
  return value.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
}

function renderReport({ source, output, author, description, shortHeadings, companion, companionTitle, preview, previewAlt }) {
  const markdown = readFileSync(folder + source, 'utf8').replaceAll('\r\n', '\n')
  const [titleLine, byline, ...contents] = markdown.trim().split('\n\n')
  const title = escapeHtml(titleLine.replace(/^# /, ''))
  const pageUrl = escapeHtml(new URL(output === 'index.html' ? './' : output, siteUrl).href)
  const previewUrl = escapeHtml(new URL(preview, siteUrl).href)
  const image = readFileSync(folder + preview)
  const sections = []
  const html = marked.parse(contents.join('\n\n'))
    .replace(/<h2>([^<]+)<\/h2>/g, (_, heading) => {
      const id = heading.toLowerCase().replaceAll(/[^a-z0-9 ]/g, '').replaceAll(' ', '-')
      const label = shortHeadings?.[sections.length] ?? heading
      sections.push('<a href="#' + id + '">' + label + '</a>')
      return '<h2 id="' + id + '">' + heading + '</h2>'
    })
    .replace(/<p><img src="([^"]+\.png)" alt="([^"]+)"><\/p>\s*<p><em>(Figure [0-9]+\.[\s\S]*?)<\/em><\/p>/g, (_, image, alt, caption) => {
      const svg = image.replace(/\.png$/, '.svg')
      const numberedCaption = caption.replace(/^(Figure [0-9]+\.)/, '<strong>$1</strong>')
      return '<figure><a class="chart" href="' + svg + '" aria-label="Open full-size chart. ' + alt + '"><picture><source srcset="' + svg + '" type="image/svg+xml"><img src="' + image + '" alt="' + alt + '"></picture></a><figcaption>' + numberedCaption + '</figcaption></figure>'
    })
    .replaceAll('<table>', '<div class="table-scroll" role="region" aria-label="Measurement table" tabindex="0"><table>')
    .replaceAll('<th ', '<th scope="col" ').replaceAll('<th>', '<th scope="col">')
    .replaceAll('</table>', '</table></div>')
    .replace(/^<p>/, '<p class="lead">')
  const page = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="author" content="${author}">
  <meta name="description" content="${escapeHtml(description)}">
  <title>${title}</title>
  <link rel="canonical" href="${pageUrl}">
  <meta property="og:type" content="article">
  <meta property="og:site_name" content="LLM Benchmark Lab">
  <meta property="og:title" content="${title}">
  <meta property="og:description" content="${escapeHtml(description)}">
  <meta property="og:url" content="${pageUrl}">
  <meta property="og:image" content="${previewUrl}">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:width" content="${image.readUInt32BE(16)}">
  <meta property="og:image:height" content="${image.readUInt32BE(20)}">
  <meta property="og:image:alt" content="${escapeHtml(previewAlt)}">
  <link rel="stylesheet" href="article.css">
  <link rel="license" href="REPORT-LICENSE.md">
</head>
<body>
  <a class="skip" href="#post">Skip to article</a>
  <header class="mast"><div class="mast-inner">
    <a class="brand" href="#post">LLM Benchmark Lab</a>
    <nav aria-label="Report links">
      <a href="${companion}">${companionTitle}</a>
      <a href="${source}" download>Markdown</a>
      <a href="data/points.csv" download>Data (CSV)</a>
    </nav>
  </div></header>
  <main id="post" class="layout">
    <div class="title-block"><h1>${title}</h1><p class="byline">${byline}</p></div>
    <aside><nav aria-label="On this page"><p>On this page</p>${sections.join('')}</nav></aside>
    <article aria-label="${title}">${html}
      <footer><p><a rel="license" href="REPORT-LICENSE.md">Report license and third-party notices</a> · <a href="LICENSE">Code license</a></p></footer>
    </article>
  </main>
</body>
</html>`
  writeFileSync(folder + output, page)
}

renderReport({
  source: 'article.md',
  output: 'index.html',
  author: 'Benchlab contributors',
  description: 'Measured Qwen4 serving on one RTX PRO 6000. Two vLLM scheduler budgets produce the same throughput and sharply different first-token latency at 32 streams.',
  shortHeadings: ['Test setup', 'Latency targets', 'Throughput accounting', 'Choosing concurrency', 'MTP and B300', 'NVIDIA guidance and data'],
  companion: 'capacity.html',
  companionTitle: 'Capacity report',
  preview: 'assets/12-matched-validation.png',
  previewAlt: 'Two scheduler budgets delivered about 1,300 output tokens/s at 32 streams. With 4,096 and 16,384 batched tokens, 90.6% and 6.25% of requests met both latency targets.',
})

renderReport({
  source: 'capacity.md',
  output: 'capacity.html',
  author: 'LLM Benchmark Lab',
  description: 'Set a Qwen4 concurrency limit on one RTX PRO 6000, diagnose first-token delays, and compare per-request decoding with the published vLLM B300 deployment.',
  companion: 'index.html',
  companionTitle: 'Original report',
  preview: 'assets/capacity-share.png',
  previewAlt: 'Qwen4 on one RTX PRO 6000. From 16 to 32 concurrent streams on scheduler A, output rose 41% and P95 time to first token rose from 0.38 to 0.75 seconds for 1,024 input and 256 output tokens.',
})
