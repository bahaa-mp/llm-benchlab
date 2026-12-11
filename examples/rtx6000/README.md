# Qwen4 on one RTX PRO 6000

At 16 concurrent streams, vLLM with 4,096 batched tokens served 924 output tokens/s. P95 time to first token was 379 ms and P95 time per output token was 16.8 ms. The workload used 1,024 input tokens, 256 output tokens and an external AIPerf client.

[Read the illustrated capacity report on GitHub](../../publication/qwen4-rtx6000/capacity.md) or [download the HTML reports](../../publication/qwen4-rtx6000/review/benchlab-reports.zip) and open `capacity.html` after extracting the ZIP.

### Build and preview locally

The [report build tools](../../scripts/qwen4-rtx6000) regenerate both reports and their figures on a CPU from the saved measurements. Run these commands from the repository root with Python 3.12, uv and Node.js 22 or 24. Dependency installation needs access to the package registries.

~~~sh
uv sync --locked
npm ci --prefix scripts/qwen4-rtx6000
uv run --no-sync python scripts/qwen4-rtx6000/build.py
node scripts/qwen4-rtx6000/render.mjs
uv run --no-sync python scripts/qwen4-rtx6000/check_site.py
~~~

Open `dist/rebuilt-qwen4/capacity.html` for [concurrency limits across all four configurations](../../publication/qwen4-rtx6000/capacity.md), or `dist/rebuilt-qwen4/index.html` for the original article. The LinkedIn preview is `dist/rebuilt-qwen4/assets/capacity-share.png`. For a browser preview over local HTTP, run `uv run --no-sync python -m http.server 8000 --bind 127.0.0.1 --directory dist/rebuilt-qwen4` and open `http://127.0.0.1:8000/capacity.html`.

### GitHub Pages

The [Pages workflow](../../.github/workflows/pages.yml) builds the same directory. Its manual form defaults to a build-only check. Publishing requires a separately configured GitHub Pages site, a manual workflow run with `deploy` selected, and permission to deploy. Ordinary pushes and pull requests only run package checks. For a local build targeting a different domain or project path, set `BENCHLAB_SITE_URL` to the full site base URL before rendering and checking the HTML. The report links and charts also work offline.

The Pages artifact contains the two reports, figures, public measurement exports and licenses. To share the capacity results once hosted, use the site’s `capacity.html` URL. Its preview card compares 16 and 32 streams for the 1,024-input, 256-output workload.

To refresh the figures and offline ZIP linked from the repository, run `uv run --no-sync python scripts/qwen4-rtx6000/review_bundle.py` after building and rendering. GitHub uses the repository’s access controls for these files.

### Recorded measurements

At 32 streams, the two schedulers both reached about 1,300 output tokens/s. With a 4,096-token batch limit, 90.6% of requests met both latency targets. With a 16,384-token batch limit, 6.25% met both. The targets were first token within 500 ms and average time per subsequent token at most 30 ms. Each plotted point uses the median of two 50-second repeat windows, including request drain in throughput. Bars show the observed range.

* [Download every window as CSV](points.csv). Filter for `valid=True`, `placement=external` and `kind=repeat` to reproduce the matched comparison.
* [Read the pinned model, engine, hardware and run conditions](conditions.json).
* [Inspect the EC2 durations and cost calculation across all attempts](campaign-cost.json).

The `start` and `end` fields in the window CSV are seconds relative to the first recorded window.

The experiment included 123 valid windows and five overload windows with cancellations. It ran on a single pair of EC2 instances during measurement. Other hosts, longer windows and different traffic patterns can change these results.
