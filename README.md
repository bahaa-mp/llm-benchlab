# LLM Benchmark Lab

Find the highest sustainable concurrency for a streaming vLLM deployment under explicit latency objectives. The default pilot uses one RTX PRO 6000 Blackwell Server Edition in us-east-1, Qwen4-35B-A3B-FP8, and a dedicated CPU load generator. All performance claims require a measured run.

For Qwen4 chat with 1,024 input and 256 output tokens, **16 concurrent requests** was the highest repeated load where at least 95% met both latency targets on one RTX PRO 6000. Use the report to set an initial admission limit, diagnose first-token delays, and compare per-user decode speed with the vLLM team's B300 deployment. [Measured capacity report](publication/qwen4-rtx6000/capacity.md) · [RTX operating guidance](publication/qwen4-rtx6000/capacity.md#operating-the-rtx-deployment) · [B300 comparison](publication/qwen4-rtx6000/capacity.md#what-the-published-b300-deployment-tells-an-operator)

The figures and supporting data open directly on GitHub. For the full HTML layout, download and extract the report bundle, then open `capacity.html`. [HTML reports (ZIP)](publication/qwen4-rtx6000/review/benchlab-reports.zip) · [All 128 measurement windows (CSV)](examples/rtx6000/points.csv) · [Run conditions](examples/rtx6000/conditions.json) · [Scheduler comparison article](publication/qwen4-rtx6000/article.md)

You can rebuild the measured reports and run the planner on a CPU machine. The live launcher provisions and manages AWS EC2 infrastructure. RunPod and externally managed endpoints are outside the current launcher’s scope.

## Try it locally

Use Python 3.11–3.14, uv and Node.js 22 or 24. Start from a clone of this repository. The lockfile pins the controller dependencies. The worker installs a pinned load generator and records its full Python environment. On Windows, the bootstrap syntax test uses Git Bash’s `sh` on `PATH`.

~~~sh
uv sync --locked
uv run bench plan --experiment qwen4-rtx6000 --budget-usd 10
uv run bench synth
uv run bench demo
uv run pytest -q
~~~

These commands need no AWS credentials. The planner uses example rates from the hardware definition. Synthesis writes a review template with placeholder AMIs to `cdk.out/bench.template.json`. A live run synthesizes its own template after discovery. The demo uses deterministic fabricated requests and labels the HTML and exported figures as simulated. Open the printed `runs/<id>/report/index.html` locally. Keep the folder together so the charts and download links work offline.

~~~sh
uv run bench report --run-id <id>
uv run bench compare --runs <id1> <id2>
~~~

Replace angle-bracket placeholders with run IDs. Comparison intersects input length, output length, server configuration label and requested concurrency. Review each manifest before treating two runs as equivalent. Simulated and measured runs cannot be combined.

## Data preparation

Run `uv run bench prepare-data` before using AWS. It downloads the public [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench) qualitative subset and required CNN/DailyMail and RoleBench source files at pinned revisions. It reconstructs the first user turns for coding, roleplay (reported as dialogue) and summarization, verifies the SPEED-Bench file digest and records source hashes under `datasets/`. This is a subset of the published workload. Review upstream licenses before sharing source text.

You can also set `SPEED_BENCH_FILE` to a prepared JSONL file with one record per line, such as `{"category":"coding","messages":[{"role":"user","content":"..."}]}`. The default requires 32 distinct prompts per category. If data are missing or insufficient, all categories switch together to the included original CC0 fixtures. Check the reported source before provisioning. The manifest records a SHA-256 digest of the seeded prompt sets. Only use data you are authorized to process on AWS. The private worker bundle and raw client traces may include prompt and response text.

## Run later in your chosen AWS account

No profile or account is built into the experiment. Use an authenticated SDK profile with credentials that will outlast the experiment. Set the account guard to the intended 12-digit ID. The launcher checks STS identity before provisioning. You can also pass `--profile` and `--expected-account` directly.

~~~sh
export AWS_PROFILE='your-profile'
export BENCH_AWS_ACCOUNT='your-12-digit-account-id'
uv run bench doctor --experiment qwen4-rtx6000 --budget-usd 10
~~~

The doctor performs read-only discovery. It checks the model commit and context, reads a byte of a weight shard, checks the container digest and platform, selects the text source and resolves current On-Demand rates, account quotas, observed usage, AMIs, GPU capacity specifications, local storage and a shared AZ offering. Spot pricing is informational. A listed offering does not guarantee free capacity. A successful check cannot establish every IAM permission, GPU kernel or frontend capability. The first boot validates the GPU SKU, starts the pinned image, runs a chat warmup and records the available runtime settings and logs.

Allow at least 16 additional On-Demand G/VT vCPUs and 8 additional Standard vCPUs in us-east-1. The controller needs discovery access to STS, EC2, AWS Pricing, Service Quotas and Systems Manager. For deployment it also needs permissions to manage a CloudFormation stack and its EC2/VPC, IAM instance profiles and roles (including PassRole), EventBridge Scheduler and S3 resources, send and read SSM commands, terminate the run's instances, and read and write run objects. Review the synthesized template with your account administrator. No CDK bootstrap stack or SSH key is required.

**The following command creates billable resources.** Keep the controller awake and connected until cleanup completes.

~~~sh
uv run bench run --experiment qwen4-rtx6000 --budget-usd 10
~~~

For a separate paid integration check, use `uv run bench run --pack smoke --budget-usd 4.50` instead. It starts A once for 128/128 at 1 and 4 streams. Each invocation has its own budget. Two invocations do not share one $10 allowance.

If AWS reports insufficient capacity, let the failed stack finish deletion. To retry the same experiment, use the AZ suggested in the EC2 error and add `--az <zone> --budget-from <failed-run-id>` to the original run command. This checks that both instance types are offered in the zone and keeps the first attempt’s work and watchdog deadlines. The failed manifest must record verified stack deletion.

### Extend an active pilot in place

If the screen leaves too little time for matched validation, run the following from a second terminal in the same checkout during A or B. This explicitly raises the campaign limit. The original two-hour safeguards remain the default.

~~~sh
uv run bench extend --run-id <active-run-id> --hours 3 --budget-usd 15
~~~

The existing controller picks up the request at a completed B window, audits previous client logs and resumes with the same two instance IDs and B container. It installs and checks new systemd timers on both hosts, updates the existing EventBridge Scheduler action without changing its instance targets, then disarms the earlier host timers. The three-hour cutoff includes all earlier retries. Billing reserves and live pricing can shorten it. The manifest and `extension-proof.json` record the change. Setup or verification failures trigger the usual cleanup. The continuation finishes missing B screens, repeats matched A/B operating points, and then runs eligible MTP and long-context work. The instances are terminated as soon as the selected work ends.

### Network and lifetime

~~~mermaid
flowchart LR
  PC[Local controller] -->|CDK template| CF[CloudFormation]
  PC -->|SSM commands| C
  PC -->|SSM commands| G
  subgraph AZ[One Availability Zone]
    C[c7i.2xlarge · AIPerf] -->|Private IP · TCP 8000| G[g7e.4xlarge · vLLM]
    G --- D[Local NVMe · weights and caches]
  end
  C --> S[(Private S3 artifacts)]
  G --> S
  W[EventBridge Scheduler] -->|Terminate| G
  W -->|Terminate| C
~~~

The CPU instance starts after the GPU is allocated. Both hosts use a new subnet with public IPv4 for outbound downloads and a gateway endpoint for S3. No public ingress is opened. Only the client security group may reach the server on TCP 8000. The placement group is optional in `configs/hardware/g7e.json`. The pinned model and container image layers use ephemeral instance storage on new lab hosts. The serving container has read-only weights and a writable compilation cache. Review the trust-remote-code setting when changing models.

The planning rates of $3.9982 and $0.357 per hour total $4.3552/h. At those rates, 105 minutes costs about $7.62 in instance time, and 120 minutes costs about $8.71. Live prices replace both estimates before launch. The default reserves $1.25 for other charges. EBS, IPv4, S3, network traffic, service delays and taxes can change the bill. **This is an estimated budget, not a guaranteed spending cap.**

* The clock starts before stack creation. The work deadline is the smaller of the target and the affordable lifetime, less five minutes for cleanup. The affordable lifetime uses the budget minus the reserve divided by the pair's hourly price, capped at two hours.
* The controller records launch durations, drops lower-priority work, checkpoints completed points to S3 and requests termination and stack deletion on exit. A one-time Scheduler action targets both run-scoped instance IDs. Each host also installs a systemd power-off timer with EC2 terminate-on-shutdown. Both timers use the same absolute deadline with safety margins.
* After an interrupted run, check the two instances tagged `BenchmarkRun=<id>` and the same-named CloudFormation stack in the selected account. If the controller died, delete that run's remaining stack after verifying its identity. The independent timers cover instance termination. They do not remove the stack. The encrypted bucket is retained, objects expire after 14 days, and the empty bucket remains until separately deleted.
* To retrieve artifacts before expiration, keep the local manifest and run `uv run bench recover --run-id <id> --profile your-profile`. Add `--raw` for compressed client traces. Recovery reuses local files that match the S3 size and single-part ETag, downloads remaining objects in parallel and rebuilds the report. It does not launch compute or resume load.

## Measurement design

| Launch | Scheduler token budget | Work |
|---|---:|---|
| A | 4,096 | Baseline, MTP off, secondary profiles, on-host comparison |
| B | 16,384 | Matched screening and MTP-off control |
| C | Selected A or B | Same real prompts, MTP-3, standard capacity |
| L | Selected A or B | Optional 131,072-input probe at one stream, two requests |

A, B and C use 40,960 maximum context, 256 scheduler slots, 90% GPU memory utilization, chunked prefill, no prefix caching, the Rust frontend, NVFP4 KV and the FP8 indexer. The optional probe increases the context limit and uses four scheduler slots. All runs use streaming chat with thinking disabled. The model file pins sampling, model revision and Docker digest. Startup logs, launch arguments, engine version, device details and runtime endpoints when exposed accompany each run.

The standard 1,024/256 profile and the 8,192/256 and 32,768/256 prefill-heavy profiles are screened on A and B. A also tests 128/128 and 1,024/1,024. The requested closed-loop load starts at 1, 4, 16, 32, 64, 128 and 256. Long prompts start at 1, 2, 4 and double through 64. Loads may be refined near a knee or extended to 512 if throughput still rises by more than 5% at 256. Excess offered concurrency can queue above the scheduler slot count. Screens target 20 seconds and validation windows target 50 seconds. Request drainage, client setup, model reload and graph compilation also consume the budget.

The [GuideLLM-inspired](https://vllm-project.github.io/guidellm/main/guides/knee_detection/) knee heuristic requires at least five distinct loads. It fits two lines with a shared measured breakpoint, requires the later slope to be at most a quarter of the positive earlier slope, halves the residual error of a single line, and requires the knee to reach 85% of observed peak. If these conditions fail, the knee stays undetermined. Read latency and goodput alongside the knee. A and B vote at matched valid loads using goodput, then output TPS, then lower P95 TTFT. Ties fall back to A. The scheduler keeps runs grouped by launch to save reload time. Time drift and short windows limit causal claims.

The AIPerf adapter runs the same seeded natural subsets at 1, 4 and 16 streams with a 256-token cap and natural stopping. C is paired only with the selected scheduler's MTP-off results. Compare output lengths, draft acceptance, accepted tokens per drafting step, and TTFT and TPOT alongside the throughput ratio. The [published B300 measurements](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) appear separately for context. Hardware, prompts, versions and sampling differ. The alternative `--engine guidellm` runs synthetic sweeps only and leaves unavailable chunk timings blank.

### Reading the results

* TTFT ends at the first nonempty content chunk. E2E ends at the last content chunk. TPOT is (E2E − TTFT) / (output tokens − 1) for outputs longer than one token. Per-user decode TPS is 1,000 / TPOT in milliseconds, computed per request before aggregation. Chunk gaps capture visible pauses. A chunk may contain multiple tokens, especially with MTP.
* Rates cover the interval from the first request start to the last request end, including drain. Input TPS measures client workload ingestion, which can include cache reuse in the shared-prefix pack. Observed concurrency is the sum of request lifetimes divided by elapsed time. RTT is the median of five HTTP health checks.
* Goodput counts requests per second meeting **both** TTFT ≤ 500 ms and TPOT ≤ 30 ms. Attainment uses all attempts as the denominator. Synthetic prompt sizes are calibrated with the serving tokenizer. Length mismatches, unexpected reasoning or cache reuse, failed requests and a saturated external client invalidate a point. AIPerf reads usage from the stream. GuideLLM can fall back to its tokenizer counts. Missing cache details are flagged.
* AIPerf can omit cancelled requests from its raw export at the end of the drain period. The lab cross-checks the profiling phase counters in its log, counts omitted cancellations as unsuccessful attempts and excludes those windows from recommendations. For incomplete windows, concurrency computed solely from exported records is recorded separately.
* Counts accompany P50, P95 and P99. P95 below 20 requests and P99 below 100 are provisional. Server queue, prefill and decode percentiles interpolate Prometheus histogram deltas. Missing counters remain unavailable. One-second NVML samples estimate board energy by trapezoidal integration. Coverage below 80% suppresses energy estimates. The cost metrics use the serving host alone. The run budget includes both instances.
* `report/` holds the interactive HTML, local Plotly runtime, SVG and PNG exports, per-window CSV and Parquet, and recommendation JSON. Rankings use medians across eligible external windows at matching settings. A balanced pick requires a resolved knee. Inspect flags, counts, repeats, observed load and the skipped list in the manifest before publishing. Share the report directory only after reviewing it. Worker logs and bundles are private.

## Extend the lab

Copy definitions under `configs/models`, `hardware`, `workloads` and `experiments`, then select the experiment by filename stem. Review the serving flags, architecture, GPU quota class and AMI discovery for a different model or GPU. This implementation targets Linux x86-64 NVIDIA hosts with local instance storage and public Hugging Face checkpoints. It assumes an OpenAI-compatible streaming chat API with vLLM's tokenization endpoint.

| Optional pack | Behavior |
|---|---|
| `shared` | 4,096 shared prompt tokens within a 4,608-token workload, prefix cache enabled |
| `256k`, `1m` | Replace the optional probe with 262,144 or 1,000,000 input tokens |
| `host-size` | Use g7e.8xlarge, then compare with the original run |
| `fp8-kv` | Require an external passing paired evaluation through `BENCH_QUALITY_EVIDENCE` |
| `roofline` | Sample DRAM activity if a local DCGM exporter is available |

Use `uv run bench plan --pack shared` to inspect any pack. The FP8 gate expects JSON with the pinned `model_revision` and `image`, `baseline_kv` of nvfp4, `candidate_kv` of fp8, a `dataset_revision`, `runtime_supported` set to true and aligned finite arrays `baseline_scores` and `candidate_scores`. Higher scores are better. By default their mean cannot decline. Supply genuine evidence from a separate evaluation.

For a roofline plot, export measured profiler counters to a CSV with `stage,kernel,flops,dram_bytes,duration_ns`. Use `uv run bench roofline --help` for the precision, peak TFLOP/s, peak GB/s and measurement conditions arguments. The lab does not infer kernel FLOPs from utilization or install a profiler on the baseline host.

## Verification and references

~~~sh
uv run ruff check benchlab tests
uv run pytest -q
uv run bench synth
uv run --no-project --python 3.13 --with aiperf==0.14.0 python tests/live_mock.py
uv run --no-project --python 3.13 --with guidellm==0.8.1 --with tiktoken python tests/guide_mock.py
~~~

The last two checks install separate client environments and run against a loopback streaming server. The unit suite uses mocks for provider failures, cleanup and account guards. Offline tests cannot validate the live GPU stack or observe actual watchdog execution.

The deployment draws on the [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [vLLM serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), [AWS G7e specifications](https://aws.amazon.com/ec2/instance-types/g7e/), [NVIDIA's benchmarking concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/) and [AIPerf metrics](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference).

## Contributing and licensing

For changes to the runner or metrics, run `uv run pytest -q` from the repository root. To check the distributable package, run `uv build --out-dir dist/packages` followed by `uv run python scripts/check_wheel.py dist/packages`. For report changes, rebuild the site from the recorded example and check its local links. [Offline report build](examples/rtx6000/README.md)

Benchlab code and presets use the [MIT License](LICENSE). Original report text, charts and measured data use [CC BY 4.0](REPORT-LICENSE.md). The original smoke fixtures use CC0. Third-party datasets, weights and libraries retain their own terms.
