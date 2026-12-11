# Serving Qwen4 at 1,300 tokens/s on one RTX PRO 6000

Benchlab contributors · December 10, 2026

At 32 concurrent requests, two vLLM configurations each generated about 1,300 output tokens per second. With a 4,096-token scheduler budget, 464 of 512 requests met both latency targets. Raising the budget to 16,384 tokens brought that count down to 32 of 512. The difference was visible to a user waiting for the first word of an answer. It almost disappeared by the time the answer finished.

If you operate this model, the companion report gives starting limits by workload, the signals to watch when changing the scheduler, and the RTX coding, dialogue and summarization results beside the vLLM team's published B300 deployment. [RTX deployment and capacity guide](capacity.md)

![Measured output throughput and share of requests meeting both latency targets at 4, 16, 32 and 128 concurrent streams](assets/12-matched-validation.png)

*Figure 1. The throughput curves overlap across the four matched loads. At 32 streams, 90.6% of requests met both targets with the smaller budget and 6.25% with the larger one. Each marker is the median of two repeat windows. Bars span the two observations.*

## What changed between the two runs

I served Qwen4-35B-A3B-FP8 on a single 96 GB RTX PRO 6000 Blackwell Server Edition in an AWS g7e.4xlarge. A separate c7i.2xlarge in the same Availability Zone drove streaming chat requests with NVIDIA AIPerf. Each synthetic request had exactly 1,024 input tokens and 256 output tokens, verified against server usage. The client kept up to 32 requests in flight, replacing each completed request with the next. Average measured concurrency was 31.94 and 31.96 for the two settings.

The change was `--max-num-batched-tokens`, the maximum tokens vLLM can schedule across requests in an iteration. Both configurations used chunked prefill, 256 scheduler slots, FP8 weights, NVFP4 KV cache, a 40,960-token context limit and 90% GPU memory utilization. Prefix caching, thinking and multi-token prediction (MTP) were off. With chunked prefill, vLLM schedules pending decode work and can use the remaining token budget to process prompts. [vLLM scheduler documentation](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)

The service target had two parts. **Time to first token (TTFT)** had to be at most 500 ms from the client's request start. **Time per output token (TPOT)** had to average at most 30 ms over the 255 token intervals after the first token. A request counted toward **goodput** only if it met both. Aggregate throughput counts every completed output token over the measurement interval, including request drain. [NVIDIA’s guide to LLM inference metrics](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/)

## Where the latency targets split

| Scheduler budget (tokens/iteration) | Output throughput (tokens/s) | P95 TTFT (ms) | P95 TPOT (ms/token) | Met both targets (of 512 requests) | Goodput (requests/s) |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1,300 | 749 | 24.0 | 464 | 4.60 |
| 16,384 | 1,296 | 902 | 23.1 | 32 | 0.32 |

Each setting completed two 256-request windows. The table gives the median of the two window rates and percentiles, and sums the pass counts. Both P95 first-token times exceed 500 ms. The smaller budget still met that target for nine out of ten requests. To see the difference, read the share of requests at the deadline itself.

![Empirical distributions of client time to first token and time per output token for all 1,024 measured requests](assets/request-latency-cdf.png)

*Figure 2. Each curve gives the fraction of requests at or below the latency on the horizontal axis. At 500 ms the first-token curves are far apart. At 30 ms/token the decode curves both reach 100%. All 528 misses came from the first-token deadline. [Download the request timings](../../examples/rtx6000/request-latencies.csv).*

The result held in each repeat. With the smaller budget, 230 and 234 requests out of 256 qualified. With the larger budget, 24 and 8 qualified. Even the slowest request by average TPOT was under 24.5 ms/token.

## How both settings delivered the same output rate

For a fixed 256-token response, end-to-end time equals **TTFT + 255 × TPOT** under the client measurement definition. Pooling the 512 requests per setting shows where the time went.

| Scheduler budget (tokens/iteration) | Mean TTFT (ms) | Mean TPOT (ms/token) | Mean time after first token (ms) | Mean end-to-end time (s) |
|---:|---:|---:|---:|---:|
| 4,096 | 359.2 | 23.255 | 5,929.9 | 6.289 |
| 16,384 | 721.3 | 21.931 | 5,592.5 | 6.314 |

The larger budget added **362 ms** before the first token. It then saved about **1.32 ms per subsequent token**, or **337 ms** across the answer. That left only about 25 ms between the mean completion times. At nearly identical concurrency, the two configurations completed about five requests per second. Each emitted 131,072 output tokens across its two windows in roughly 101 seconds.

The server counters narrow the explanation. Mean vLLM queue time **fell from 43 to 10 ms per request** with the larger budget, while mean time in prefill **rose from 222 to 598 ms**. Mean server decode time fell from 5.93 to 5.59 s. Requests entered service sooner with the larger budget and spent longer in the phase leading to first output. These phase timings locate the delay. Identifying which batch composition or kernel produced it would require a scheduler or GPU trace.

## Choosing a concurrency for this workload

For a service targeting **at least 95% of requests** within both latency limits, I would start at **16 concurrent streams with the 4,096-token budget**. Across 384 requests it delivered 924 output tokens/s, P95 TTFT of 379 ms, P95 TPOT of 16.8 ms/token and 97.9% joint attainment. The 16,384-token budget also qualified at 16 streams, with 920 output tokens/s and 99.5% joint attainment. Its P95 TTFT of 497 ms left little margin against the first-token deadline. At 32 streams even the smaller budget fell short of 95%.

The automated report selects the larger budget at 16. Both budgets tied for the highest qualifying load, so the ranking used median goodput across the short screen and two longer windows. The larger budget delivered 3.57 qualifying requests/s against 3.53 for the smaller budget. My starting choice gives more weight to first-token latency and to meeting the 95% target in all three windows. In the short screen, 76 of 80 requests qualified with the smaller budget and 70 of 80 with the larger one.

![Measured aggregate output throughput versus requested concurrency on one RTX PRO 6000](assets/01-capacity.png)

*Figure 3. A and B are the 4,096- and 16,384-token budgets with MTP off. C uses the 4,096-token budget with MTP on. The dotted lines mark the report’s estimated saturation knees. The horizontal axis is requested concurrency.*

For a throughput-oriented service, B reached 3,125 output tokens/s at 256 requested streams. At 512 it reached 3,136 output tokens/s, a gain of about 0.3%, while P95 TTFT rose from 7.2 to 27.5 s. Each screen completed as many requests as its concurrency limit. NVIDIA’s AIPerf example uses three times that count. At the higher setting, observed concurrency averaged 400 including ramp-up and drain. Sustained operation at 512 streams would need a longer test. [NVIDIA AIPerf benchmark example](https://docs.nvidia.com/nim/benchmarking/llm/quickstart)

## MTP on natural prompts and the published B300 results

The closest comparison to the vLLM team’s B300 measurements comes from a second experiment. I enabled three-token MTP with the 4,096-token budget and replayed the same 32 first-turn SPEED-Bench prompts per category with MTP off and on. Generation stopped naturally or at 256 output tokens. Across 1, 4 and 16 concurrent requests, coding accepted 77–80% of draft tokens and gained 1.58–1.72× in aggregate output rate. Dialogue accepted 29–31% and gained 1.00–1.11×. Summarization gained 1.39–1.45×. These are throughput ratios for matched prompts with naturally varying response lengths.

![Measured throughput speedup from three-token MTP for coding, dialogue and summarization](assets/07b-speedup.png)

*Figure 4. Each point divides MTP-on output tokens/s by MTP-off output tokens/s for the same RTX scheduler, prompt set and requested concurrency. A value of 1.0 means the two windows delivered the same output rate.*

The vLLM team and Inferact published the following B300 results on December 4. The comparison uses **per-request** generation speed at one and four concurrent requests. The RTX ranges span the three category medians. [Published B300 measurements and launch command](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

| GPU and SPEED-Bench workload | Concurrency (requests) | Per-request output rate (tokens/s/request) | P50 TPOT (ms/token) | P50 TTFT (ms) |
|---|---:|---:|---:|---:|
| B300, published qualitative prompts | 1 | 514 | 1.91 | 46 |
| RTX PRO 6000, three category medians | 1 | 163–285 | 3.51–6.12 | 38–52 |
| B300, published qualitative prompts | 4 | 336 | 2.81 | 62 |
| RTX PRO 6000, three category medians | 4 | 112–181 | 5.53–8.93 | 65–112 |

Both studies used one GPU, the FP8 model and three-token MTP. The published B300 server enabled prefix caching. Its benchmark used temperature 1.0, top-p 0.95 and top-k 20. The RTX client disabled thinking, used temperature 0.7, top-p 0.8 and top-k 20, and ran with prefix caching off. The RTX rate is the median of each request’s inverse TPOT. The B300 publication supplies its per-request rate without specifying the aggregation formula or exact prompt mix. A hardware speedup estimate would require matched prompts, sampling, cache settings and rate definitions. [B300 protocol](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) · [RTX run conditions](../../examples/rtx6000/conditions.json)

## How the measurements compare with NVIDIA guidance

**Workload and load.** I used the same sampling settings and seed (42) for both scheduler budgets. For the fixed-length tests, the client suppressed the end-of-sequence stop and checked input and output counts against server usage. The 1,024-input, 256-output sweep ran from one stream to 512, beyond vLLM’s 256 scheduler slots. The SPEED-Bench tests covered three first-turn use cases with natural stopping. These choices follow NVIDIA’s guidance on controlling sequence lengths, sampling and concurrency. Production traffic with a different length distribution or bursty arrivals would need a separate measurement. [NVIDIA benchmark parameters and best practices](https://docs.nvidia.com/nim/benchmarking/llm/parameters) · [Recorded run conditions](../../examples/rtx6000/conditions.json)

**Latency and throughput.** AIPerf ran on a separate host in the same Availability Zone so the client timings include the network path. TTFT ends at the first nonempty content, TPOT averages the time from first to last content over the remaining output tokens, and output throughput uses the interval from the first request start through the last request end. The per-request decode rate in the B300 comparison uses inverse TPOT. NVIDIA’s separate end-to-end per-user rate includes the first-token wait. [NVIDIA metric definitions](https://docs.nvidia.com/nim/benchmarking/llm/metrics) · [NVIDIA guidance on client placement](https://docs.nvidia.com/nim/benchmarking/llm/quickstart)

**Warmup and repeatability.** After each server launch the harness checked readiness with one chat completion capped at eight tokens, outside the measured windows. It configured no workload warmup phase in AIPerf, so the records do not establish when performance stabilized at each load. NVIDIA’s AIPerf 0.14.0 guide recommends starting with five runs per setting. At 32 streams I ran two 50-second windows plus drain for each budget on one GPU, both larger-budget windows first. Figure 1 shows the observed ranges. The fixed order leaves possible time drift in the comparison, and the campaign does not estimate variation across hosts. [AIPerf warmup guidance](https://docs.nvidia.com/aiperf/v0.14.0/tutorials/load-patterns-scheduling/warmup-phase-configuration) · [AIPerf multi-run guidance](https://docs.nvidia.com/aiperf/v0.14.0/tutorials/metrics-analysis/multi-run-confidence-reporting)

The RTX experiment used vLLM `0.1.dev26393+gf247de72b` and model revision `96ea0a8503`. The CSV retains all 128 windows, including five overload windows with 792 cancellations. Of the 123 valid windows, 120 used the external client. The operating-point recommendations use valid external measurements. The four matched 32-stream windows, IDs 8000–8003, completed successfully. The EC2 compute estimate for the campaign, including provisioning retries and the load generator, was **$8.01** before storage, networking and taxes. [Per-window measurements (CSV)](../../examples/rtx6000/points.csv) · [Measured report and charts (ZIP)](review/benchlab-reports.zip)
