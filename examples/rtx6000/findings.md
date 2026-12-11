# Serving Qwen4 on one RTX PRO 6000

**For interactive requests with 1,024 input and 256 output tokens, start with scheduler A at 16 concurrent streams.** It delivered 924 output tokens/s at a median repeat-window P95 TTFT of 379 ms. Across two repeat windows, 97.9% of requests met both latency targets. Each target applies to the same request, with TTFT ≤ 500 ms and TPOT ≤ 30 ms.

The [interactive report](index.html) contains the curves and individual windows. Download the [repeat comparison](12-matched-validation.svg), [measurement conditions](conditions.json), [CSV](points.csv), [Parquet](points.parquet) or [cost estimate](campaign-cost.json). All charts in this packet come from GPU measurements.

## Scheduler behavior

A uses 4,096 batched tokens and B uses 16,384. Both use FP8 weights, NVFP4 KV, the FP8 indexer, chunked prefill, 256 scheduler slots, prefix caching disabled and thinking disabled. The 40,960-token context limit changes only for the 128K probe. EC2 instances, GPU and local weights stayed in place throughout measurement. vLLM restarted for configuration changes. The two repeats at each operating point were 50 seconds plus request drain. Entries below are medians across repeat windows and sample counts are summed.

| Scheduler | Requested streams | Requests | Output tok/s | P95 TTFT ms | P95 TPOT ms | Joint SLO | Good req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 4 | 160 | 391 | 177 | 9.6 | 100.0% | 1.53 |
| B | 4 | 152 | 377 | 175 | 10.1 | 100.0% | 1.47 |
| A | 16 | 384 | 924 | 379 | 16.8 | 97.9% | 3.53 |
| B | 16 | 384 | 920 | 497 | 16.3 | 99.5% | 3.58 |
| A | 32 | 512 | 1,300 | 749 | 24.0 | 90.6% | 4.60 |
| B | 32 | 512 | 1,296 | 902 | 23.1 | 6.2% | 0.32 |
| A | 128 | 1024 | 2,525 | 3375 | 49.0 | 0.0% | 0.00 |
| B | 128 | 1024 | 2,534 | 3306 | 47.8 | 0.0% | 0.00 |

At 32 streams, similar throughput hid a large difference in goodput. A served 4.60 qualifying requests/s against 0.32 for B. If 95% of requests must qualify, the 16-stream operating point is a more defensible choice. For a throughput-oriented service, B reached 3,125 output tokens/s at 256 requested streams in a shorter screen. Doubling the request limit to 512 increased this to 3,136, with P95 TTFT rising from 7.2 to 27.5 seconds. Average observed concurrency at 512 was 400. These high-load screens are directional capacity evidence.

## MTP on natural prompts

Each matched pair used 32 seeded SPEED-Bench first-turn prompts of the same category and natural stopping at a 256-token cap. The table shows aggregate output throughput with three draft tokens divided by the MTP-off result. The final column is the change in mean output length across the three concurrency levels.

| Category | 1 stream | 4 streams | 16 streams | Draft acceptance | Output-token difference |
|---|---:|---:|---:|---:|---:|
| Coding | 1.72× | 1.69× | 1.58× | 77–80% | -1.4 to +0.5 |
| Dialogue | 1.05× | 1.11× | 1.00× | 29–31% | -0.1 to +12.4 |
| Summarization | 1.40× | 1.45× | 1.39× | 58–59% | -1.9 to +5.7 |

MTP used scheduler A. The decision-time vote across matched screens was 10–9 for A. Including supplemental long-input screens after the decision gives B an 11–10 vote. Choose based on the workload and targets. MTP was not tested on B. The B300 reference in the report used a different GPU and workload protocol.

## Context, placement and efficiency

* Both 131,072-input, 256-output requests completed at one stream. Median TTFT was 4.21 s and median TPOT was 6.65 ms. This small sample establishes feasibility.
* On-box AIPerf throughput differed by less than 0.4% from the matched external A screens at 1, 128 and 256 streams. Other workloads, engines and tail behavior need their own placement tests.
* At A/16, the repeat medians were 351 W of GPU board power, 2.63 output tokens/J, and $1.20 per million output tokens using the serving host alone. This unit cost assumes the measured load is sustained.
* The full experiment had 128 windows, 16,235 attempted requests and 792 cancellations across five overload windows. Their native AIPerf phase counts were recovered and those windows were excluded from recommendations. Of the 123 valid windows, three used the on-box load generator.
* KV occupancy, board energy, queueing and preemptions are reported where available. Recurrent-state slot capacity was not exposed. Streaming gaps are observable content arrivals and can bundle multiple tokens. These closed-loop tests do not establish behavior under a bursty open-loop arrival process.

## Scope and cost

The measured pair was one g7e.4xlarge and one c7i.2xlarge in the same AWS Availability Zone. The campaign included earlier capacity and startup retries. The extension reused both measured instances. The estimated EC2 compute across all attempts was **$8.01**. Storage, network, public IPv4, requests and taxes can change the invoice. Elapsed time from first launch through verified final stack deletion was 142.2 minutes.

## Comparison with NVIDIA benchmarking guidance

The fixed-length capacity tests follow NVIDIA’s guidance on controlling sampling, input and output lengths, and concurrency. The 1,024-input, 256-output sweep extended from one stream past the 256 scheduler slots to 512 requested streams. The client checked token counts against server usage. External client timing includes the same-AZ network path. TTFT uses the first nonempty content, TPOT excludes that first-token wait, and aggregate output tokens/s includes drain. The 500 ms and 30 ms targets are specific to this experiment. [NVIDIA benchmark parameters](https://docs.nvidia.com/nim/benchmarking/llm/parameters) · [NVIDIA metric definitions](https://docs.nvidia.com/nim/benchmarking/llm/metrics) · [Run conditions](conditions.json)

The harness issued one startup chat request capped at eight tokens. It configured no AIPerf workload warmup phase to establish steady state at each load. At 32 streams the two 50-second windows per budget ran on one GPU, B twice followed by A twice. The bars show the observed range and the fixed order leaves possible time drift. NVIDIA recommends five runs as a starting point for run-to-run confidence estimates. Short screens with fewer than 100 responses provide weak P99 estimates. [AIPerf warmup guidance](https://docs.nvidia.com/aiperf/v0.14.0/tutorials/load-patterns-scheduling/warmup-phase-configuration) · [AIPerf multi-run guidance](https://docs.nvidia.com/aiperf/v0.14.0/tutorials/metrics-analysis/multi-run-confidence-reporting)

This study measured serving performance. Answer quality, between-host variation and day-to-day variation remain unmeasured.
