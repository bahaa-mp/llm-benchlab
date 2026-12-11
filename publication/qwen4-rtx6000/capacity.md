# How many concurrent requests can one RTX PRO 6000 serve?

Qwen4-35B-A3B-FP8 · Single 96 GB GPU · LLMOps deployment guide · Updated December 11, 2026

We measured how many streaming Qwen4 requests one 96 GB RTX PRO 6000 could serve at once. For interactive chat, we wanted at least 95% of requests to receive a first token within 500 ms and average at most 30 ms per output token after that.

## Results on one RTX PRO 6000

**For 1,024 input tokens and 256 output tokens, start with 16 concurrent streams on the [baseline scheduler (A)](#appendix-1-baseline-scheduler-a).** At 16 streams, 376 of 384 requests met both deadlines (97.9%). At 32, throughput rose from 924 to 1,300 output tokens/s, but the P95 wait for the first token rose from 0.38 to 0.75 seconds. Only 464 of 512 requests qualified (90.6%). Sixteen was the highest passing load in the repeats. The experiment did not sample 17–31 streams.

**Request length changed the answer.** With 128 input and 128 output tokens, the highest qualifying load was 64 streams. With 8,192 input and 256 output tokens, it was one. With 32,768 input and 256 output tokens, neither tested scheduler budget met the objective even at one stream.

[Results by request length](#how-prompt-and-answer-length-change-the-limit) · [B300 comparison](#what-the-published-b300-deployment-tells-an-operator) · [Experiment details](#how-we-performed-the-experiment)

## What users gain and lose as concurrency rises

For the standard 1,024-in, 256-out request, the table follows A from four streams up to the first repeated load where every request missed a deadline. The final two rows show where the [larger scheduler budget (B)](#appendix-2-larger-scheduler-budget-b) stopped buying appreciably more throughput. “Good req/s” counts answers per second that met both deadlines. P95 is the 95th percentile within a window. Finish time includes the first-token wait.

| Configuration / streams | Output tokens/s | Completed req/s | P95 first token | P95 finish | Met both targets | Good req/s |
|:---|---:|---:|---:|---:|---:|---:|
| A / 4 | 391 | 1.53 | 0.18 s | 2.63 s | 100% | 1.53 |
| A / 16 | 924 | 3.61 | 0.38 s | 4.56 s | 97.9% | 3.53 |
| A / 32 | 1,300 | 5.08 | 0.75 s | 6.72 s | 90.6% | 4.60 |
| A / 64 | 1,862 | 7.27 | 1.84 s | 10.13 s | 15.6% | 1.14 |
| A / 128 | 2,525 | 9.86 | 3.38 s | 15.68 s | 0% | 0 |
| B / 256 | 3,125 | 12.21 | 7.22 s | 20.91 s | 0% | 0 |
| B / 512 | 3,136 | 12.25 | 27.54 s | 41.71 s | 0% | 0 |

**From 16 to 32 on A**, the GPU delivered 41% more output per second. The first-token wait at P95 nearly doubled, and the median per-request decode rate fell from 61 to 43 tokens/s. More requests still finished within target each second (3.53 to 4.60), even as a smaller share qualified. At 64, another increase in total throughput came with a drop to 1.14 qualifying requests/s. At 128, none of the 1,024 requests in the repeats qualified.

**From 256 to 512 on B**, throughput increased just 0.3%. The P95 wait for the first token grew by more than 20 seconds, and the P95 time to finish almost doubled. The two short screens completed 256 and 512 requests respectively. With the limit set to 512, only 400 requests were in flight on average across ramp-up and drain. For batch work that can tolerate these waits, 256 requested streams already delivered almost the entire measured output rate.

![Output rate rises with concurrency while the share of requests meeting both deadlines falls](assets/capacity-tradeoffs.png)

*Figure 1. Aggregate output and the share of requests meeting both deadlines for 1,024 input and 256 output tokens. Filled markers show the median of two repeat windows and open markers show a single short screen. Lines connect tested loads. The dashed line marks 95% attainment. [Multi-token prediction (C)](#appendix-3-speculative-decoding-c) had screens only. The [long-context configuration (L)](#appendix-4-long-prompts-l) used a different prompt length.*

## How the four configurations performed

| Configuration | Measurement windows | Capacity shown by these measurements |
|:---|:---|:---|
| A · baseline | 64, including three client-placement checks | **16 streams** met the 95% target on the standard request in the short screen and both longer repeats. Highest load tested for that request was 256, averaging 212 in flight. |
| B · larger budget | 45 | **16 streams** met the target in the repeats (382/384), with P95 first token at 497 ms. Its short screen reached 87.5% (70/80). At 32, only 32/512 qualified in the repeats. |
| C · multi-token prediction | Nine fixed-length screens and nine natural-prompt windows | **4 streams** was the highest standard load that met the target (37/37). At 16, C delivered 1,059 tokens/s but only 86/94 qualified. At 256 requested streams, output rose to 2,680 tokens/s and P95 first-token wait reached 16.10 s. |
| L · long context | One probe window | **1 stream tested** with two sequential 131,072-token prompts. Both completed, neither qualified, and median first-token wait was 4.21 s. The experiment did not measure simultaneous long-context requests. |

## How prompt and answer length change the limit

The table shows workloads with a measured operating point or a clear miss at one stream. For other tested workloads, see the measurement data. The experiment used one request shape at a time, so a service that mixes short and long prompts can have a different limit. [Per-window measurements](../../examples/rtx6000/points.csv)

| Input → output tokens | Configurations tested | Highest load meeting the criteria | What happened at higher load |
|:---|:---|:---|:---|
| 128 → 128 | A | **64**. All 384 qualified, at 17.62 req/s. | At 128, 25.38 req/s completed and none qualified. At 512, A reached 33.57 req/s with 448 in flight on average. |
| 1,024 → 256 | A, B, C | **16** for A and B in the repeats. **4** for C in a screen. | At 32, A, B and C all fell below 95%. Their measured attainment was 90.6%, 6.25% and 82.5%, respectively. |
| 8,192 → 256 | A, B | **1** for both. Each longer window qualified 27/27. | At 4, only 11/24 qualified on A and 6/24 on B. Both completed valid windows at 128. At 256, cancellations invalidated both windows. |
| 32,768 → 256 | A, B | **None observed.** Even at one stream, P95 first-token latency was 1.02 s on A and 0.95 s on B. | Both completed windows at 32 with zero attainment. At 64, both windows had cancellations. |
| 131,072 → 256 | L | **None observed.** Both requests missed the first-token deadline at one stream. | One stream was the only load tested. |

## What multi-token prediction changed on natural prompts

**At 16 requested streams, enabling three-token prediction on baseline A raised aggregate coding throughput by 58% and summarization throughput by 39%. Dialogue gained less than 0.1%.** Every request met both deadlines in all 27 natural-prompt windows. Sixteen was the highest load requested, and the client did not keep every slot busy throughout each window.

| At 16 requested streams | A output tokens/s | B output tokens/s | C output tokens/s | P95 finish time, A → C | C mean in flight |
|:---|---:|---:|---:|---:|---:|
| Coding | 921 | 897 | 1,453 | 4.46 → 2.91 s | 15.1 |
| Dialogue | 973 | 948 | 973 | 4.03 → 4.10 s | 14.2 |
| Summarization | 704 | 701 | 977 | 5.05 → 3.32 s | 12.5 |

With C, going from one to 16 requested coding streams raised aggregate output from 271 to 1,453 tokens/s while P95 time to finish rose from 1.03 to 2.91 s. For summarization all three configurations averaged only 12.5–13.0 requests in flight, so the 32 successes per configuration leave sustained 16-stream capacity open. The campaign did not score answer quality.

## Operating the RTX deployment

| Production decision | Starting point from the campaign | Signal to watch |
|:---|:---|:---|
| Set the chat admission limit | For 1,024-in, 256-out traffic with the stated 95% objective, start with A at 16 outstanding requests per GPU. When those slots are busy, route excess requests to a replica with room if available. Include any gateway wait in the first-token deadline. | Count the share meeting **both** deadlines from the user's request start. At 32 streams, goodput rose from 3.53 to 4.60 qualifying requests/s while attainment fell below 95%. |
| Schedule latency-tolerant batch work | For the same request length, B at 256 requested streams delivered 3,125 output tokens/s in a short screen. | Compare the extra tokens/s with job finish time before adding concurrency. At 512 the gain was 0.3%, while P95 finish time rose from 20.91 to 41.71 s. |
| Roll out MTP | Coding is the strongest candidate in these samples. At 16 requested streams C improved aggregate output by 58% over A for coding, 39% for summarization and less than 0.1% for dialogue. | Compare output rate, answer length and P95 finish time **by prompt category**. At that load coding finished faster at P95 (4.46 → 2.91 s), while dialogue took 4.03 → 4.10 s. |
| Admit long prompts | Give long prompts their own budget. With 8,192 input and 256 output tokens, one stream qualified on A and B. With 32,768 input tokens, even one stream missed the 500 ms first-token objective in both configurations. | Track first-token latency by prompt length. The 131,072-token probe established that two sequential requests fit in memory. Concurrent long requests and traffic mixing long and short prompts remain unmeasured. |

**When throughput looks healthy but users wait longer**, compare the first-token and decode times for the same workload. At 32 streams, A and B both produced about 1,300 output tokens/s. Every request met the per-token deadline, yet 464/512 met both deadlines on A and only 32/512 on B. Server-side mean queue time actually fell from 43 to 10 ms with B, while mean prefill time rose from 222 to 598 ms. A queue-only alert would have missed the regression. Track client first-token time and joint attainment alongside server queue and prefill time when changing scheduler settings. [Request-level timings](../../examples/rtx6000/request-latencies.csv) · [Scheduler analysis](article.md)

**When comparing serving cost**, count the answers that met the objective. At 32 streams, A and B cost about $0.85 and $0.86 per million generated tokens. Per 1,000 answers meeting both deadlines, the serving-host estimates were **$0.24 on A and $3.51 on B**. Neither 32-stream setting reached 95% attainment. At A/16, the corresponding estimate was $0.31 per 1,000 qualifying answers with 97.9% attainment.

**When your service objective differs**, the 32-stream A/B repeats have paired first-token and per-token timings for every request. You can count how many requests meet your two deadlines directly from those rows. At other loads, the saved windows give the original joint pass rate and separate latency percentiles. For a different traffic mix or a new deadline that those summaries cannot resolve, use the nearest measured loads to narrow a production canary. [32-stream timing data](../../examples/rtx6000/request-latencies.csv) · [Per-window data](../../examples/rtx6000/points.csv)

**Why start with A when the automated report selects B?** Both qualified at 16 streams, the highest eligible load. The automated ranking breaks that tie on median goodput across one short screen and two longer windows per configuration. B delivered 3.57 qualifying requests/s and A delivered 3.53. For interactive chat, A left more room under the 500 ms first-token deadline. Its median P95 in the longer windows was 379 ms, compared with 497 ms for B. A also met the 95% target in its short screen, where B reached 87.5%.

## What the published B300 deployment tells an operator

The vLLM team and Inferact reported **514 output tokens/s per request** on one B300 at one stream and **336** at four streams. At the same loads, the RTX coding result was **285 and 181**. The closest RTX comparison is configuration C with three-token MTP on natural prompts. The 1,300 tokens/s seen earlier at 32 streams counts output across all requests on a different workload. [Published B300 measurements](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

| Deployment and SPEED-Bench prompts | Decode tokens/s per request, 1 stream | Decode tokens/s per request, 4 streams | Median first-token wait, 1 → 4 streams | Median time per output token, 1 → 4 streams |
|:---|---:|---:|---:|---:|
| B300 · published qualitative prompts | 514 | 336 | 46 → 62 ms | 1.91 → 2.81 ms |
| RTX PRO 6000 · coding | 285 | 181 | 42 → 72 ms | 3.51 → 5.53 ms |
| RTX PRO 6000 · dialogue | 163 | 112 | 38 → 65 ms | 6.12 → 8.93 ms |
| RTX PRO 6000 · summarization | 235 | 146 | 52 → 112 ms | 4.26 → 6.86 ms |

At one stream, the B300's 46 ms median first-token wait falls inside the RTX categories' 38–52 ms range. Once generation started, the B300 reported a shorter median time per output token than any of those RTX categories. Sampling and prefix caching differed, and the B300 publication leaves its exact prompt mix unspecified. The gap cannot be attributed to hardware alone. Sizing a B300 replica for a 95% joint deadline would require the share of requests meeting both deadlines at the intended load.

## How we performed the experiment

**Deployment and load.** We served Qwen4-35B-A3B-FP8 with vLLM on one AWS g7e.4xlarge and used NVIDIA AIPerf on a separate c7i.2xlarge in the same Availability Zone. A stream was one outstanding request, including time waiting for the server. The client replaced each completed request until it reached the window's stopping condition. The three on-host checks used A at 1, 128 and 256 streams. Their output rates differed by less than 0.4% from the matched external screens. [Recorded run conditions](../../examples/rtx6000/conditions.json)

**Capacity and latency.** A tested load qualified when at least 95% of attempts met both deadlines, at least 20 requests completed and average in-flight load reached at least 90% of the requested concurrency. The client measured time to the first content and average time per subsequent output token for each request. Goodput counts qualifying answers per second. Attainment divides the number qualifying by total attempts.

The source contains 128 windows from one GPU. Of these, 120 valid windows used the external client, three valid windows used an on-host client, and five overload screens recorded 792 cancellations as the drain period expired. The failed screens are evidence of overload within the benchmark time budget. They do not identify a hardware failure or an absolute concurrency ceiling.

At each fixed workload, configuration and load, this analysis prefers the longer repeat windows, then uses short screens where repeats are unavailable. Rates and P95 values are medians of the selected window statistics. We pool the pass and attempt counts across those windows for attainment. The A/B headline loads at 4, 16, 32 and 128 each have **two** longer windows per configuration. The two-window design supplies an observed range on one host. Run-to-run confidence, bursty arrivals and a production traffic mix remain unmeasured. [Per-window measurements (CSV)](../../examples/rtx6000/points.csv) · [32-stream request timings (CSV)](../../examples/rtx6000/request-latencies.csv)

**Natural prompts and the B300 comparison.** We replayed the same 32 first-turn SPEED-Bench prompts per category across A, B and C at 1, 4 and 16 requested streams, with natural stopping or a 256-output-token cap. Each category and load had one window per configuration. For the comparison at one and four streams, both deployments used one GPU, FP8 weights and three draft tokens. The B300 recipe enabled prefix caching and used temperature 1.0 and top-p 0.95. The RTX run disabled prefix caching and thinking and used temperature 0.7 and top-p 0.8. The RTX decode rate is the median of the individual requests' decode rates. The B300 post leaves its exact prompt mix and rate aggregation unspecified. The six RTX comparison windows have `seq` 102–107 in the CSV. [B300 protocol](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) · [RTX measurement windows](../../examples/rtx6000/points.csv)

**Serving cost.** We multiplied the campaign's recorded $3.99816 per serving-host hour by the measured hours including drain, then divided by generated tokens or qualifying answers. The estimates cover the serving host during those windows and exclude idle time between windows and other service costs. [Recorded host rate](../../examples/rtx6000/conditions.json) · [Original benchmark report](article.md)

## Appendix 1. Baseline scheduler (A)

**A was the reference for ordinary streaming chat.** vLLM could schedule up to **4,096 tokens per iteration**, shared across requests processing their prompts and requests generating their next tokens. A separate setting allowed up to **256 active sequences**. Additional client requests could wait in the queue. Each sequence had a **40,960-token context limit**, and multi-token prediction was off.

The experiment used A to establish how first-token latency and output rate changed as concurrency rose, then reused it to compare short requests, long answers and client placement. All four configurations ran the same FP8 model on one 96 GB GPU with an NVFP4 key/value cache, chunked prompt processing, prefix caching off and thinking off. [Recorded run conditions](../../examples/rtx6000/conditions.json)

## Appendix 2. Larger scheduler budget (B)

**B tested whether giving the scheduler four times the token budget changed the trade-off between first-token wait and total throughput.** It raised the limit from **4,096 to 16,384 tokens per iteration**. The 256 active-sequence slots, 40,960-token context limit and MTP-off setting matched A. That made the effect of the token budget directly comparable at matched loads.

The experiment plan specified these two budgets and allocated the remaining run time to testing prediction and long context on one selected budget. The run record gives no further reason for the exact values of 4,096 and 16,384. Intermediate budgets were untested, so the results support a choice between the two measured settings.

## Appendix 3. Speculative decoding (C)

**C tested whether drafting up to three output tokens at a time could finish answers faster.** It enabled three-token MTP on A and kept A’s 4,096-token budget, 256 slots and 40,960-token context. Replaying the same coding, dialogue and summarization prompts with A and C made it possible to measure how much prediction helped each workload.

The plan selected the parent scheduler from the matched A/B screens available at the time. Each screen pair gave one vote to the configuration with higher goodput, breaking ties on higher output rate and then lower P95 first-token latency. **A won 10–9**, so it became the MTP-off control for C and supplied the budget for L. Including later long-input screens would reverse the vote to 11–10 for B. The campaign did not test MTP with B’s larger budget.

## Appendix 4. Long prompts (L)

**L tested whether this GPU could complete a request with a 131,072-token prompt and a 256-token answer.** That prompt exceeds the ordinary 40,960-token context limit. L raised the limit to **131,584 tokens**, allowed **four active sequences**, and kept A’s 4,096-token scheduler budget with MTP off.

The client submitted two requests, one at a time, so the probe measured whether a single long request fit and how long it took to start answering. Four was the configured slot count. One was the measured concurrency.
