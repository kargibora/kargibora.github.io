---
layout: page
permalink: /judgearena/
title: JudgeArena reports
description: Multilingual model evaluations with saved judgments and full-text examples.
nav: false
sitemap: false
---

Results from [JudgeArena](https://github.com/OpenEuroLLM/JudgeArena), using Gemma 4 31B IT as judge. Each report compares models on the same saved prompts and reference answers. The readers include full completions, judge responses and missing-judgment counts.

## 1 December 2026

| Report                                  | Models with results | Prompts | Languages |
| --------------------------------------- | ------------------: | ------: | --------: |
| [Win rates by prompt concept][concepts] |                  11 |   2,000 |         5 |
| [Multilingual fluency][fluency]         |                  10 |   7,166 |        37 |

[concepts]: {{ '/judgearena/2026-12-01/concepts/' | relative_url }}
[fluency]: {{ '/judgearena/2026-12-01/fluency/' | relative_url }}

The concept report uses the fixed LMArena panel and [PrefScope annotations](https://huggingface.co/datasets/kbora/lmarena-prompt-concepts). Concept slices use the top 25% of positive activations per concept and show observed win rates against the saved reference opponents. Concept names are proposed descriptions, and concepts can overlap.

The fluency report uses the multilingual sentence-continuation benchmark, with Qwen3.5-9B as baseline. Its rubric measures linguistic fluency, including grammar and repetition. It excludes correctness, helpfulness and instruction following.

Generation used temperature 0 and a non-thinking chat-template setting. Output limits were 4,096 tokens for the LMArena panel and 256 for fluency. Gemma judged both answer orders at temperature 0. The four newly announced DPO checkpoints are listed as pending, without scores.

[Data, CSV summaries and source checksums](https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/tree/9065c728998e81c0031d263c1e2463c20cfea055/2026-12-01) are stored with a pinned snapshot on Hugging Face. See the [data card](https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/blob/9065c728998e81c0031d263c1e2463c20cfea055/README.md) for sources, licenses and evaluation settings.
