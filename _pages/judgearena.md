---
layout: page
permalink: /judgearena/
title: JudgeArena reports
description: Multilingual model evaluations with saved judgments and full-text examples.
nav: false
sitemap: false
---

[Prompt-concept heatmap]({{ '/judgearena/2026-12-03/leaderboard/#view=concepts' | relative_url }}) · [Leaderboard rankings and language comparisons]({{ '/judgearena/2026-12-03/leaderboard/' | relative_url }}).

Results from [JudgeArena](https://github.com/OpenEuroLLM/JudgeArena), using Gemma 4 31B IT as judge. Each report compares models on the same saved prompts and reference answers. Full completions, judge responses and missing-judgment counts are available in the readers.

## 3 December 2026

| Report                                  | Models with results | Prompts | Languages |
| --------------------------------------- | ------------------: | ------: | --------: |
| [Win rates by prompt concept][concepts] |                  15 |   2,000 |         5 |
| [Multilingual fluency][fluency]         |                  14 |   7,166 |        37 |
| [M-IFEval strict results][mifeval]      |                  16 |     891 |         3 |

The four DPO checkpoints appear alongside the earlier SFT and reference models. The SFT ablation results are intermediate checkpoints at steps 25k–28k, earlier than the final DPO parents. [Download the combined comparison table][table] to sort by metric; blank cells indicate no scored result. Elo ratings remain separate by language.

[![Model comparison][plot]][plot]

The concept report uses the fixed LMArena panel and [PrefScope annotations](https://huggingface.co/datasets/kbora/lmarena-prompt-concepts), with a choice of the top 25% or top 50% of positive activations per concept. Both cutoffs exclude weaker activations within each concept. Win rates count ties as half a win against the saved reference opponents. Concept names are proposed descriptions, and concepts can overlap.

Fluency measures linguistic quality against Qwen3.5-9B, excluding correctness and instruction following. M-IFEval uses deterministic reference-harness checks in English, French and Spanish. The plot shows point estimates; blank entries have no scored result.

Generation used temperature 0 and a non-thinking chat-template setting. DPO Elo and fluency generation used repetition penalty 1.05; M-IFEval and earlier runs retain their saved settings. Gemma judged both answer orders at temperature 0. [Data and source metadata][data] record the evaluation settings; [Elo intervals][ratings] are available separately.

[Previous snapshot: 1 December]({{ '/judgearena/2026-12-01/concepts/' | relative_url }}).

[concepts]: {{ '/judgearena/2026-12-02/concepts/' | relative_url }}
[fluency]: {{ '/judgearena/2026-12-02/fluency/' | relative_url }}
[table]: https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/resolve/505a7203a3b6f52a196166dcc08d4feca216aab4/2026-12-03/leaderboard-overall.csv?download=true
[mifeval]: https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/resolve/505a7203a3b6f52a196166dcc08d4feca216aab4/2026-12-03/mifeval-strict.csv?download=true
[plot]: https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/resolve/505a7203a3b6f52a196166dcc08d4feca216aab4/2026-12-03/model-comparison.png
[ratings]: https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/resolve/505a7203a3b6f52a196166dcc08d4feca216aab4/2026-12-02/elo-ratings.csv?download=true
[data]: https://huggingface.co/datasets/kbora/judgearena-evaluation-reports/tree/505a7203a3b6f52a196166dcc08d4feca216aab4
