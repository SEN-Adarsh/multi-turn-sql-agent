# Multi-turn SQL agent: model comparison

Run on an NVIDIA L4 with Qwen2.5-Coder-1.5B-Instruct. The repository revision was `937c2c9321901cffa6c960e6ac4517dde166be26`; dependencies were pinned to PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1, and TRL 0.23.1.

## Held-out results

Each slice contains 16 assigned episodes. Success requires the terminal SQL to pass every private fixture within the action budget.

| Slice | Direct | Retry | Free tools | SFT | GRPO | Continued SFT | Visible-only GRPO | GRPO, no questions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Familiar families | 2/16 | 0/16 | 0/16 | 12/16 | 15/16 | 13/16 | 15/16 | 12/16 |
| Unseen schema | 1/16 | 0/16 | 1/16 | 3/16 | 3/16 | 4/16 | 3/16 | 3/16 |
| Unseen template | 2/16 | 0/16 | 0/16 | 6/16 | 6/16 | 1/16 | 6/16 | 5/16 |
| Unseen schema and template | 1/16 | 0/16 | 0/16 | 5/16 | 4/16 | 0/16 | 4/16 | 4/16 |
| **All slices** | **6/64** | **0/64** | **1/64** | **26/64** | **28/64** | **18/64** | **28/64** | **24/64** |

SFT and GRPO improve strongly on familiar families. They do not show a reliable gain on the unseen schema slice, and results vary across the unseen template slices. The pooled GRPO advantage over SFT is 2 episodes out of 64; family counts are small, so this is not evidence of a broad generalization improvement.

GRPO asked the user in all 16 private-preference episodes, obtained the preference in all 16, and asked in none of the fully specified episodes. Disabling questions lowered familiar-slice success from 15/16 to 12/16; the no-question effect was 0 to +1 episode on each unseen slice. The agent solved 2/2 intent pairs only on the familiar slice.

## Training and controls

- SFT: 256 steps; development score peaked at 16/16 for steps 240 and 256. The selected checkpoint was step 240.
- GRPO: 64 updates, four trajectories per task; 8 groups had mixed rewards and 56 had equal rewards.
- Continued SFT: 2,381 steps and 1,311.7 seconds, compared with 1,339.1 seconds for GRPO.
- Visible-only GRPO: 64 updates. It had the same reward groups as GRPO and produced a byte-identical adapter. The verifier-quality ablation is inconclusive on this run.
- Peak allocated GPU memory was approximately 3.38 GB. Recorded GRPO inference used 9,243 generated tokens across 64 episodes and took 401.7 seconds in total.

## Verifier and acceptance checks

Seven offline/model unit tests passed. The April example and independent audit commands completed. The starter audit covered 16 task instances and 4 unique SQL mutations: 4 task-instance visible false accepts (the same distinct SQL mutation repeated), 0 private false accepts, and 0 false rejects among known-correct rewrites. The independent April counterexample audit found one visible false accept that failed private grading. Boundary, population, and prior-event counterexamples are recorded with their expected outcomes in the full audit artifacts.

## External benchmark

The BIRD-Interact Lite public selection is frozen at 18 primary Query tasks across 18 databases, with setup/cleanup and non-query tasks excluded. The public task records contain no private test cases for the selected tasks, so no native external score is reported. The subset IDs, revisions, source hash, and exclusions are saved in the full artifact package.

## Reproduce and inspect

The full episode logs, reports and plots, development checkpoints, training rollouts, adapters, verifier audits, and benchmark selection are in `runs/colab-full/` locally and in `sql-agent-final-results.tar.gz` in Downloads. The archive SHA-256 is `67f017d48bbb38c7fc950ae467855401b645d83bbb7bfe876be204b7a3701189`.

Run the starter CLI with `python -m sql_agent.demo`. Run offline acceptance with `python -m unittest -v test_offline test_training`, audit with `python -m sql_agent.final_audit` and `python -m sql_agent.verify`, and regenerate per-slice tables/plots using `python -m sql_agent.report` on that slice's eight JSONL logs.
