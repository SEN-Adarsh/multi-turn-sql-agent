# Multi-turn SQL agent

A reproducible experiment in asking clarifying questions, repairing SQL, and checking answers on private SQLite populations. Run commands from the project root using Python 3.11 or newer.

The completed L4 model comparison and verifier findings are summarized in [RESULTS.md](RESULTS.md). Full episode logs, adapters, training rollouts, and reports are under `runs/colab-full/`.

## Start with the April fixture

```sh
python -m sql_agent.demo
python -m unittest -v test_offline
python -m sql_agent.release
python -m sql_agent.report runs/offline/scripted.jsonl runs/offline/always-repeat.jsonl --out runs/offline/report
```

These commands need only Python. The demo shows the visible counts before revealing post-submission grading. The scripted policy is specific to the April example. The always-repeat comparison illustrates what happens when an agent guesses. View the generated table, plot and paired transcripts under `runs/offline/report`.

## Data and evaluation

The starter suite has four fully specified questions, four glossary questions, four private-preference episodes in two pairs, and four draft-review tasks. Every result contract currently requires exactly one integer. Public tools return a maximum of ten rows. The grader permits up to 1,000 rows, checks exact integer type and duplicate multiplicity, and rejects over-limit results. Every connection permits only reads of task tables and allowlisted functions. A SQLite VM instruction limit bounds expensive queries.

The generator assigns split roles before producing instances. Train uses 16 date seeds, with 256 task instances derived from four core SQL intents. Schema holdout changes two event tables into an activity log joined to a customer directory. Template holdout adds a per-customer frequency condition. Final prompts include alternate wording. The suite is deliberately small in independent family count. Inspect family-level results directly. Repeated dates, paraphrases, or tasks sharing the same reference query do not provide independent estimates of generalization.

`runs/offline/manifests.json` records split membership and hashes of complete fixtures. The audit reports repeated cases and the number of unique SQL mutations separately. A passing finite fixture suite cannot prove equivalence for all databases.

## Model experiments

Install the model dependencies in an isolated environment. The lock file records the local CPU setup. For other hardware use the four top-level pins in `requirements-model.txt` and an appropriate PyTorch build. Download the pinned checkpoint with `python fetch_model.py` (curl required), or allow Transformers to resolve the pinned revision during the first model run.

```sh
python -m pip install -r requirements-model.txt
python -m unittest -v test_training
python -m sql_agent.demonstrations
python -m sql_agent.evaluate --mode free --split dev --out runs/development/free.jsonl
python -m sql_agent.train sft --steps 16 --out checkpoints/sft
python -m sql_agent.train rl --adapter checkpoints/sft/step-16 --steps 4 --out checkpoints/grpo
python -m sql_agent.experiment --out runs/comparison
```

The experiment command runs direct, retry and free-tool baselines, selects an SFT checkpoint on development success, trains GRPO and the two controls, and evaluates the four held-out slices. Reusing the same output folder resumes completed arms. A group samples four trajectories with the same task and private preference, stored with prefix IDs, sampled IDs and rollout log probabilities. Training uses TRL's GRPO configuration and a custom multi-turn optimizer loop. The loss normalizes by generated action length per trajectory. The initial objective uses no reference KL term. Equal rewards yield zero update. All policies share the public renderer and the SQLite runner. SFT applies the loss solely to assistant action tokens conditional on the earlier public transcript.

Intermediate and final adapters include optimizer state, RNG state and data cursor. For example, extend the supervised run with `python -m sql_agent.train sft --out checkpoints/sft --steps 32 --resume`. Keep the same code, model revision, stage and reward settings when resuming. JSONL metrics record episode and step costs. Compare inference policies with identical budgets and manifests. CPU elapsed time and tokens are the available cost units on this machine.

## External evaluation

The manifest in `runs/external/subset.json` selects the first eligible primary Query task per database, ordered by instance ID, excluding setup or cleanup SQL. It records IDs, exclusions, dataset revision and source hash. Recreate it with `python -m sql_agent.external PATH_TO_PUBLIC_JSONL --out runs/external/subset.json`. Native scoring requires the upstream PostgreSQL fixtures, interaction simulator, and private test cases. The public Lite distribution has empty test cases for the selected tasks. An external success rate requires a completed native run with ground truth. See the [official setup and ground-truth instructions](https://github.com/bird-bench/BIRD-Interact/blob/451fe2c3518ee1cf908d8139e2913483bd519381/bird_interact_conv/README.md).

For native c-Interact integration, replace the system-model inference step with
`python -m sql_agent.bird_response --prompt_path INPUT --output_path OUTPUT --adapter CHECKPOINT`.
Keep upstream prompt construction, user simulation and final scoring in the native environment. The local bridge reads only the rendered public prompt. A frozen checkpoint, native simulator and private scoring package are required for the reported transfer run.

To reproduce an individual trace, use `python -m sql_agent.replay runs/offline/scripted.jsonl`. Run `python -m sql_agent.final_audit` for the separate handcrafted boundary and population counterexamples. The real-model development pilot uses `python -m sql_agent.pilot` and writes its paired report under `runs/pilot/report`. Its small sample is intended for diagnostics.
