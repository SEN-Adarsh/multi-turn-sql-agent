# Model and adapter notes

The base policy is Qwen2.5-Coder-1.5B-Instruct at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. The local fetcher verifies the weight checksum before enabling the checkpoint. All neural policies consume the same tokenizer chat template, public SQLite state, and JSON tools. Inference uses greedy decoding, with a pilot ceiling of 192 tokens per action and 384 per episode. The direct and fixed-retry controls additionally restrict the workflow.

The supervised model adapts Q and V attention projections using LoRA rank 8 and scale alpha 16. Demonstrations include earlier tool observations as input and score only the emitted action and its end token. The reinforcement experiment starts from the supervised adapter. Each group samples four complete trajectories from one task with an unchanged intent. The initial reward is binary verified success. The visible-only ablation changes the training reward database while retaining the stronger evaluation grader.

The local runner records per-episode output tokens and elapsed time and saves adapter checkpoints with training cursors. See the actual run directories for completed steps, rewards and results. A checkpoint from an equal-reward group can have identical weights to its supervised parent. Such a checkpoint does not establish learning. Compare both task success and interruption behavior on the same held-out tasks before attributing a change to training.

The intended application is synthetic, read-only SQL research. The simulator answers fixed clarification topics. Robustness to other dialects and natural users requires separate evaluation.
