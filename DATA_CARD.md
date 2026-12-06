# Data card

The internal corpus contains synthetic customer event records. Its purpose is to measure whether an agent resolves uncertainty from the correct source. In preference pairs, the initial prompt and public database are identical. The private preference is balanced within the pair. The visible answer can accidentally agree with the wrong interpretation.

The starter set has 16 episodes. Training uses 16 seeded groups of 16 tasks and includes public action histories with checked SQL targets. Development uses a distinct date seed. Four final manifests exercise familiar families, a directory-and-event-log schema, a repeated-event template, and their combination. Public initial prompts, generator provenance, fixture hashes and family counts are reproducible from the repository. Private means hidden from the policy at inference time. All synthetic evaluation materials are available to the experiment operator.

The independent replication unit is a family or an intent pair. The corpus has limited family diversity and scalar count outputs. It does not estimate general business-SQL performance, ranking accuracy, floating-point aggregation quality, or conversational helpfulness outside the four structured topics. Inspect the question text as well as topic selection when interpreting clarification rates.

The external selection manifest uses public metadata only. Keep external task outcomes separate from the internal suite and keep native test cases out of model inputs.
