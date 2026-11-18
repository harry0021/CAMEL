# CAMEL: Capability-Aware Motif Self-Evolution for Video LLMs

CAMEL is a closed-loop self-evolution framework for video large language models. It uses only unlabeled videos. Task construction and capability diagnosis share one space of spatio-temporal graph motifs, so each round of supervision is steered toward the relational structures the current policy has not yet mastered.

<p align="center">
  <img src="CAMEL_main.png" alt="CAMEL overview: two-pass ST-KG construction, motif-wise diagnosis, deficit-guided question compilation, and graph-verified GRPO." width="100%">
</p>

## Method

Recursive self-training can reinforce the patterns a model already prefers when the generated questions do not expose which spatio-temporal structures are weak. CAMEL makes those structures explicit and uses them for both supervision and measurement.

**Two-pass spatio-temporal knowledge graph.** On each unlabeled video, the current policy first writes a coarse event chronicle, then revisits individual events with a finer observation. The two passes are fused into one hierarchical graph: persistent entity identities run along the timeline, and fine event cards keep the entities, actions, and facts grounded in the frames that support them.

**Shared motif space.** Questions and diagnostics are instances of the same 11 motif families, grouped in three tiers:

| Tier | What it asks | Families |
|---|---|---|
| Intra-event | A relation inside one event | detail, with, relation, count, count-far |
| Cross-event, two hops | A link between two events | first, later, change, act-after |
| Multi-event chain | An order or interval over three or more events | order, between |

**Deficit-guided compilation.** A frozen diagnostic set, built once from videos disjoint from training, is scored family by family. Lower mastery raises that family's share of the next training mixture. Compiled questions are checked against the graph, and a zero-frame blind probe drops items that the model can answer from the text alone. The policy is then updated with Group Relative Policy Optimization. The reward is whether a rollout's answer matches the graph-verified option. No external teacher, human labels, or downstream benchmark scores enter the loop. The updated policy builds the next round's graph and is diagnosed again.

## Released checkpoints

Weights are hosted at [huggingface.co/Harry0021/CAMEL](https://huggingface.co/Harry0021/CAMEL).

This repository is the evaluation code for those checkpoints. Download a checkpoint directory and pass it to `--model`. The evaluation script and its protocol are documented in `README.md`.

## Results

CAMEL is evaluated for up to five recursive rounds on Qwen3-VL-8B-Instruct and for three rounds on Qwen3.5-9B and Qwen3.5-27B. The benchmarks are VideoMME-Long, Video-Holmes, LongVideoBench, LVBench, and MLVU, together with the four Video-Oasis subsets that remove questions solvable without the video.

Under a matched 32-frame budget on Qwen3-VL-8B-Instruct, CAMEL stays above Video-Zero and VisPlay on the five-benchmark average in every round. The full-benchmark average peaks at 52.78% in round 4, +0.57 percentage points over the base model. On Video-Oasis it rises from 25.90% to 27.20% in round 5, +1.30 percentage points. On Qwen3.5-9B and Qwen3.5-27B, the five-benchmark average peaks at 55.85% (+2.72) and 59.00% (+1.04).

Reported Qwen3-VL-8B numbers for the base model, Video-Zero, and CAMEL use `--official` with seeds `1111,2222,3333`. VisPlay and the component ablations use `--greedy`. On Qwen3.5, the evolved checkpoints use `--greedy`. The off-the-shelf Qwen3.5 base models in the paper are scored at temperature 1.0; this script's official preset is the Qwen3-VL setting (temperature 0.7) and does not reproduce that base-model configuration.
