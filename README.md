# CAMEL: Capability-Aware Motif Self-Evolution for Video LLMs

CAMEL is a closed-loop self-evolution framework for video large language models. It uses only unlabeled videos. Task construction and capability diagnosis share one space of spatio-temporal graph motifs, so each round of supervision is steered toward the structures the current policy has not yet mastered.

<p align="center">
  <img src="CAMEL_main.png" alt="CAMEL overview: two-pass ST-KG construction, motif-wise diagnosis, deficit-guided question compilation, and graph-verified GRPO." width="100%">
</p>

## Method

CAMEL builds a hierarchical spatio-temporal knowledge graph in two passes. A coarse chronicle lays out the events, then a finer pass revisits each event. The two passes are fused so entity identities stay on the timeline and the facts stay on the event cards.

Questions and diagnostics use the same 11 motif families in three tiers: relations inside one event, links between two events, and chains across three or more events. A fixed diagnostic set, built from videos disjoint from training, scores each family. Lower mastery raises that family's share of the next training mixture. A zero-frame blind probe drops questions the model can answer from the text alone. The policy is then updated with Group Relative Policy Optimization on the graph-verified items, and the next round starts from the updated policy.

## Checkpoints

Weights: [huggingface.co/Harry0021/CAMEL](https://huggingface.co/Harry0021/CAMEL).

This repository is the evaluation code. Download a checkpoint and pass its directory to `--model`. The script options and protocol are in `README.md`.

## Run

```bash
python eval_dalign.py --dataset mlvu --model /path/to/checkpoint --out ./results \
    --official --seeds 1111,2222,3333
```

`DATASET` can be `videomme-long`, `videoholmes`, `longvideobench`, `mlvu`, or `lvbench`. `--greedy` is the deterministic single pass.
