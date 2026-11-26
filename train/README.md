# CAMEL training code (`train/`)

Supplementary training code for **CAMEL**. This is the **Qwen3-VL-8B-Instruct** pipeline (for downstream evaluation in `../eval/`, Base / Video-Zero / **CAMEL** Full are evaluated with the official Qwen3-VL-8B sampling parameters `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5` averaged over 3 seeds `{1111, 2222, 3333}`, while $\mathcal{D}_{\mathrm{val}}$ diagnosis and ablations use greedy decoding `temperature=0.0`); the Qwen3.5-9B/27B experiments used a similar method (same ST-KG, diagnosis, deficit-guided generation, and GRPO logic, with backbone-specific pools and configurations) whose backbone-specific scripts are not included here. Paper abbreviations for the 11 motif families (`det`, `cnt`, `wcnt`, `fst`, `nxt`, `chg`, `post`, `ord`, `btw`, …) are mapped to the longer names stored in code and data (`detail`, `count`, `count_far`, `first`, `later`, `change`, `act_after`, `order`, `between`, …) in the mapping file `gen/selfevo/family_mapping.json`. `gen/data/selfevo_val.jsonl` (33 questions, three per motif family) and `grpo/train_examples.jsonl` (55 questions, five per motif family) are examples we include. They are not the full diagnostic set or the full training set.

This directory is organized into two folders:

- **`gen/`**: ST-KG construction, capability diagnosis on the single frozen validation set $\mathcal{D}_{\mathrm{val}}$, and deficit-guided training question generation.
- **`grpo/`**: Two-node 8-GPU VERL GRPO launch script, format-verified MCQ reward function, and representative training data examples.

---

## Directory Structure

```
train/
├── gen/                            # 1. ST-KG Construction, Val Diagnosis & Deficit-Guided Synthesis
│   ├── run_build_val.sh            #    Step 1 (once): Build the frozen validation set D_val (LIST=...)
│   ├── run_eval_val.sh             #    Step 2 (each round): Evaluate policy on D_val -> val_guidance.json
│   ├── run_gen_train.sh            #    Step 3 (each round): Val-guided ST-KG motif synthesis -> train.parquet
│   ├── eval_selfevo_local.py       #    11-family validation evaluation client
│   ├── data/
│   │   └── selfevo_val.jsonl       #    CAMEL example only: 33 val probes (3 per family), not the full D_val
│   └── selfevo/                    #    Core ST-KG, diagnosis, routing, probing & compilation modules
└── grpo/                           # 2. GRPO Policy Optimization
    ├── run_grpo_qwen3vl_8b.sh      #    Step 4 (each round): 2-node 8-GPU VERL GRPO training launch script
    ├── reward_mcq.py               #    Rule-based reward: 1 only for Analyze: before correct Answer:
    └── train_examples.jsonl        #    CAMEL example only: 55 train items (5 per family), not the full train set
```

---

## End-to-End Workflow

1. **Build the frozen validation set $\mathcal{D}_{\mathrm{val}}$** — *run once before Round 1 using the base model on held-out videos (`LIST=/path/to/val_videos.json`). This overwrites the shipped 33-example `data/selfevo_val.jsonl` with the full set*:
   ```bash
   LIST=/path/to/val_videos.json bash gen/run_build_val.sh
   ```
2. **Evaluate the current model on $\mathcal{D}_{\mathrm{val}}$** — *run before each round $t$ to obtain per-family accuracies (`result_aligned.jsonl`) and the deficit routing plan (`val_guidance.json`). Arguments: served model name, output root, sample (`""` = all), frames, processes, max tokens*:
   ```bash
   bash gen/run_eval_val.sh Qwen3-VL-8B-Instruct ./outputs/results/r1 "" 32 250 65536
   ```
3. **Generate the training set (`train.parquet`) guided by the validation diagnosis** — *uses `val_guidance.json` to steer ST-KG subgraph sampling on the disjoint training videos (`LIST=/path/to/train_videos.json`; set `MODEL` to the served pre-update policy for the round)*:
   ```bash
   LIST=/path/to/train_videos.json bash gen/run_gen_train.sh 2 ./outputs/results/r1
   ```
4. **Run GRPO policy optimization**:
   ```bash
   ROUND=2 MODEL_PATH=/path/to/r1_ckpt bash grpo/run_grpo_qwen3vl_8b.sh
   ```
