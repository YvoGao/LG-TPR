# LG-TPR: Label-Guided Transductive Prototype Refinement

**English** | [简体中文](README.md)

This repository implements **Label-Guided Transductive Prototype Refinement for Few-Shot Text Classification**. The original LAQDA codebase has been upgraded to implement the complete LG-TPR pipeline for episodic meta-training and transductive meta-testing.

In each episode, LG-TPR jointly uses three sources of task-specific information: the labeled support set, the textual names of the candidate classes, and the complete unlabeled query batch. Query labels are never accessed at test time. The queries are used only as unlabeled distributional evidence for prototype refinement.

## Method Overview

Each `N-way K-shot` episode passes through three consecutive stages:

1. **LCRA - Label-Conditioned Representation Adaptation**
   - Each text is encoded together with all candidate labels in the current episode.
   - Every label is also encoded independently. Multi-head self-attention explicitly models text-label and label-label interactions.
2. **TGPR - Transport-Guided Prototype Refinement**
   - Initial prototypes are computed as class-wise means of the support representations.
   - A shared MLP relation predictor estimates a semantic query-class distribution.
   - Squared Euclidean distances and negative log relation probabilities form a relation-aware cost matrix. Balanced optimal transport is solved with Sinkhorn iterations.
   - For every class, the Top-R queries with the largest transport masses are combined into a weighted pseudo-anchor and used to refine the prototype.
3. **UADP - Uncertainty-Aware Dual-View Prediction**
   - The model computes both a geometric prediction from the refined prototypes and a semantic prediction from the shared relation predictor.
   - Their entropy ratio determines a query-specific fusion weight.

The training objective is the sum of the cross-entropy loss on the final dual-view prediction and an auxiliary cross-entropy loss on the relation prediction. The implementation maps to the paper as follows:

| Paper component | Implementation |
|---|---|
| LCRA, Equations (1)-(3) | `src_org/encoder.py::LabelConditionedEncoder` |
| Initial prototypes, Equation (4) | `src_org/lgtpr.py::initial_prototypes` |
| Relation prediction, Equation (5) | `src_org/encoder.py::MyModel` |
| Relation-aware cost and Sinkhorn, Equations (6)-(7) | `src_org/lgtpr.py::sinkhorn_transport` |
| Pseudo-anchors and prototype update, Equation (8) | `src_org/lgtpr.py::transport_guided_refinement` |
| Prototype prediction and entropy-guided fusion, Equations (9)-(10) | `src_org/lgtpr.py::uncertainty_aware_fusion` |
| Joint training objective, Equation (11) | `src_org/losses.py::LGTPRLoss` |

## Installation

Python 3.9 or later is recommended. The correct CUDA build of PyTorch depends on your local driver. If `pip install -r requirements.txt` does not install the required CUDA build, install PyTorch first by following the [official PyTorch instructions](https://pytorch.org/get-started/locally/), and then install the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Topic and review classification experiments use `bert-base-uncased`. Intent classification experiments should use the PROTAUG domain-adapted BERT checkpoint described in Section 5.4 of the paper. A model argument may be either a Hugging Face model ID or a local directory.

## Data

The repository includes preprocessed few-shot splits for eight datasets:

- Topic/review classification: HuffPost, Amazon, Reuters, and 20News
- Intent classification: Banking77, HWU64, Liu57, and Clinc150 (`OOS` in the directory tree; out-of-scope examples are not used)

Each split has the following structure:

```text
data/<dataset>/few_shot/<split>/
├── train.json
├── valid.json
└── test.json
```

Every line is a JSON object containing at least `sentence` and `label`. The episodic sampler groups support and query examples by class and ensures that the two sets do not overlap.

## Running a Single Experiment

The following command runs a 5-way 1-shot experiment on HuffPost:

```bash
python src_org/main.py \
  --dataset HuffPost \
  --data-file data/HuffPost/few_shot/01 \
  --model-name-or-path google-bert/bert-base-uncased \
  --output-dir results/HuffPost/1-shot/seed-42 \
  --num-shot 1 \
  --num-query 25 \
  --num-anchors 10 \
  --seed 42
```

The program automatically falls back to the CPU when CUDA is unavailable. You can explicitly select a device with `--device cpu`, `--device cuda:1`, or `--cuda-device 1`.

## Reproducing the Experiments

The paper evaluates 5-way 1-shot and 5-shot tasks. Each training, validation, and test epoch contains 100, 100, and 1,000 episodes, respectively. Final results are averaged over five random seeds. The scripts use split `01` and seeds `13 21 42 87 100` by default; both can be overridden through environment variables.

Topic and review classification:

```bash
MODEL_PATH=/path/to/bert-base-uncased SPLIT=01 CUDA_DEVICE=0 bash run.sh
```

Intent classification:

```bash
INTENT_MODEL_PATH=/path/to/domain-adapted-bert SPLIT=01 CUDA_DEVICE=0 bash run_intent.sh
```

If the four intent datasets use different checkpoints, set `BANKING77_MODEL_PATH`, `CLINC150_MODEL_PATH`, `HWU64_MODEL_PATH`, and `LIU57_MODEL_PATH` separately.

The paper describes 25 queries per class for the topic/review datasets. However, each class in the bundled Reuters split contains only 20 examples. To preserve disjoint support and query sets in the 5-shot setting, `run.sh` uses 15 queries per Reuters class.

## Main Options

Settings explicitly reported in the paper are provided as defaults or reproduction-script arguments:

| Option | Default | Description |
|---|---:|---|
| `--num-way` | 5 | Classes per episode |
| `--num-shot` | 1 | Support examples per class |
| `--num-query` | 25 for topic/review; 5 for intent | Query examples per class |
| `--train-episodes` | 100 | Training episodes per epoch |
| `--valid-episodes` | 100 | Validation episodes per epoch |
| `--test-episodes` | 1000 | Test episodes |
| `--learning-rate` | `1e-6` | AdamW learning rate |
| `--patience` | 20 | Early-stopping patience based on validation accuracy |
| `--num-anchors` | 10 for topic/review; 5 for intent | Number of pseudo-anchors R per class |

The paper states that `eta`, the optimal-transport entropy regularizer, `rho`, `tau`, and the relation-loss weight are selected on validation episodes, but does not report their exact values. The implementation exposes them as explicit options:

- `--relation-cost-weight`: `eta` in Equation (6)
- `--sinkhorn-epsilon` and `--sinkhorn-iterations`: Sinkhorn settings for Equation (7)
- `--anchor-weight`: `rho` in Equation (8)
- `--prototype-temperature`: `tau` in Equation (9)
- `--relation-loss-weight`: `lambda_rel` in Equation (11)

The defaults are runnable starting points. For formal reproduction, tune them only on validation episodes and keep them fixed during testing.

Component ablations are available through `--disable-lcra`, `--disable-tgpr`, and `--disable-uadp`. The two internal LCRA operations can also be disabled separately with `--disable-input-label-context` and `--disable-label-interaction` for the fine-grained analysis in the paper.

## Outputs

Each output directory contains:

- `config.json`: complete command-line configuration
- `best_model.pt`: model state, epoch, and validation score for the best checkpoint
- `history.jsonl`: training and validation metrics for every epoch
- `test_metrics.json`: final test metrics
- `results.csv`: tabular results for the run

The primary metric is episode query classification accuracy. Checkpoint selection uses validation accuracy only.

## Quick Checks

Run the syntax check without downloading a pretrained model:

```bash
python -m compileall src_org tests
```

After installing the dependencies, run the tests for the core mathematical operations:

```bash
python -m unittest discover -s tests -v
```

## Citation

The publication venue and final bibliographic information are not given in the supplied manuscript. Until they become available, cite it as a manuscript:

```bibtex
@article{gao2026lgtpr,
  title   = {Label-Guided Transductive Prototype Refinement for Few-Shot Text Classification},
  author  = {Gao, Yunlong and Liu, Xinyue and Pang, Guangyang and Liang, Wenxin and Zong, Linlin and Zhang, Xianchao},
  year    = {2026},
  note    = {Manuscript}
}
```

The dataset splits originate from ContrastNet. This repository evolved from the public LAQDA code structure.
