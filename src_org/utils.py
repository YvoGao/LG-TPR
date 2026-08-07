"""Command-line configuration for LG-TPR experiments."""

import argparse


INTENT_DATASETS = {"banking77", "clinc150", "hwu64", "liu", "liu57", "oos"}


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate LG-TPR for episodic few-shot text classification."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name used for label verbalization")
    parser.add_argument(
        "--data-file",
        "--dataFile",
        dest="data_file",
        required=True,
        help="Directory containing train.json, valid.json, and test.json",
    )
    parser.add_argument(
        "--model-name-or-path",
        "--fileModel",
        dest="model_name_or_path",
        required=True,
        help="Hugging Face model ID or local pretrained-model directory",
    )
    parser.add_argument(
        "--tokenizer-name-or-path",
        "--fileVocab",
        dest="tokenizer_name_or_path",
        default=None,
        help="Optional tokenizer ID/path; defaults to --model-name-or-path",
    )
    parser.add_argument(
        "--config-name-or-path",
        "--fileModelConfig",
        dest="config_name_or_path",
        default=None,
        help="Optional model config ID/path",
    )
    parser.add_argument(
        "--output-dir",
        "--fileModelSave",
        dest="output_dir",
        required=True,
        help="Directory for checkpoints, configuration, and metrics",
    )
    parser.add_argument(
        "--experiment-name",
        "--commont",
        dest="experiment_name",
        default="LG-TPR",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num-way", "--numNWay", dest="num_way", type=int, default=5)
    parser.add_argument("--num-shot", "--numKShot", dest="num_shot", type=int, default=1)
    parser.add_argument(
        "--num-query",
        "--numQShot",
        dest="num_query",
        type=int,
        default=None,
        help="Queries per class; defaults to 25 for topic/review and 5 for intent data",
    )
    parser.add_argument(
        "--train-episodes",
        "--episodeTrain",
        dest="train_episodes",
        type=int,
        default=100,
    )
    parser.add_argument("--valid-episodes", dest="valid_episodes", type=int, default=100)
    parser.add_argument(
        "--test-episodes",
        "--episodeTest",
        dest="test_episodes",
        type=int,
        default=1000,
    )

    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", "--warmup_steps", dest="warmup_steps", type=int, default=100)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device (for example cpu, cuda, cuda:1); auto selects CUDA when available",
    )
    parser.add_argument(
        "--cuda-device",
        "--numDevice",
        dest="cuda_device",
        type=int,
        default=0,
        help="CUDA index used when --device=auto",
    )

    parser.add_argument("--max-length", type=int, default=250)
    parser.add_argument("--num-freeze", "--numFreeze", dest="num_freeze", type=int, default=6)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--dropout-rate", "--dropout_rate", dest="dropout_rate", type=float, default=0.1)
    parser.add_argument("--disable-lcra", action="store_true", help="Remove both LCRA operations")
    parser.add_argument("--disable-input-label-context", action="store_true")
    parser.add_argument("--disable-label-interaction", action="store_true")
    parser.add_argument("--disable-tgpr", action="store_true", help="Use support means without query refinement")
    parser.add_argument("--disable-uadp", action="store_true", help="Predict from refined prototypes only")

    parser.add_argument(
        "--num-anchors",
        "--k",
        dest="num_anchors",
        type=int,
        default=None,
        help="Top-R pseudo-anchors per class; defaults to 10 for topic/review and 5 for intent",
    )
    parser.add_argument("--relation-cost-weight", type=float, default=1.0, help="Eta in Equation (6)")
    parser.add_argument("--sinkhorn-epsilon", type=float, default=0.1, help="Entropy regularizer in Equation (7)")
    parser.add_argument("--sinkhorn-iterations", type=int, default=50)
    parser.add_argument("--anchor-weight", type=float, default=1.0, help="Rho in Equation (8)")
    parser.add_argument("--prototype-temperature", type=float, default=1.0, help="Tau in Equation (9)")
    parser.add_argument("--relation-loss-weight", type=float, default=1.0, help="Lambda_rel in Equation (11)")
    return parser


def apply_dataset_defaults(args):
    """Fill dataset-group defaults specified by the paper's evaluation protocol."""
    is_intent = args.dataset.lower() in INTENT_DATASETS
    if args.num_query is None:
        args.num_query = 5 if is_intent else 25
    if args.num_anchors is None:
        args.num_anchors = 5 if is_intent else 10
    return args


def validate_args(args) -> None:
    positive_ints = {
        "epochs": args.epochs,
        "num_way": args.num_way,
        "num_shot": args.num_shot,
        "num_query": args.num_query,
        "train_episodes": args.train_episodes,
        "valid_episodes": args.valid_episodes,
        "test_episodes": args.test_episodes,
        "attention_heads": args.attention_heads,
        "num_anchors": args.num_anchors,
        "sinkhorn_iterations": args.sinkhorn_iterations,
    }
    invalid = [name for name, value in positive_ints.items() if value <= 0]
    if invalid:
        raise ValueError(f"These options must be positive: {', '.join(invalid)}")
    if args.learning_rate <= 0 or args.prototype_temperature <= 0 or args.sinkhorn_epsilon <= 0:
        raise ValueError("learning rate, prototype temperature, and Sinkhorn epsilon must be positive")
    if args.relation_cost_weight < 0 or args.anchor_weight < 0 or args.relation_loss_weight < 0:
        raise ValueError("LG-TPR weighting coefficients must be non-negative")
    if args.num_freeze < 0:
        raise ValueError("--num-freeze cannot be negative")
