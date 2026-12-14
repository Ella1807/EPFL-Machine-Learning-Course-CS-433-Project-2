"""Hydra training entry point (adapted from the CS-433 PyTorch template)."""
from argparse import Namespace

import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="src/configs", config_name="final")
def main(config: DictConfig):
    arguments = Namespace(**OmegaConf.to_container(config.trainer, resolve=True))
    if config.task == "final":
        from src.trainer.train_final import main as train
        if arguments.train_source not in ("combined", "combined_full", "phoenix", "lhsab"):
            raise ValueError("Invalid train_source")
        train(arguments)
    elif config.task == "evaluation":
        from src.trainer.threshold_optimization import run
        if arguments.batch not in (1, 2, 4, 8, 16):
            raise ValueError("Evaluation batch must divide effective batch size 16.")
        if not arguments.folds or any(f not in range(5) for f in arguments.folds):
            raise ValueError("Choose folds from 0 through 4.")
        run(arguments)
    else:
        raise ValueError(f"Unknown task: {config.task}")


if __name__ == "__main__":
    main()
