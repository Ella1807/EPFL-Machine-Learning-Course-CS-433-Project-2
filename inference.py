"""Hydra inference entry point (adapted from the CS-433 PyTorch template)."""
import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config: DictConfig):
    from src.model.predict import load, score, score_file
    from src.utils.common import ROOT

    args = config.inferencer
    if bool(args.input_file) == bool(args.texts):
        raise ValueError("Set exactly one of inferencer.input_file or inferencer.texts.")
    model = load(args.from_pretrained, args.device)
    if args.input_file:
        predictions, destination = score_file(
            model, ROOT / args.input_file, args.text_column,
            ROOT / args.output_file if args.output_file else None, args.batch_size,
        )
        print(f"Wrote {len(predictions)} predictions to {destination}")
    else:
        print(score(model, list(args.texts), args.batch_size).drop(columns="flag").to_string(index=False))


if __name__ == "__main__":
    main()
