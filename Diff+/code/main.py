"""Train or evaluate Diff+OANet, Diff+U-Match, and Diff+DeMo."""

import os
from pathlib import Path

from config import get_config, print_usage


def main(config):
    # Set GPU visibility before importing PyTorch or any model module.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
    import torch
    from omegaconf import OmegaConf
    from data import CorrespondencesDataset, collate_fn
    from diffmatch import DiffMatch
    from test import test
    from train import train

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(
        "cuda" if config.device == "auto" and torch.cuda.is_available()
        else "cpu" if config.device == "auto" else config.device
    )
    run_root = Path(config.log_base) / config.backbone
    if config.log_suffix:
        run_root /= config.log_suffix
    config.log_base = str(run_root)
    config.log_path = str(run_root / "train")
    if not config.model_path:
        config.model_path = config.log_path
    model = DiffMatch(config).to(device)
    print("Backbone: %s; device: %s" % (config.backbone, device))

    if config.run_mode == "train":
        for name in ("train", "valid", "test"):
            (run_root / name).mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, run_root / "config.yaml")
        train_loader = torch.utils.data.DataLoader(
            CorrespondencesDataset(config.data_tr, config),
            batch_size=config.train_batch_size, shuffle=True,
            num_workers=config.train_workers, pin_memory=False, collate_fn=collate_fn,
        )
        valid_loader = torch.utils.data.DataLoader(
            CorrespondencesDataset(config.data_va, config),
            batch_size=config.train_batch_size, shuffle=False,
            num_workers=config.eval_workers, pin_memory=False, collate_fn=collate_fn,
        )
        train(model, train_loader, valid_loader, config)
    else:
        test_loader = torch.utils.data.DataLoader(
            CorrespondencesDataset(config.data_te, config),
            batch_size=1, shuffle=False, num_workers=config.eval_workers,
            pin_memory=False, collate_fn=collate_fn,
        )
        test(test_loader, model, config)


if __name__ == "__main__":
    args, unparsed = get_config()
    if unparsed:
        print_usage()
        raise SystemExit("Unrecognized arguments: " + " ".join(unparsed))
    from omegaconf import OmegaConf
    settings = OmegaConf.load(args.conf)
    overrides = vars(args).copy()
    dotlist = overrides.pop("dotlist", [])
    settings = OmegaConf.merge(settings, OmegaConf.create(overrides), OmegaConf.from_dotlist(dotlist))
    main(settings)
