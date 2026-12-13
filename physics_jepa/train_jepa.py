import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .train import Trainer
from .utils.hydra import compose


class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        ctx_embed = encoder(batch["context"])
        tgt_embed = encoder(batch["target"])
        pred = predictor(ctx_embed)

        if hasattr(encoder, "trajectory_code"):
            conditioning, code_view_a, code_view_b, _ = encoder.trajectory_code(
                ctx_embed
            )
            pred = pred + conditioning
            loss_dict = loss_fn(
                pred,
                tgt_embed,
                code_view_a=code_view_a,
                code_view_b=code_view_b,
            )
            return pred, loss_dict

        if hasattr(encoder, "project_heads"):
            global_pred, dynamic_pred = encoder.project_heads(pred)
            global_tgt, dynamic_tgt = encoder.project_heads(tgt_embed)
            _, dynamic_ctx = encoder.project_heads(ctx_embed)
            loss_dict = loss_fn(
                pred,
                tgt_embed,
                context=ctx_embed,
                global_prediction=global_pred,
                global_target=global_tgt,
                dynamic_prediction=dynamic_pred,
                dynamic_target=dynamic_tgt,
                dynamic_context=dynamic_ctx,
            )
            return pred, loss_dict

        extra_loss_inputs = {}
        if getattr(loss_fn, "requires_raw_fields", False):
            extra_loss_inputs.update(
                raw_context=batch["context"],
                raw_target=batch["target"],
            )
        if getattr(loss_fn, "requires_difference_embedding", False):
            raw_difference = batch["target"] - batch["context"]
            # The difference branch is a target, not another route for the
            # encoder to minimize the alignment loss by changing both sides.
            with torch.no_grad():
                extra_loss_inputs["difference_embedding"] = encoder(raw_difference)

        # Compute loss on projected embeddings
        if len(pred.shape) < 5:
            loss_dict = loss_fn(
                pred.unsqueeze(2),
                tgt_embed.unsqueeze(2),
                context=ctx_embed.unsqueeze(2),
                **extra_loss_inputs,
            )
        else:
            loss_dict = loss_fn(
                pred,
                tgt_embed,
                context=ctx_embed,
                **extra_loss_inputs,
            )

        return pred, loss_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        type=str,
        default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml",
    )
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path

    cfg.model.objective = "jepa"

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()
