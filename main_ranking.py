import logging
import os
from pathlib import Path

import fbgemm_gpu  # noqa: F401
import hydra
import torch
from omegaconf import OmegaConf

try:
    import wandb
except ImportError:
    wandb = None

from data_utils import get_ranking_data
from models.hstu import HSTU
from trainer import RankingTrainer
from utils import EarlyStopping, create_logger, get_item_feature, set_seed


@hydra.main(version_base=None, config_path="config", config_name="default.yaml")
def main(args):
    args.data_dir = os.path.join(args.data_dir, args.dataset_name)
    args.save_dir = os.path.join(
        args.save_dir,
        args.dataset_name,
        "ranking",
        args.group,
        args.exp_name,
        str(args.seed),
    )
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if args.ckpt_path is None:
        create_logger(os.path.join(args.save_dir, "train.log"))
    else:
        create_logger(os.path.join(args.save_dir, "eval.log"))

    if args.save_internal_emb:
        if args.ckpt_path is None:
            args.save_internal_emb = args.save_dir
        else:
            args.save_internal_emb = os.path.dirname(args.ckpt_path)

    logging.info(OmegaConf.to_yaml(args))

    if args.wandb:
        if wandb is None:
            logging.warning("wandb is not installed; disabling W&B logging.")
            args.wandb = False
        elif wandb.run is None:
            wandb.init(
                project=args.wandb_project,
                name=args.exp_name,
                group=args.group,
            )
            wandb.config.update(OmegaConf.to_container(args, resolve=True))

    (
        train_loader,
        valid_loader,
        test_loader,
        usernum,
        itemnum,
        user_feat_info,
        item_feat_info,
        max_feat_field_num,
        token_type_flag,
        item_feature_df,
    ) = get_ranking_data(
        data_dir=args.data_dir,
        maxlen=args.maxlen,
        action_num=args.action_num,
        batch_size=args.batch_size,
        candidate_num=args.candidate_num,
        seq_involve_user=args.seq_involve_user,
        seq_involve_action=args.seq_involve_action,
    )

    model = HSTU(
        user_num=usernum,
        item_num=itemnum,
        action_num=args.action_num,
        user_feat_info=user_feat_info,
        item_feat_info=item_feat_info,
        token_type_flag=token_type_flag,
        max_feat_field_num=max_feat_field_num,
        args=args,
    ).to(args.device)

    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.save_dir, "best_model.pt"),
        patience=args.patience,
        label="model",
    )

    all_item_feature = get_item_feature(
        item_feat_info=item_feat_info,
        max_feat_field_num=max_feat_field_num,
        item_feature_df=item_feature_df,
        device=args.device,
    )

    trainer = RankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        all_item_feature=all_item_feature,
        seq_involve_user=args.seq_involve_user,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        early_stopping=early_stopping,
        multi_label=args.multi_label,
        save_internal_emb=args.save_internal_emb,
        use_wandb=args.wandb,
    )

    if args.ckpt_path:
        trainer.model.load_state_dict(
            torch.load(args.ckpt_path, map_location=args.device)
        )
        logging.info(f"Loaded checkpoint from {args.ckpt_path} successfully.")
        val_auc, val_loss = trainer.evaluate(mode="validation")
        logging.info(f"Validation | Macro AUC: {val_auc:.6f}, LogLoss: {val_loss:.6f}")
        test_auc, test_loss = trainer.evaluate(mode="test")
        logging.info(f"Test       | Macro AUC: {test_auc:.6f}, LogLoss: {test_loss:.6f}")
    else:
        trainer.train()


if __name__ == "__main__":
    main()
