# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import gc
import logging
from functools import partial

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

import dinov3.distributed as distributed
from dinov3.checkpointer import init_fsdp_model_from_checkpoint
from dinov3.configs import get_default_config
from dinov3.data import DataAugmentationDINO
from dinov3.fsdp.ac_compile_parallelize import ac_compile_parallelize
from dinov3.layers.dino_head import DINOHead
from dinov3.layers.loralinear import apply_manual_lora
from dinov3.loss import DINOLoss, GramLoss, KoLeoLoss, KoLeoLossDistributed, iBOTPatchLoss
from dinov3.models import build_model_from_cfg
from dinov3.train.band_loss import BandHeads, band_row_weights, masked_dino_loss, pool_bands
from dinov3.train.cosine_lr_scheduler import linear_warmup_cosine_decay
from dinov3.train.line_distill import (
    LineHead,
    build_line_teacher,
    line_distill_loss,
    line_infonce_loss,
    line_teacher_targets,
    magnitude_weights,
    student_features,
)
from dinov3.train.param_groups import fuse_params_groups, get_params_groups_with_decay_fsdp
from dinov3.train.pk_distill import PatchHead, pk_patch_infonce, pk_teacher_tokens
from dinov3.utils import count_parameters

logger = logging.getLogger("dinov3")


class SSLMetaArch(nn.Module):
    """
    Modified version of SSLMetaArchCompilable including gram loss:
    - Gram loss is used only if gram.use_loss is set to true
    """

    def __init__(self, cfg):
        super().__init__()

        # assert cfg.multidistillation.enabled is False
        assert cfg.crops.local_crops_number > 0
        assert cfg.ibot.separate_head is True
        assert cfg.train.centering == "sinkhorn_knopp"

        # For some reason FULL_SHARD doesn't work
        assert cfg.compute_precision.sharding_strategy == "SHARD_GRAD_OP"

        self.cfg = cfg

        student_model_dict = dict()
        teacher_model_dict = dict()
        gram_model_dict = dict()

        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        torch.cuda.empty_cache()
        gc.collect()
        gram_backbone, _ = build_model_from_cfg(cfg, only_teacher=True)
        logger.info(f"Number of parameters: {count_parameters(student_backbone)}")
        if getattr(cfg, "lora", None) and cfg.lora.use_lora:
            student_backbone = self.apply_lora(student_backbone)
            teacher_backbone = self.apply_lora(teacher_backbone)
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone
        gram_model_dict["backbone"] = gram_backbone
        logger.info(f"OPTIONS -- architecture : embed_dim: {embed_dim}")

        self.embed_dim = embed_dim  # D
        self.dino_out_dim = cfg.dino.head_n_prototypes  # K

        logger.info("OPTIONS -- DINO")
        logger.info(f"OPTIONS -- DINO -- loss_weight: {cfg.dino.loss_weight}")
        logger.info(f"OPTIONS -- DINO -- global_ignore_diagonal: {cfg.dino.global_ignore_diagonal}")
        logger.info(f"OPTIONS -- DINO -- head_n_prototypes: {cfg.dino.head_n_prototypes}")
        logger.info(f"OPTIONS -- DINO -- head_bottleneck_dim: {cfg.dino.head_bottleneck_dim}")
        logger.info(f"OPTIONS -- DINO -- head_hidden_dim: {cfg.dino.head_hidden_dim}")
        logger.info(f"OPTIONS -- DINO -- head_norm_last_layer: {cfg.dino.head_norm_last_layer}")
        dino_head_class = partial(
            DINOHead,
            in_dim=embed_dim,
            out_dim=cfg.dino.head_n_prototypes,
            hidden_dim=cfg.dino.head_hidden_dim,
            bottleneck_dim=cfg.dino.head_bottleneck_dim,
            nlayers=cfg.dino.head_nlayers,
        )
        student_model_dict["dino_head"] = dino_head_class()
        teacher_model_dict["dino_head"] = dino_head_class()
        self.dino_loss = DINOLoss(self.dino_out_dim)

        logger.info("OPTIONS -- KOLEO")
        logger.info(f"OPTIONS -- KOLEO -- loss_weight: {cfg.dino.koleo_loss_weight}")
        logger.info(f"OPTIONS -- KOLEO -- distributed: {cfg.dino.koleo_loss_distributed}")
        if cfg.dino.koleo_loss_distributed:
            logger.info(f"OPTIONS -- KOLEO -- topk: {cfg.dino.koleo_topk}")
            logger.info(
                f"OPTIONS -- KOLEO -- distributed_loss_group_size: {cfg.dino.koleo_distributed_loss_group_size}"
            )
            assert cfg.dino.koleo_distributed_replicas == 0, (
                "Option `dino.koleo_distributed_replicas` is no longer supported"
            )
            self.koleo_loss = KoLeoLossDistributed(
                topk=cfg.dino.koleo_topk,
                loss_group_size=cfg.dino.koleo_distributed_loss_group_size,
            )
        else:
            assert cfg.dino.koleo_topk == 1, "Non-distributed KoLeo loss only supports `dino.koleo_topk=1`"
            self.koleo_loss = KoLeoLoss()

        logger.info("OPTIONS -- IBOT")
        logger.info(f"OPTIONS -- IBOT -- loss_weight: {cfg.ibot.loss_weight}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_ratio_tuple: {cfg.ibot.mask_ratio_min_max}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_sample_probability: {cfg.ibot.mask_sample_probability}")

        assert 0 <= cfg.ibot.mask_ratio_min_max[0] < cfg.ibot.mask_ratio_min_max[1] <= 1, (
            "provide a valid cfg.ibot.mask_ratio_min_max"
        )
        assert 0 <= cfg.ibot.mask_sample_probability <= 1, "provide a positive mask probability for ibot"
        logger.info(f"OPTIONS -- IBOT -- head_n_prototypes: {cfg.ibot.head_n_prototypes}")
        logger.info(f"OPTIONS -- IBOT -- head_bottleneck_dim: {cfg.ibot.head_bottleneck_dim}")
        logger.info(f"OPTIONS -- IBOT -- head_hidden_dim: {cfg.ibot.head_hidden_dim}")
        logger.info(f"OPTIONS -- IBOT -- head_norm_last_layer: {cfg.ibot.head_norm_last_layer}")
        ibot_head_class = partial(
            DINOHead,
            in_dim=embed_dim,
            out_dim=cfg.ibot.head_n_prototypes,
            hidden_dim=cfg.ibot.head_hidden_dim,
            bottleneck_dim=cfg.ibot.head_bottleneck_dim,
            nlayers=cfg.ibot.head_nlayers,
        )
        student_model_dict["ibot_head"] = ibot_head_class()
        teacher_model_dict["ibot_head"] = ibot_head_class()
        self.ibot_patch_loss = iBOTPatchLoss(cfg.ibot.head_n_prototypes)

        # Band heads: one DINO head per B4 band (magnitude strip + 3 scale ranges). See band_loss.py.
        band_cfg = cfg.get("band", None)
        self.band_enabled = bool(band_cfg is not None and band_cfg.enabled)
        if self.band_enabled:
            assert cfg.crops.band_frac > 0, "band loss needs BandAwareResizedCrop (crops.band_frac > 0) for geometry"
            logger.info(f"OPTIONS -- BAND -- {OmegaConf.to_container(band_cfg)}")
            band_head_class = partial(
                DINOHead,
                in_dim=embed_dim,
                out_dim=band_cfg.head_n_prototypes,
                hidden_dim=cfg.dino.head_hidden_dim,
                bottleneck_dim=cfg.dino.head_bottleneck_dim,
                nlayers=cfg.dino.head_nlayers,
            )
            # In BOTH dicts: update_ema and get_params_groups iterate student.keys().
            student_model_dict["band_heads"] = BandHeads(band_head_class)
            teacher_model_dict["band_heads"] = BandHeads(band_head_class)
            self.band_loss = DINOLoss(band_cfg.head_n_prototypes)  # used for its Sinkhorn-Knopp + student_temp

        # Line-teacher distillation (dinov3/train/line_distill.py): every wavelet crop predicts a FROZEN windows
        # encoder's features of the line plot of the same time span. Needs the line targets from the augmentation.
        ld_cfg = cfg.get("line_distill", None)
        self.line_distill_enabled = bool(ld_cfg is not None and ld_cfg.enabled)
        self._line_teacher = [None]  # a list: kept out of the module tree (not sharded, not checkpointed)
        self._line_whiten_stats = [None]  # (mu, W) for line_distill.target_whiten, same reason
        if self.line_distill_enabled:
            assert cfg.crops.band_frac > 0, "line distillation needs BandAwareResizedCrop (crops.band_frac > 0)"
            assert ld_cfg.teacher_checkpoint, "line_distill.teacher_checkpoint: merged windows-encoder .pth"
            logger.info(f"OPTIONS -- LINE DISTILL -- {OmegaConf.to_container(ld_cfg)}")
            head = partial(LineHead, 2 * embed_dim, 2 * ld_cfg.teacher_dim, ld_cfg.head_hidden_dim)
            # In BOTH dicts: update_ema and get_params_groups iterate student.keys(); the EMA copy is unused.
            student_model_dict["line_head"] = head()
            teacher_model_dict["line_head"] = head()

        # Peak-phase teacher (dinov3/train/pk_distill.py): every global-crop patch token of the stripe student
        # predicts a FROZEN wavelet encoder's token at the same position of the same crop rendered in peakphase.
        pk_cfg = cfg.get("pk_distill", None)
        self.pk_distill_enabled = bool(pk_cfg is not None and pk_cfg.enabled)
        self._pk_teacher = [None]  # kept out of the module tree (not sharded, not checkpointed)
        if self.pk_distill_enabled:
            assert cfg.crops.band_frac > 0, "pk distillation needs BandAwareResizedCrop (crops.band_frac > 0)"
            assert pk_cfg.teacher_checkpoint, "pk_distill.teacher_checkpoint: merged wavelet-encoder .pth"
            logger.info(f"OPTIONS -- PK DISTILL -- {OmegaConf.to_container(pk_cfg)}")
            head = partial(PatchHead, embed_dim, pk_cfg.teacher_dim, pk_cfg.head_hidden_dim)
            student_model_dict["pk_head"] = head()
            teacher_model_dict["pk_head"] = head()

        # Build student and teacher models
        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)
        self.model_ema = self.teacher  # this may be overwritten for distillation
        logger.info(f"Student and Teacher are built: they are both {cfg.student.arch} network.")

        if cfg.distillation.enabled:
            self._setup_distillation()
        # No grad is needed for these two
        self.teacher.requires_grad_(False)
        self.model_ema.requires_grad_(False)
        self.ema_params_lists = None

        # getting config params fixed:
        self.n_local_crops = self.cfg.crops.local_crops_number
        self.is_distillation_enabled = self.cfg.distillation.enabled
        self.dino_global_ignore_diagonal = self.cfg.dino.global_ignore_diagonal
        self.dino_loss_weight = self.cfg.dino.loss_weight
        self.dino_koleo_loss_weight = self.cfg.dino.koleo_loss_weight
        self.ibot_loss_weight = self.cfg.ibot.loss_weight

        # Local loss reweighting
        if self.cfg.dino.reweight_dino_local_loss:
            iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
            total_iterations = iter_per_epoch * cfg.optim.epochs
            schedule_cfg = cfg.dino.local_loss_weight_schedule
            self.dino_local_loss_schedule = linear_warmup_cosine_decay(
                start=schedule_cfg.start,
                peak=schedule_cfg.peak,
                end=schedule_cfg.end,
                warmup_iterations=iter_per_epoch * schedule_cfg.warmup_epochs,
                total_iterations=total_iterations,
                cosine_iterations=(
                    iter_per_epoch * schedule_cfg.cosine_epochs if "cosine_epochs" in schedule_cfg else None
                ),
            )

        # Gram
        self.gram_use_loss = self.cfg.gram.use_loss
        self.gram_ema_teacher = False
        self.has_gram_teacher = False
        self.gram_teacher_initialized = False
        if self.gram_use_loss:
            # Gram regularization
            self.gram_loss = GramLoss(
                apply_norm=self.cfg.gram.normalized,
                remove_only_teacher_neg=self.cfg.gram.remove_only_teacher_neg,
                remove_neg=self.cfg.gram.remove_neg,
            )
            # Construct gram teacher
            self.has_gram_teacher = True if not cfg.gram.ema_teacher else False
            if self.has_gram_teacher:
                self.gram_teacher = nn.ModuleDict(gram_model_dict)
                self.gram_teacher.requires_grad_(False)
                logger.info(f"Gram teacher parameter at init: {next(self.gram_teacher.named_parameters())}")
            else:
                self.gram_teacher = None

            self.gram_loss_weight = self.cfg.gram.loss_weight
            if self.cfg.gram.get("loss_weight_schedule"):
                iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
                total_iterations = iter_per_epoch * cfg.optim.epochs
                schedule_cfg = self.cfg.gram.loss_weight_schedule
                self.gram_loss_schedule = linear_warmup_cosine_decay(
                    start=schedule_cfg.start,
                    peak=schedule_cfg.peak,
                    end=schedule_cfg.end,
                    warmup_iterations=iter_per_epoch * schedule_cfg.warmup_epochs,
                    total_iterations=total_iterations,
                    cosine_iterations=(
                        iter_per_epoch * schedule_cfg.cosine_epochs if "cosine_epochs" in schedule_cfg else None
                    ),
                )
                logger.info(f"Applying gram loss weight schedule instead of `cfg.gram.loss_weight`: {schedule_cfg}")
            else:
                self.gram_loss_schedule = None
            self.gram_ema_teacher = self.cfg.gram.ema_teacher  # If true use the EMA_teacher as gram_teacher
            self.gram_ckpt = self.cfg.gram.ckpt  # Checkpoint to the first gram teacher model
            self.gram_img_level = self.cfg.gram.img_level  # Apply the loss on the image, if false on the batch
            self.gram_tokens_used = self.cfg.gram.tokens_used  # Any value in ["all", "masked", "unmasked"]
            # Update the teacher frequently
            self.gram_rep_update = self.cfg.gram.rep_update  # bool, if yes the gram teacher will be updated at the freq
            self.gram_update_frequency = self.cfg.gram.update_frequency  # defined by this var update_frequency
            self.gram_it_first_update = self.cfg.gram.it_first_update  # after iteration it_first_update is passed.
            self.gram_it_load_ema_teacher = (
                self.cfg.gram.it_load_ema_teacher
            )  # after iteration it_load_ema the ema teacher is loaded into the gram teacher
            self.gram_compute_stats = self.cfg.gram.compute_stats  # whether to compute auxiliary stats
            self.gram_params_lists = None

            if self.gram_ema_teacher and self.gram_ckpt is not None:
                raise ValueError(
                    "Cannot use both `gram.ema_teacher` and `gram.ckpt` at the same time. Please set one of them to False."
                )
            if self.gram_ckpt is None and self.gram_it_load_ema_teacher < 0:
                raise ValueError(
                    "If no gram checkpoint is provided, `gram.it_load_ema_teacher` must be set to a non-negative value."
                )

            assert not (self.gram_ema_teacher and self.gram_rep_update)
            assert self.gram_tokens_used in ["all", "masked", "unmasked"]
            # Currently using masked/unmasked not handle at the image-level
            if self.gram_tokens_used in ["masked", "unmasked"]:
                assert self.gram_img_level is False

            logger.info("OPTIONS -- GRAM")
            logger.info(f"OPTIONS -- GRAM -- loss_weight: {cfg.gram.loss_weight}")
            logger.info(f"OPTIONS -- GRAM -- ema teacher: {cfg.gram.ema_teacher}")
            logger.info(f"OPTIONS -- GRAM -- ckpt: {cfg.gram.ckpt}")
            if self.cfg.gram.rep_update:
                logger.info(f"OPTIONS -- GRAM -- repeated update: {cfg.gram.rep_update}")
                logger.info(f"OPTIONS -- GRAM -- update freq: {cfg.gram.update_frequency}")
                logger.info(f"OPTIONS -- GRAM -- iteration first update: {cfg.gram.it_first_update}")

            logger.info(f"OPTIONS -- GRAM -- tokens_used: {cfg.gram.tokens_used}")
            logger.info(f"OPTIONS -- GRAM -- apply normalization: {cfg.gram.normalized}")
            logger.info(f"OPTIONS -- GRAM -- img_level: {cfg.gram.img_level}")
            logger.info(f"OPTIONS -- GRAM -- remove_neg: {cfg.gram.remove_neg}")
            logger.info(f"OPTIONS -- GRAM -- remove_only_teacher_neg: {cfg.gram.remove_only_teacher_neg}")

            if cfg.crops.gram_teacher_crops_size is None and self.has_gram_teacher:
                raise ValueError("cfg.crops.gram_teacher_crops_size must be set to use gram loss")
            if cfg.crops.gram_teacher_crops_size is not None and self.gram_ema_teacher:
                raise ValueError("cfg.crops.gram_teacher_crops_size shoud be None when gram.ema_teacher=True")

            self.student_crop_size = cfg.crops.global_crops_size
            self.gram_global_teacher_resize_method = cfg.gram.global_teacher_resize_method
            self.gram_global_teacher_resize_antialias = cfg.gram.global_teacher_resize_antialias
            logger.info(f"OPTIONS -- global crops student/teacher size: {self.student_crop_size}")
            logger.info(f"OPTIONS -- global crops GRAM teacher size: {cfg.crops.gram_teacher_crops_size}")
            logger.info(f"OPTIONS -- global crops GRAM teacher resize method: {cfg.gram.global_teacher_resize_method}")
            logger.info(
                f"OPTIONS -- global crops GRAM teacher resize antialias: {cfg.gram.global_teacher_resize_antialias}"
            )

        # LORA
        if getattr(cfg, "lora", None) and cfg.lora.use_lora:
            logger.info("OPTIONS -- LORA is enabled")
            logger.info(f"OPTIONS -- LORA -- r: {cfg.lora.r}")
            logger.info(f"OPTIONS -- LORA -- alpha: {cfg.lora.alpha}")
            logger.info(f"OPTIONS -- LORA -- target_modules: {list(cfg.lora.target_modules)}")
        else:
            logger.info("OPTIONS -- LORA is disabled")
        self._log_parameter_stats()

    def _setup_distillation(self):
        logger.info(f"Performing distillation from {self.cfg.distillation.full_cfg_path}")

        default_cfg = get_default_config()
        distillation_cfg = OmegaConf.load(self.cfg.distillation.full_cfg_path)
        distillation_cfg = OmegaConf.merge(default_cfg, distillation_cfg)

        assert distillation_cfg.ibot.separate_head is True
        assert distillation_cfg.ibot.head_n_prototypes == self.cfg.ibot.head_n_prototypes, (
            f"{distillation_cfg.ibot.head_n_prototypes} != {self.cfg.ibot.head_n_prototypes}"
        )
        assert distillation_cfg.dino.head_n_prototypes == self.cfg.dino.head_n_prototypes, (
            f"{distillation_cfg.dino.head_n_prototypes} != {self.cfg.dino.head_n_prototypes}"
        )
        assert distillation_cfg.student.patch_size == self.cfg.student.patch_size

        teacher_model_dict = dict()

        backbone, embed_dim = build_model_from_cfg(distillation_cfg, only_teacher=True)
        teacher_model_dict["backbone"] = backbone

        teacher_model_dict["dino_head"] = DINOHead(
            in_dim=embed_dim,
            out_dim=distillation_cfg.dino.head_n_prototypes,
            hidden_dim=distillation_cfg.dino.head_hidden_dim,
            bottleneck_dim=distillation_cfg.dino.head_bottleneck_dim,
            nlayers=distillation_cfg.dino.head_nlayers,
        )
        teacher_model_dict["ibot_head"] = DINOHead(
            in_dim=embed_dim,
            out_dim=distillation_cfg.ibot.head_n_prototypes,
            hidden_dim=distillation_cfg.ibot.head_hidden_dim,
            bottleneck_dim=distillation_cfg.ibot.head_bottleneck_dim,
            nlayers=distillation_cfg.ibot.head_nlayers,
        )
        self.teacher = nn.ModuleDict(teacher_model_dict)

    def init_weights(self) -> None:
        # All weights are set to `nan` to ensure we initialize everything explicitly
        self.student.backbone.init_weights()
        if getattr(self.cfg, "lora", None) and self.cfg.lora.use_lora:
            self._init_lora_parameters()
        self.student.dino_head.init_weights()
        self.student.ibot_head.init_weights()
        self.dino_loss.init_weights()
        self.ibot_patch_loss.init_weights()
        if self.band_enabled:
            # Parameters start as NaN (see the comment above); every new head must be initialised.
            self.student.band_heads.init_weights()
            self.band_loss.init_weights()
        if self.line_distill_enabled:
            self.student.line_head.init_weights()
        if self.pk_distill_enabled:
            self.student.pk_head.init_weights()
        self._copy_student_to_ema()
        if self.has_gram_teacher:
            if self.gram_ckpt is not None:
                logger.info(f"Loading pretrained weights from {self.gram_ckpt}")
                init_fsdp_model_from_checkpoint(
                    self.gram_teacher,
                    self.gram_ckpt,
                    skip_load_keys=[
                        "dino_head",
                        "ibot_head",
                        "band_heads",
                        "line_head",
                        "pk_head",
                        "dino_loss.center",
                        "ibot_patch_loss.center",
                    ],
                    keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                    process_group=distributed.get_default_process_group(),
                )
                self.gram_teacher_initialized = True
            else:
                raise ValueError(f"Provide a correct path to {self.gram_ckpt}")
            self.gram_teacher.requires_grad_(False)
            self.gram_teacher.eval()
        if self.cfg.student.resume_from_teacher_chkpt:
            logger.info(f"Loading pretrained weights from {self.cfg.student.resume_from_teacher_chkpt}")
            init_fsdp_model_from_checkpoint(
                self.student,
                self.cfg.student.resume_from_teacher_chkpt,
                skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
                keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                process_group=distributed.get_process_subgroup(),
            )
            self._copy_student_to_ema()
        if self.cfg.distillation.enabled:
            if self.cfg.distillation.checkpoint_path != "ignore":
                logger.info(f"Loading teacher to distil from : {self.cfg.distillation.checkpoint_path}")
                init_fsdp_model_from_checkpoint(
                    self.teacher,
                    self.cfg.distillation.checkpoint_path,
                    skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
                    keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                    process_group=distributed.get_default_process_group(),
                )
            else:
                logger.info("Init teacher to distil from, used for testing purpose only")
                self.teacher.backbone.init_weights()
                self.teacher.dino_head.init_weights()
                self.teacher.ibot_head.init_weights()
            logger.info(f"Performing distillation from: {self.teacher}")

    def forward_backward(
        self, data, *, teacher_temp, iteration=0, **ignored_kwargs
    ) -> tuple[Tensor, dict[str, float | Tensor]]:
        del ignored_kwargs
        metrics_dict = {}

        # Shapes
        n_global_crops = 2
        n_local_crops = self.n_local_crops  # self.cfg.crops.local_crops_number
        B = data["collated_local_crops"].shape[0] // n_local_crops
        assert data["collated_global_crops"].shape[0] == n_global_crops * B
        metrics_dict["local_batch_size"] = B
        metrics_dict["global_batch_size"] = data["global_batch_size"]

        global_crops = data["collated_global_crops"].cuda(non_blocking=True)
        local_crops = data["collated_local_crops"].cuda(non_blocking=True)
        masks = data["collated_masks"].cuda(non_blocking=True)
        mask_indices_list = data["mask_indices_list"].cuda(non_blocking=True)
        masks_weight = data["masks_weight"].cuda(non_blocking=True)
        n_masked_patches_tensor = data["n_masked_patches"].cuda(non_blocking=True)

        if self.has_gram_teacher:
            assert "collated_gram_teacher_crops" in data, (
                "no gram teacher crops in the data, have you set cfg.crops.gram_teacher_crops_size?"
            )
            gram_teacher_crops = data["collated_gram_teacher_crops"].cuda(non_blocking=True)
        else:
            gram_teacher_crops = None

        # Teacher output (will trigger an all-gather to unshard)
        teacher_global = self.get_teacher_output(
            global_crops.unflatten(0, (n_global_crops, B)),
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
            mask_indices_list=mask_indices_list,
            upperbound=data["upperbound"],
        )

        # Student output (will trigger an all-gather to unshard)
        student_global, student_local = self.get_student_output(
            global_crops=global_crops.unflatten(0, (n_global_crops, B)),
            local_crops=local_crops.unflatten(0, (n_local_crops, B)),
            upperbound=data["upperbound"],
            masks=masks,
            mask_indices_list=mask_indices_list,
        )

        # Gram output
        if self.gram_use_loss:
            gram_global = self.get_gram_teacher_output(
                gram_teacher_crops.unflatten(0, (n_global_crops, B)) if gram_teacher_crops is not None else None,
                masks=masks,
                teacher_global=teacher_global,
                student_global=student_global,
                student_global_crops_size=global_crops.shape[-1],
            )
        else:
            gram_global = {}

        # Compute losses and backprop
        loss_accumulator, loss_dict = self.compute_losses(
            teacher_global=teacher_global,
            student_global=student_global,
            student_local=student_local,
            gram_global=gram_global,
            masks=masks,
            mask_indices_list=mask_indices_list,
            masks_weight=masks_weight,
            iteration=iteration,
        )

        if self.band_enabled:
            band_total, band_dict = self.compute_band_loss(
                data, teacher_global, student_global, student_local, teacher_temp=teacher_temp
            )
            loss_accumulator = loss_accumulator + band_total
            loss_dict |= band_dict

        if self.line_distill_enabled:
            line_total, line_dict = self.compute_line_distill_loss(data, student_global, student_local)
            loss_accumulator = loss_accumulator + line_total
            loss_dict |= line_dict

        if self.pk_distill_enabled:
            pk_total, pk_dict = self.compute_pk_distill_loss(data, student_global)
            loss_accumulator = loss_accumulator + pk_total
            loss_dict |= pk_dict

        self.backprop_loss(loss_accumulator)

        # Return total weighted loss and a dict of metrics to log
        return loss_accumulator, metrics_dict | loss_dict

    @torch.no_grad()
    def get_teacher_output(
        self,
        images,
        *,
        upperbound,
        mask_indices_list,
        teacher_temp,
        n_masked_patches_tensor,
    ):
        n_crops, B, rgb, H, W = images.shape
        images = images.flatten(0, 1)

        backbone_out = self.teacher.backbone(images, is_training=True)
        cls = backbone_out["x_norm_clstoken"]  # [n_crops * B, D]
        reg = backbone_out["x_storage_tokens"]  # [n_crops * B, R, D]
        ibot_patch = backbone_out["x_norm_patchtokens"]  # [n_crops * B, P, D]

        # IBOT head only on patches that are masked for the student
        buffer = torch.index_select(ibot_patch.flatten(0, 1), dim=0, index=mask_indices_list)
        masked_patch_after_head = self.teacher.ibot_head(buffer)

        # DINO head on CLS tokens
        cls_after_head = self.teacher.dino_head(cls)  # [n_crops * B, K]

        # Center with sinkhorn-knopp
        cls_centered = self.dino_loss.sinkhorn_knopp_teacher(
            cls_after_head, teacher_temp=teacher_temp
        )  # [n_crops * B, K]
        cls_centered = cls_centered.unflatten(0, (n_crops, B))  # [n_crops, B, K]
        masked_patch_centered = self.ibot_patch_loss.sinkhorn_knopp_teacher(
            masked_patch_after_head,
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
        )  # [n_masked_patches, K]

        return {
            "cls_pre_head": cls.unflatten(0, [n_crops, B]),  # [n_crops, B, D]
            "reg_pre_head": reg.unflatten(0, [n_crops, B]),  # [n_crops, B, R, D]
            "patch_pre_head": ibot_patch.unflatten(0, [n_crops, B]),  # [n_crops, B, P, D]
            "cls_after_head": cls_after_head.unflatten(0, [n_crops, B]),  # [n_crops, B, K]
            "cls_centered": cls_centered,  # [n_crops, B, K]
            "masked_patch_centered": masked_patch_centered,  # [n_masked_patches, K]
        }

    def get_gram_teacher_output(self, images, *, masks, teacher_global, student_global, student_global_crops_size):
        # Get student patch features
        student_patches = student_global["patch_pre_head"].flatten(0, 1)  # [n_crops * B, P, D]

        # Get gram targets
        if self.gram_ema_teacher:
            teacher_patches = teacher_global["patch_pre_head"].flatten(0, 1)  # [n_crops * B, P, D]
        else:
            if not self.gram_teacher_initialized:
                raise ValueError("Gram teacher has not been initialized. Load a checkpoint or from the EMA teacher.")
            n_crops, B, rgb, H, W = images.shape
            images = images.flatten(0, 1)  # [n_crops * B, rgb, H, W]

            with torch.no_grad():
                backbone_out = self.gram_teacher.backbone(images, is_training=True)
            teacher_patches = backbone_out["x_norm_patchtokens"]  # [n_crops * B, P_T, D]

            # Downsample Gram teacher features if needed
            if teacher_patches.shape[1] != student_patches.shape[1]:
                N = H // self.cfg.student.patch_size
                assert teacher_patches.shape[1] == N**2
                N_student = student_global_crops_size // self.cfg.student.patch_size
                assert student_patches.shape[1] == N_student**2
                patches_hw = teacher_patches.transpose(-2, -1).unflatten(-1, (N, N))  # [n_crops * B, D, N, N]
                patches_hw = torch.nn.functional.interpolate(
                    patches_hw,
                    size=(N_student, N_student),
                    mode=self.gram_global_teacher_resize_method,
                    align_corners=False,
                    antialias=self.gram_global_teacher_resize_antialias,
                )
                teacher_patches = patches_hw.flatten(-2, -1).transpose(
                    -2, -1
                )  # [n_crops * B, N_student * N_student, D]
                assert teacher_patches.shape == student_patches.shape

        # Select the patches to be considered in the loss
        orig_student_patches = student_patches
        orig_teacher_patches = teacher_patches
        if self.gram_tokens_used == "masked":
            student_patches = student_patches[masks]
            teacher_patches = teacher_patches[masks]
        elif self.gram_tokens_used == "unmasked":
            student_patches = student_patches[~masks]
            teacher_patches = teacher_patches[~masks]

        return {
            "student_patches": student_patches,  # [n_crops * B, P, D] or [n_selected_patches, D]
            "teacher_patches": teacher_patches,  # [n_crops * B, P, D] or [n_selected_patches, D]
            # Unmasked patches, for computing statistics
            "orig_student_patches": orig_student_patches,  # [n_crops * B, P, D]
            "orig_teacher_patches": orig_teacher_patches,  # [n_crops * B, P, D]
        }

    def get_student_output(self, *, global_crops, local_crops, upperbound, masks, mask_indices_list):
        n_global_crops, B, rgb, H, W = global_crops.shape
        n_local_crops, B, rgb, H, W = local_crops.shape

        global_crops = global_crops.flatten(0, 1)

        # Forward global and local crops through the student backbone jointly
        global_out, local_out = self.student.backbone(
            [global_crops, local_crops.flatten(0, 1)],
            masks=[masks if not self.is_distillation_enabled else None, None],
            is_training=True,
        )
        g_cls, g_reg, g_patch = (
            global_out["x_norm_clstoken"],
            global_out["x_storage_tokens"],
            global_out["x_norm_patchtokens"],
        )
        l_cls, l_reg, l_patch = (
            local_out["x_norm_clstoken"],
            local_out["x_storage_tokens"],
            local_out["x_norm_patchtokens"],
        )

        # IBOT head only on masked patches
        masked_patches_pre_head = torch.index_select(g_patch.flatten(0, 1), dim=0, index=mask_indices_list)
        global_masked_patch_after_head = self.student.ibot_head(masked_patches_pre_head)

        # DINO head on CLS tokens (all in one pass)
        buffer = [
            g_cls,  # [n_global_crops * B, D]
            l_cls,  # [n_local_crops * B, D]
        ]
        sizes = [x.shape[0] for x in buffer]
        buffer = torch.cat(buffer, dim=0)  # [n_global_crops * B + n_local_crops * B, D]
        buffer = self.student.dino_head(buffer)  # [n_global_crops * B + n_local_crops * B, K]
        buffer = torch.split_with_sizes(buffer, sizes, dim=0)

        global_out = {
            "cls_pre_head": g_cls.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, D]
            "reg_pre_head": g_reg.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, R, D]
            "patch_pre_head": g_patch.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, P, D]
            "cls_after_head": buffer[0].unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, K],
            "masked_patch_after_head": global_masked_patch_after_head,  # [n_masked_patches, K]
            "masked_patch_pre_head": masked_patches_pre_head,  # [n_masked_patches, D]
        }
        local_out = {
            "cls_pre_head": l_cls.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, D]
            "reg_pre_head": l_reg.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, R, D]
            "patch_pre_head": l_patch.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, P, D]
            "cls_after_head": buffer[1].unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, K],
        }

        return global_out, local_out

    def compute_pk_distill_loss(self, data, student_global):
        """Stripe-student patch tokens pick the peak-phase teacher's token of x over that of a phase-rotated x."""
        pcfg = self.cfg.pk_distill
        if self._pk_teacher[0] is None:
            logger.info(f"Loading peak-phase teacher from {pcfg.teacher_checkpoint}")
            self._pk_teacher[0] = build_line_teacher(pcfg.teacher_checkpoint)
        n = data["global_crops_pk"].shape[0]
        toks = pk_teacher_tokens(
            self._pk_teacher[0], torch.cat([data["global_crops_pk"], data["global_crops_pk_neg"]], 0)
        )
        pos, neg = toks[:n], toks[n:]
        student_tokens = student_global["patch_pre_head"].flatten(0, 1)  # [2B, P, D], crop-major like the pk crops
        side = int(round(pos.shape[1] ** 0.5))
        loss, stats = pk_patch_infonce(
            self.student.pk_head,
            student_tokens,
            pos,
            neg,
            side,
            n_tokens=pcfg.n_tokens,
            top_frac=pcfg.top_frac,
            temperature=pcfg.temperature,
        )
        return pcfg.weight * loss, {"pk_infonce_loss": loss.detach(), **stats}

    def _line_whiten(self, t):
        """line_distill.target_whiten = path of tools/teacher_whiten_stats.py output: fixed centering + ZCA whitening
        of the teacher targets (the off-the-shelf DINOv3-L's raw targets are crowded: cos 0.76 between unrelated
        series), eps picked by line_distill.whiten_eps. Empty: targets unchanged."""
        lcfg = self.cfg.line_distill
        path = lcfg.get("target_whiten", "")
        if not path:
            return t
        if self._line_whiten_stats[0] is None:
            st = torch.load(path, map_location="cpu")
            W = st["W"][float(lcfg.get("whiten_eps", 0.03))]
            self._line_whiten_stats[0] = (st["mu"].to(t.device), W.to(t.device))
            logger.info(f"line targets whitened with {path} eps {lcfg.get('whiten_eps', 0.03)}")
        mu, W = self._line_whiten_stats[0]
        return (t.float() - mu) @ W

    def compute_line_distill_loss(self, data, student_global, student_local):
        """Wavelet crops predict the frozen windows encoder's features of the same time span's line plot."""
        lcfg = self.cfg.line_distill
        if self._line_teacher[0] is None:
            logger.info(f"Loading line teacher from {lcfg.teacher_checkpoint}")
            self._line_teacher[0] = build_line_teacher(lcfg.teacher_checkpoint)
        lines = torch.cat([data["global_crops_line"], data["local_crops_line"]], 0)
        n_local = data["local_crops_line"].shape[0] // (data["global_crops_line"].shape[0] // 2)
        if lcfg.get("full_height", False):
            # B': full-height student views (every scale row of the crop's time span, no band), pooled as
            # [CLS | |W|-weighted patch mean] so the phase of the tokens that carry energy dominates the feature.
            ps = self.cfg.student.patch_size
            crops = [data["global_crops_fh"].cuda(non_blocking=True)]
            if n_local > 0:
                crops.append(data["local_crops_fh"].cuda(non_blocking=True))
            outs = self.student.backbone(crops, masks=[None] * len(crops), is_training=True)
            feats = []
            for o, im in zip(outs, crops):
                tok = o["x_norm_patchtokens"]
                if lcfg.get("pool", "mean") == "wmag":
                    w = magnitude_weights(im, ps, self.cfg.crops.rgb_mean[0], self.cfg.crops.rgb_std[0])
                    pooled = (w.to(tok.dtype)[..., None] * tok).sum(1)
                else:
                    pooled = tok.mean(1)
                feats.append(torch.cat([o["x_norm_clstoken"], pooled], -1))
            pred = self.student.line_head(torch.cat(feats, 0))
        elif lcfg.get("mask_band", False):
            # Band-free pathway: a SEPARATE student forward of the same crops with the top patch row (which holds the
            # magnitude band: 14 px of a 224 crop, 6 px of a 96 crop) cut off, so the contrastive term sees no band
            # tokens at all (no attention to them, none in the pooled feature). DINO / iBOT still use the full crops.
            ps = self.cfg.student.patch_size
            B = data["global_crops_line"].shape[0] // 2
            crops = [data["collated_global_crops"].cuda(non_blocking=True)[:, :, ps:, :]]
            if n_local > 0:
                crops.append(data["collated_local_crops"][: n_local * B].cuda(non_blocking=True)[:, :, ps:, :])
            outs = self.student.backbone(crops, masks=[None] * len(crops), is_training=True)
            feats = torch.cat([torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], -1) for o in outs], 0)
            pred = self.student.line_head(feats)
        else:
            pred = self.student.line_head(student_features(student_global, student_local, n_local))
        if lcfg.get("loss", "regress") == "infonce":
            neg = torch.cat([data["global_crops_line_neg"], data["local_crops_line_neg"]], 0)
            both = self._line_whiten(line_teacher_targets(self._line_teacher[0], torch.cat([lines, neg], 0)))
            pos_t, neg_t = both[: lines.shape[0]], both[lines.shape[0] :]
            batch_size = data["global_crops_line"].shape[0] // 2
            loss, stats = line_infonce_loss(pred, pos_t, neg_t, batch_size, lcfg.get("temperature", 0.1))
            return lcfg.weight * loss, {"line_infonce_loss": loss.detach(), **stats}
        target = line_teacher_targets(self._line_teacher[0], lines)
        loss = line_distill_loss(pred, target)
        return lcfg.weight * loss, {"line_distill_loss": loss.detach()}

    def compute_band_loss(self, data, teacher_global, student_global, student_local, *, teacher_temp):
        """Auxiliary DINO loss on the 4 B4 band means, masked by per-view band coverage."""
        bcfg = self.cfg.band
        ps = self.cfg.student.patch_size
        common = {
            "patch_size": ps,
            "band_frac": self.cfg.crops.band_frac,
            "bounds": tuple(bcfg.bounds),
            "min_cover": bcfg.min_cover,
        }
        g_patch = student_global["patch_pre_head"]  # [2, B, P, D]
        l_patch = student_local["patch_pre_head"]  # [n_local, B, P_l, D]
        n_g, B = g_patch.shape[:2]
        n_l = l_patch.shape[0]
        g_size = self.cfg.crops.global_crops_size
        l_size = self.cfg.crops.local_crops_size
        g_geom = data["global_crops_geom"].cuda(non_blocking=True)
        l_geom = data["local_crops_geom"].cuda(non_blocking=True)
        g_w, g_valid = band_row_weights(g_geom, n_rows=g_size // ps, crop_size=g_size, **common)
        l_w, l_valid = band_row_weights(l_geom, n_rows=l_size // ps, crop_size=l_size, **common)
        if bcfg.global_only:
            # Local crops cover a band only ~1/3 of the time; masking them (rather than skipping the
            # forward) leaves the band heads' FSDP call pattern unchanged and only global<->global pairs.
            l_valid = torch.zeros_like(l_valid)

        s_g = pool_bands(g_patch.flatten(0, 1), g_w)  # [2B, 4, D]
        s_l = pool_bands(l_patch.flatten(0, 1), l_w)  # [n_l B, 4, D]
        with torch.no_grad():
            t_g = pool_bands(teacher_global["patch_pre_head"].flatten(0, 1), g_w)  # [2B, 4, D]

        s_valid = torch.cat([g_valid, l_valid], 0).unflatten(0, (n_g + n_l, B))  # [S, B, 4]
        t_valid = g_valid.unflatten(0, (n_g, B))  # [T, B, 4]
        with torch.no_grad():
            t_logits_all = self.teacher.band_heads([t_g[:, k] for k in range(4)])
        s_logits_all = self.student.band_heads([torch.cat([s_g[:, k], s_l[:, k]], 0) for k in range(4)])
        total, out = 0.0, {}
        for k, name in enumerate(("mag", "b1", "b2", "b3")):
            with torch.no_grad():
                t_probs = self.band_loss.sinkhorn_knopp_teacher(t_logits_all[k], teacher_temp=teacher_temp)
            s_logits = s_logits_all[k]
            loss_k, n_pairs = masked_dino_loss(
                s_logits.unflatten(0, (n_g + n_l, B)),
                t_probs.unflatten(0, (n_g, B)),
                s_valid[..., k],
                t_valid[..., k],
                student_temp=self.band_loss.student_temp,
                n_diag=n_g,
            )
            total = total + bcfg.loss_weight * loss_k
            out[f"band_{name}_loss"] = loss_k
            out[f"band_{name}_pairs"] = n_pairs
        out["band_valid_frac_global"] = g_valid.float().mean()
        out["band_valid_frac_local"] = l_valid.float().mean()
        return total, out

    def compute_losses(
        self,
        *,
        teacher_global,
        student_global,
        student_local,
        gram_global,
        masks,
        mask_indices_list,
        masks_weight,
        iteration,
    ):
        n_global_crops = student_global["cls_after_head"].shape[0]
        n_local_crops = student_local["cls_after_head"].shape[0]
        loss_dict = {}
        loss_accumulator = 0.0

        # Loss scales like in DINOv2, these are multiplied with the loss weights from the config
        dino_global_terms = (
            n_global_crops * (n_global_crops - 1) if self.dino_global_ignore_diagonal else n_global_crops**2
        )
        dino_local_terms = n_global_crops * n_local_crops
        dino_global_scale = dino_global_terms / (dino_global_terms + dino_local_terms)
        dino_local_scale = dino_local_terms / (dino_global_terms + dino_local_terms)
        koleo_scale = n_global_crops

        # DINO local loss: compare post-head CLS tokens: student(local crops) vs. teacher(global crops)
        dino_local_crops_loss = self.dino_loss(
            student_logits=student_local["cls_after_head"],
            teacher_probs=teacher_global["cls_centered"],
        )
        loss_dict["dino_local_crops_loss"] = dino_local_crops_loss

        # Reweighting of DINO loss
        if self.cfg.dino.reweight_dino_local_loss:
            local_weight = self.dino_local_loss_schedule[iteration]
        else:
            local_weight = 1.0

        loss_dict["dino_local_loss_weight"] = local_weight
        loss_accumulator += self.dino_loss_weight * dino_local_scale * local_weight * dino_local_crops_loss

        # DINO global loss: compare post-head CLS tokens: student(global crops) vs. teacher(global crops)
        dino_global_crops_loss = self.dino_loss(
            student_logits=student_global["cls_after_head"],
            teacher_probs=teacher_global["cls_centered"],
            ignore_diagonal=self.dino_global_ignore_diagonal,
        )
        loss_dict["dino_global_crops_loss"] = dino_global_crops_loss
        loss_accumulator += self.dino_loss_weight * dino_global_scale * dino_global_crops_loss

        # Koleo: regularize pre-head CLS tokens of student(global crops)
        koleo_loss = sum(self.koleo_loss(x) for x in student_global["cls_pre_head"]) / n_global_crops
        loss_dict["koleo_loss"] = koleo_loss
        loss_accumulator += self.dino_koleo_loss_weight * koleo_scale * koleo_loss

        # IBOT loss
        ibot_patch_loss = self.ibot_patch_loss.forward_masked(
            student_global["masked_patch_after_head"],
            teacher_global["masked_patch_centered"],
            student_masks_flat=masks,
            n_masked_patches=mask_indices_list.shape[0],
            masks_weight=masks_weight,
        )
        loss_dict["ibot_loss"] = ibot_patch_loss
        loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        # Gram loss
        if self.gram_use_loss:
            gram_loss = self.gram_loss(
                gram_global["student_patches"],
                gram_global["teacher_patches"],
                img_level=self.gram_img_level,
            )

            if self.gram_loss_schedule is not None:
                gram_loss_weight = self.gram_loss_schedule[iteration]
            else:
                gram_loss_weight = self.gram_loss_weight

            loss_dict["gram_loss_weight"] = gram_loss_weight
            loss_accumulator += gram_loss * gram_loss_weight
            loss_dict["gram_loss"] = gram_loss

            if self.gram_compute_stats:
                with torch.no_grad():
                    # Save stats over masked / unmasked tokens
                    gram_loss_masked = self.gram_loss(
                        gram_global["orig_student_patches"][masks].detach(),
                        gram_global["orig_teacher_patches"][masks],
                        img_level=False,
                    )
                    loss_dict["stats_only/masked_gram_loss"] = gram_loss_masked
                    gram_loss_unmasked = self.gram_loss(
                        gram_global["orig_student_patches"][~masks].detach(),
                        gram_global["orig_teacher_patches"][~masks],
                        img_level=False,
                    )
                    loss_dict["stats_only/unmasked_gram_loss"] = gram_loss_unmasked

        return loss_accumulator, loss_dict

    def train(self):
        super().train()
        self.teacher.eval()
        if self.has_gram_teacher:
            self.gram_teacher.eval()

    def forward(self, inputs):
        raise NotImplementedError

    def backprop_loss(self, loss):
        loss.backward()

    def update_ema(self, m):
        if self.ema_params_lists is None:
            s_params, t_params = [], []
            for k in self.student.keys():
                for s_p, t_p in zip(self.student[k].parameters(), self.model_ema[k].parameters()):
                    s_params.append(s_p)
                    t_params.append(t_p)
            self.ema_params_lists = (s_params, t_params)

        student_param_list, teacher_param_list = self.ema_params_lists
        with torch.no_grad():
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    @torch.no_grad()
    def gram_load_ema_teacher(self):
        if not self.has_gram_teacher:
            return
        use_lora = getattr(self.cfg, "lora", None) and self.cfg.lora.use_lora
        skip_load_prefixes = ["dino_head.", "ibot_head.", "band_heads.", "line_head.", "pk_head."]
        gram_state = {}
        for k, v in self.model_ema.state_dict().items():
            if any(k.startswith(prefix) for prefix in skip_load_prefixes):
                continue
            if use_lora:
                if ".lora_A" in k or ".lora_B" in k:  # skip LoRA matrices
                    continue
                k = k.replace("_checkpoint_wrapped_module.", "")  # FSDP wrapper cleanup only
            gram_state[k] = v
        self.gram_teacher.load_state_dict(gram_state)
        self.gram_teacher.requires_grad_(False)
        self.gram_teacher.eval()
        self.gram_teacher_initialized = True

    def build_data_augmentation_dino(self, cfg):
        return DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
            gram_teacher_crops_size=cfg.crops.gram_teacher_crops_size,
            gram_teacher_no_distortions=cfg.crops.gram_teacher_no_distortions,
            local_crops_subset_of_global_crops=cfg.crops.localcrops_subset_of_globalcrops,
            share_color_jitter=cfg.crops.share_color_jitter,
            horizontal_flips=cfg.crops.horizontal_flips,
            preserve_channel_semantics=cfg.crops.preserve_channel_semantics,
            time_axis_crops=cfg.crops.time_axis_crops,
            photometric_jitter=cfg.crops.photometric_jitter,
            band_frac=cfg.crops.band_frac,
            mean=cfg.crops.rgb_mean,
            std=cfg.crops.rgb_std,
            line_teacher_locals=cfg.line_distill.n_local
            if cfg.get("line_distill") and cfg.line_distill.enabled
            else -1,
            line_teacher_hard_negatives=bool(
                cfg.get("line_distill") and cfg.line_distill.enabled and cfg.line_distill.get("loss") == "infonce"
            ),
            pk_teacher=bool(cfg.get("pk_distill") and cfg.pk_distill.enabled),
            line_teacher_neg_max_period_frac=float(
                cfg.line_distill.get("neg_max_period_frac", 0.0) if cfg.get("line_distill") else 0.0
            ),
            line_teacher_full_height=bool(cfg.get("line_distill") and cfg.line_distill.get("full_height", False)),
        )

    def get_maybe_fused_params_for_submodel(self, m: nn.Module):
        params_groups = get_params_groups_with_decay_fsdp(
            model=m,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
            dino_head_wd_multiplier=self.cfg.optim.dino_head_wd_multiplier,
        )
        if self.cfg.optim.multi_tensor_optim:
            fused_params_groups = fuse_params_groups(params_groups)
            logger.info("fusing param groups")

            for g in fused_params_groups:
                g["foreach"] = True
                g["fused"] = True
            return fused_params_groups
        else:
            return params_groups

    def get_params_groups(self):
        all_params_groups = []
        for name, m in self.student.items():
            logger.info(f"Getting paramer groups for {name}")
            all_params_groups += self.get_maybe_fused_params_for_submodel(m)
        return all_params_groups

    def prepare_for_distributed_training(self) -> None:
        process_subgroup = distributed.get_process_subgroup()
        default_process_group = distributed.get_default_process_group()
        inference_only_models = [self.model_ema]
        inference_only_models_process_groups = [process_subgroup]
        if self.has_gram_teacher:
            inference_only_models.append(self.gram_teacher)
            inference_only_models_process_groups.append(default_process_group)
        if self.cfg.distillation.enabled:
            inference_only_models.append(self.teacher)
            inference_only_models_process_groups.append(default_process_group)
        ac_compile_parallelize(
            trained_model=self.student,
            inference_only_models=inference_only_models,
            cfg=self.cfg,
            trained_model_process_group=process_subgroup,
            inference_only_models_process_groups=inference_only_models_process_groups,
        )

    def broadcast_to_subgroups(self, tensor, over_dim, global_batch_size=None):
        """
        This is an operation that takes a tensor from the default process group, gathers it, stacks it, then scatters it within a smaller process subgroup
        """
        world_size = distributed.get_world_size()
        subgroup_size = distributed.get_subgroup_size()
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]

        torch.distributed.all_gather(gathered, tensor)
        catted = torch.cat(gathered, dim=over_dim)
        if global_batch_size is not None:
            catted = catted.narrow(dim=over_dim, start=0, length=global_batch_size)

        return catted.chunk(subgroup_size, dim=over_dim)[distributed.get_subgroup_rank()].clone()

    def apply_lora(self, model: nn.Module) -> nn.Module:
        cfg = self.cfg
        model = apply_manual_lora(
            model,
            target_modules=list(cfg.lora.target_modules),
            rank=cfg.lora.r,
            alpha=cfg.lora.alpha,
            dropout=cfg.lora.dropout,
        )
        if getattr(cfg.lora, "freeze_base", True):
            model = self._freeze_lora_base(model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info("Manual LoRA applied: trainable params %s / %s", f"{trainable:,}", f"{total:,}")
        return model

    def _freeze_lora_base(self, model: nn.Module) -> nn.Module:
        """Freeze every backbone weight the adapters did not replace.

        `apply_manual_lora` freezes only the layers it wraps, so without this the
        MLPs keep training at full rank and the run is a full fine-tune.
        `lora.trainable_modules` opts substrings back in.
        """
        keep = tuple(getattr(self.cfg.lora, "trainable_modules", None) or ())
        frozen = 0
        for name, param in model.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                continue
            if any(k in name for k in keep):
                # requires_grad_(True), not `continue`: LoRALinear.__init__ already
                # froze the base weight of every layer it wrapped, so merely skipping
                # here leaves qkv/proj/fc1/fc2 frozen and only frees the norms and
                # layerscale gammas LoRA does not wrap. patch_embed worked by luck --
                # it is a Conv2d and was never wrapped.
                param.requires_grad_(True)
                continue
            param.requires_grad_(False)
            frozen += param.numel()
        logger.info("LoRA base frozen: %s params (kept trainable: %s)", f"{frozen:,}", list(keep) or "none")
        return model

    def _init_lora_parameters(self):
        initialized = 0
        for module in self.student.modules():
            if not hasattr(module, "reset_lora_parameters"):
                continue
            module.reset_lora_parameters(init_lora_weights=True)
            initialized += 1
        logger.info("Initialized LoRA adapters for %d wrapped modules", initialized)

    def _log_parameter_stats(self):
        for name, module in [("student", self.student), ("teacher", self.teacher)]:
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            logger.info(f"OPTIONS -- {name.upper()} -- total params: {total:,}")
            logger.info(f"OPTIONS -- {name.upper()} -- trainable params: {trainable:,}")
            logger.info(f"OPTIONS -- {name.upper()} -- frozen params: {total - trainable:,}")

    def _copy_student_to_ema(self):
        # Both student and teacher have identical structure (with or without LoRA)
        self.model_ema.load_state_dict(self.student.state_dict())

    def update_gram(self, m=0):
        if not self.has_gram_teacher:
            return
        logger.info("Updating gram teacher with teacher weights.")
        if self.gram_params_lists is None:
            gramteacher_param_list = []
            teacher_param_list = []
            for k in self.gram_teacher.keys():
                gt_params = dict(self.gram_teacher[k].named_parameters())
                t_params_raw = dict(self.model_ema[k].named_parameters())
                t_params_canonical = {}
                for t_name, t_p in t_params_raw.items():
                    if ".lora_A" in t_name or ".lora_B" in t_name:  # skip LoRA matrices
                        continue
                    canonical = t_name.replace("_checkpoint_wrapped_module.", "")  # FSDP cleanup only
                    t_params_canonical[canonical] = t_p
                for name, gt_p in gt_params.items():
                    if name not in t_params_canonical:
                        raise RuntimeError(
                            f"Gram teacher param '{k}.{name}' not found in EMA teacher "
                            f"(canonical keys: {list(t_params_canonical.keys())[:5]}...)"
                        )
                    if gt_p.shape != t_params_canonical[name].shape:
                        raise RuntimeError(
                            f"Shape mismatch for '{k}.{name}': "
                            f"gram {gt_p.shape} vs teacher {t_params_canonical[name].shape}"
                        )
                    gramteacher_param_list.append(gt_p)
                    teacher_param_list.append(t_params_canonical[name])
            self.gram_params_lists = (gramteacher_param_list, teacher_param_list)
        else:
            gramteacher_param_list, teacher_param_list = self.gram_params_lists

        with torch.no_grad():
            torch._foreach_mul_(gramteacher_param_list, m)
            torch._foreach_add_(gramteacher_param_list, teacher_param_list, alpha=1 - m)
