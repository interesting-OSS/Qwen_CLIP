import torch
import torch.nn as nn
import clip

from lora import apply_lora_to_clip, get_lora_stats, merge_lora as _merge, unmerge_lora as _unmerge


class BLIPCLIPEmotionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.clip_model, _ = clip.load(
            config.clip_model_name,
            device=config.device
        )
        self.clip_model = self.clip_model.to(dtype=config.dtype)

        # Apply LoRA to CLIP encoders (visual + text)
        if config.lora_enabled:
            # Step 1: freeze all CLIP parameters
            for param in self.clip_model.parameters():
                param.requires_grad = False
            # Step 2: inject LoRA (creates new trainable lora_A / lora_B)
            apply_lora_to_clip(
                self.clip_model,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )
            # After LoRA injection, only LoRA params + bias (unfrozen) are trainable
            stats = get_lora_stats(self.clip_model)
            print(f"[模型] LoRA参数: {stats['lora_params']:,} | "
                  f"其他可训练: {stats['fusion_params']:,} | "
                  f"冻结: {stats['frozen_params']:,}")
        else:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        clip_feat_dim = self.clip_model.visual.output_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(clip_feat_dim * 2, config.hidden_dim, dtype=config.dtype),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_dim, config.num_classes, dtype=config.dtype)
        )

    def forward(self, images, texts):
        img_feats = self.clip_model.encode_image(images)
        text_feats = self.clip_model.encode_text(texts)

        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

        combined_feats = torch.cat([img_feats, text_feats], dim=1)
        logits = self.fusion_head(combined_feats)
        return logits

    def merge_lora(self):
        """Merge LoRA weights for faster inference."""
        count = _merge(self.clip_model)
        if count:
            print(f"[LoRA] 已合并 {count} 层权重，推理加速")

    def unmerge_lora(self):
        """Unmerge to resume training."""
        count = _unmerge(self.clip_model)
        if count:
            print(f"[LoRA] 已解并 {count} 层权重，恢复训练")
