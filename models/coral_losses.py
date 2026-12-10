from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConQueueLoss(nn.Module):
    """
    Supervised Contrastive Loss con Cola Fresca (64) y Repulsión de Pares Difíciles (2.5x)
    sobre el cruce Violence (1) <-> Weaponized (2).
    """

    def __init__(
        self,
        temperature: float = 0.10,
        proj_dim: int = 256,
        queue_size: int = 64,
        hard_neg_weight: float = 2.5,
    ):
        super().__init__()
        self.temperature = temperature
        self.queue_size = queue_size
        self.hard_neg_weight = hard_neg_weight

        self.register_buffer("queue_z", torch.zeros(max(queue_size, 1), proj_dim, dtype=torch.float32))
        self.register_buffer("queue_y", torch.full((max(queue_size, 1),), -1, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_count", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def reset_queue(self):
        self.queue_z.zero_()
        self.queue_y.fill_(-1)
        self.queue_ptr.zero_()
        self.queue_count.zero_()

    @torch.no_grad()
    def _enqueue(self, z: torch.Tensor, labels: torch.Tensor):
        if self.queue_size <= 0:
            return
        bs = z.shape[0]
        if bs >= self.queue_size:
            self.queue_z[:] = z[-self.queue_size :]
            self.queue_y[:] = labels[-self.queue_size :]
            self.queue_ptr[0] = 0
            self.queue_count[0] = self.queue_size
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + bs
        if end <= self.queue_size:
            self.queue_z[ptr:end] = z
            self.queue_y[ptr:end] = labels
        else:
            first = self.queue_size - ptr
            self.queue_z[ptr:] = z[:first]
            self.queue_y[ptr:] = labels[:first]
            rem = bs - first
            self.queue_z[:rem] = z[first:]
            self.queue_y[:rem] = labels[first:]

        self.queue_ptr[0] = end % self.queue_size
        self.queue_count[0] = min(int(self.queue_count.item()) + bs, self.queue_size)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        z_anchor = F.normalize(features.float(), p=2, dim=1)
        y_anchor = labels.contiguous().view(-1)
        B = z_anchor.shape[0]

        valid_q = int(self.queue_count.item()) if self.queue_size > 0 else 0
        if valid_q > 0:
            z_all = torch.cat([z_anchor, self.queue_z[:valid_q].detach()], dim=0)
            y_all = torch.cat([y_anchor, self.queue_y[:valid_q].detach()], dim=0)
        else:
            z_all = z_anchor
            y_all = y_anchor

        total_n = z_all.shape[0]
        logits = torch.matmul(z_anchor, z_all.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        self_mask = torch.zeros((B, total_n), dtype=torch.bool, device=device)
        self_mask[:, :B] = torch.eye(B, dtype=torch.bool, device=device)
        logits_mask = ~self_mask

        pos_mask = torch.eq(y_anchor.view(-1, 1), y_all.view(1, -1)) & logits_mask

        neg_weights = torch.ones((B, total_n), dtype=torch.float32, device=device)
        if self.hard_neg_weight > 1.0:
            hard_pair = (
                ((y_anchor.view(-1, 1) == 1) & (y_all.view(1, -1) == 2))
                | ((y_anchor.view(-1, 1) == 2) & (y_all.view(1, -1) == 1))
            )
            neg_weights = torch.where(
                hard_pair,
                torch.full_like(neg_weights, float(self.hard_neg_weight)),
                neg_weights,
            )

        exp_logits = torch.exp(logits) * logits_mask.float() * neg_weights
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_counts = pos_mask.sum(dim=1)
        valid_anchors = pos_counts > 0
        if valid_anchors.any():
            mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid_anchors] / pos_counts[valid_anchors].float()
            loss = -mean_log_prob_pos.mean()
        else:
            loss = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)

        self._enqueue(z_anchor.detach(), y_anchor.detach())
        return loss


class CORALCombinedLoss(nn.Module):
    """L_CORAL = L_CE + lambda(e) * L_SupConHardQueue(z_res, y; tau_SC)."""

    def __init__(
        self,
        use_coral: bool = True,
        lambda_base: float = 0.22,
        tau_sc: float = 0.10,
        proj_dim: int = 256,
        queue_size: int = 64,
        hard_neg_weight: float = 2.5,
        warmup_epochs: int = 2,
        label_smoothing: float = 0.05,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.use_coral = use_coral
        self.lambda_base = lambda_base
        self.warmup_epochs = warmup_epochs

        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.ce_loss = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
        self.supcon_loss = SupConQueueLoss(
            temperature=tau_sc,
            proj_dim=proj_dim,
            queue_size=queue_size,
            hard_neg_weight=hard_neg_weight,
        )

    def reset_queue(self):
        self.supcon_loss.reset_queue()

    def get_lambda(self, epoch: int, total_epochs: int) -> float:
        if not self.use_coral:
            return 0.0
        if epoch <= 1:
            return 0.0
        if self.warmup_epochs > 1 and epoch <= self.warmup_epochs:
            return float(self.lambda_base * 0.5)
        return float(self.lambda_base)

    def forward(self, logits: torch.Tensor, z_proj: torch.Tensor, labels: torch.Tensor, epoch: int, total_epochs: int):
        loss_ce = self.ce_loss(logits, labels)
        lam = self.get_lambda(epoch, total_epochs)

        if self.use_coral and z_proj is not None and lam > 0.0:
            loss_con = self.supcon_loss(z_proj, labels)
            loss_total = loss_ce + lam * loss_con
        else:
            loss_con = torch.tensor(0.0, device=logits.device)
            loss_total = loss_ce

        return loss_total, {
            "total": float(loss_total.detach().item()),
            "ce": float(loss_ce.detach().item()),
            "supcon": float(loss_con.detach().item()),
            "lambda": lam,
        }