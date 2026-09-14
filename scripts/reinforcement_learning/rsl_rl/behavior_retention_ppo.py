"""PPO with a small fixed behavior-retention reference set."""

from pathlib import Path

import torch
from tensordict import TensorDict
from torch.nn import functional as F

from rsl_rl.algorithms.ppo import PPO


def _norm(tensors):
    return torch.sqrt(sum(tensor.square().sum() for tensor in tensors))


class BehaviorRetentionPPO(PPO):
    """Add reference-action gradients without copying RSL-RL's PPO update."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        retention_dataset: str,
        retention_coef: float = 1.0,
        retention_batch_size: int = 256,
        **kwargs,
    ):
        super().__init__(actor, critic, storage, **kwargs)
        if retention_coef < 0 or retention_batch_size <= 0:
            raise ValueError("retention_coef must be non-negative and retention_batch_size must be positive")
        data = torch.load(Path(retention_dataset), map_location="cpu", weights_only=True)
        observations = data.get("observations")
        actions = data.get("actions")
        input_dim = next(m.in_features for m in actor.mlp.modules() if isinstance(m, torch.nn.Linear))
        if not isinstance(observations, torch.Tensor) or observations.ndim != 2 or observations.shape[1] != input_dim:
            raise ValueError(f"Retention observations must be an [N, {input_dim}] tensor matching the actor")
        if not isinstance(actions, torch.Tensor) or actions.shape != (observations.shape[0], 16):
            raise ValueError("Retention actions must be an [N, 16] tensor aligned with observations")
        if observations.shape[0] == 0 or not torch.isfinite(observations).all() or not torch.isfinite(actions).all():
            raise ValueError("Retention dataset must be non-empty and finite")

        self.retention_dataset = str(Path(retention_dataset).resolve())
        self.retention_coef = float(retention_coef)
        self.retention_batch_size = int(retention_batch_size)
        self.retention_observations = observations.to(self.device).detach()
        self.retention_actions = actions.to(self.device).detach()
        self.retention_metadata = data.get("metadata", {})
        self.retention_cursor = 0
        self._retention_metrics = []
        self._ppo_grads = {}
        self._capture_ppo_grads = False
        self._actor_parameters = tuple(self.actor.parameters())
        self._mlp_parameters = tuple(self.actor.mlp.parameters())
        self._step_parameters_before = None
        self._gradient_handles = []
        self._optimizer_handles = []
        if self.retention_coef > 0:
            self._install_retention_hooks()

    def _install_retention_hooks(self):
        self._capture_ppo_grads = True
        for parameter in self._actor_parameters:
            self._gradient_handles.append(
                parameter.register_hook(lambda gradient, parameter=parameter: self._capture_gradient(parameter, gradient))
            )
        self._optimizer_handles.append(self.optimizer.register_step_pre_hook(self._add_retention_gradient))
        self._optimizer_handles.append(self.optimizer.register_step_post_hook(self._record_parameter_update))

    def _capture_gradient(self, parameter, gradient):
        if self._capture_ppo_grads:
            previous = self._ppo_grads.get(parameter)
            self._ppo_grads[parameter] = gradient.detach().clone() if previous is None else previous + gradient.detach()
        return gradient

    def _next_reference_batch(self):
        count = self.retention_observations.shape[0]
        indices = torch.arange(
            self.retention_cursor,
            self.retention_cursor + self.retention_batch_size,
            device=self.device,
        ) % count
        self.retention_cursor = int((self.retention_cursor + self.retention_batch_size) % count)
        observations = TensorDict(
            {"policy": self.retention_observations[indices]},
            batch_size=[self.retention_batch_size],
            device=self.device,
        )
        return observations, self.retention_actions[indices]

    def _add_retention_gradient(self, _optimizer, _args, _kwargs):
        if not self._ppo_grads:
            raise RuntimeError("No fresh PPO actor gradients were captured before optimizer.step")
        raw_ppo_grads = [
            self._ppo_grads.get(parameter, torch.zeros_like(parameter)) for parameter in self._actor_parameters
        ]
        observations, target_actions = self._next_reference_batch()
        self._capture_ppo_grads = False
        try:
            predicted_actions = self.actor(observations)
            leg_loss = F.mse_loss(predicted_actions[:, :12], target_actions[:, :12])
            wheel_loss = F.mse_loss(predicted_actions[:, 12:], target_actions[:, 12:])
            retention_loss = 0.5 * (leg_loss + wheel_loss)
            scaled_bc_grads = torch.autograd.grad(
                self.retention_coef * retention_loss,
                self._mlp_parameters,
                allow_unused=False,
            )
        finally:
            self._capture_ppo_grads = True

        for parameter, gradient in zip(self._actor_parameters, raw_ppo_grads, strict=True):
            parameter.grad = gradient.clone()
        for parameter, gradient in zip(self._mlp_parameters, scaled_bc_grads, strict=True):
            parameter.grad.add_(gradient)

        joint_preclip_norm = torch.nn.utils.clip_grad_norm_(self._actor_parameters, self.max_grad_norm)
        joint_postclip_norm = _norm([parameter.grad for parameter in self._actor_parameters])
        self._step_parameters_before = [parameter.detach().clone() for parameter in self._actor_parameters]
        ppo_norm = _norm(raw_ppo_grads)
        bc_norm = _norm(scaled_bc_grads)
        bc_by_parameter = dict(zip(self._mlp_parameters, scaled_bc_grads, strict=True))
        ppo_bc_dot = sum(
            (raw * bc_by_parameter.get(parameter, torch.zeros_like(parameter))).sum()
            for parameter, raw in zip(self._actor_parameters, raw_ppo_grads, strict=True)
        )
        self._retention_metrics.append(
            {
                "loss": float(retention_loss.detach()),
                "leg_loss": float(leg_loss.detach()),
                "wheel_loss": float(wheel_loss.detach()),
                "ppo_raw_grad_norm": float(ppo_norm),
                "bc_scaled_grad_norm": float(bc_norm),
                "ppo_bc_cosine": float(ppo_bc_dot / (ppo_norm * bc_norm).clamp_min(1.0e-12)),
                "joint_preclip_grad_norm": float(joint_preclip_norm),
                "joint_postclip_grad_norm": float(joint_postclip_norm),
                "clip_factor": min(1.0, self.max_grad_norm / (float(joint_preclip_norm) + 1.0e-12)),
            }
        )
        self._ppo_grads.clear()

    def _record_parameter_update(self, _optimizer, _args, _kwargs):
        if self._step_parameters_before is None:
            raise RuntimeError("Missing pre-step actor parameters")
        updates = [
            parameter.detach() - before
            for parameter, before in zip(self._actor_parameters, self._step_parameters_before, strict=True)
        ]
        self._retention_metrics[-1]["actor_update_norm"] = float(_norm(updates))
        self._step_parameters_before = None

    def update(self):
        if self.retention_coef <= 0:
            return super().update()
        self._retention_metrics.clear()
        losses = super().update()
        if self._ppo_grads:
            raise RuntimeError("Stale PPO gradients remained after update")
        for name in self._retention_metrics[0]:
            losses[f"retention_{name}"] = sum(row[name] for row in self._retention_metrics) / len(
                self._retention_metrics
            )
        return losses

    def save(self):
        state = super().save()
        state["retention_state"] = {"cursor": self.retention_cursor}
        return state

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        self.retention_cursor = int(loaded_dict.get("retention_state", {}).get("cursor", 0))
        return load_iteration


__all__ = ["BehaviorRetentionPPO"]
