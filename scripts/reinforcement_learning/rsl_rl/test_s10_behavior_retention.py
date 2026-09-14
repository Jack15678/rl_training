"""Small real-hook check for the S10 behavior-retention actor gradient."""

import copy
import torch
from tensordict import TensorDict

from behavior_retention_ppo import BehaviorRetentionPPO


class ToyActor(torch.nn.Module):
    def __init__(self, input_dim=57):
        super().__init__()
        self.mlp = torch.nn.Linear(input_dim, 16)
        self.log_std = torch.nn.Parameter(torch.zeros(16))

    def forward(self, observations):
        return self.mlp(observations["policy"])


def make_hook(actor, critic, reference_observations, reference_actions, coefficient):
    algorithm = BehaviorRetentionPPO.__new__(BehaviorRetentionPPO)
    algorithm.actor = actor
    algorithm.critic = critic
    algorithm.optimizer = torch.optim.SGD((*actor.parameters(), *critic.parameters()), lr=0.05)
    algorithm.device = "cpu"
    algorithm.max_grad_norm = 0.7
    algorithm.retention_coef = coefficient
    algorithm.retention_batch_size = len(reference_observations)
    algorithm.retention_observations = reference_observations
    algorithm.retention_actions = reference_actions.detach()
    algorithm.retention_cursor = 0
    algorithm._retention_metrics = []
    algorithm._ppo_grads = {}
    algorithm._capture_ppo_grads = False
    algorithm._actor_parameters = tuple(actor.parameters())
    algorithm._mlp_parameters = tuple(actor.mlp.parameters())
    algorithm._step_parameters_before = None
    algorithm._gradient_handles = []
    algorithm._optimizer_handles = []
    if coefficient > 0:
        algorithm._install_retention_hooks()
    return algorithm


def observations(tensor):
    return TensorDict({"policy": tensor}, batch_size=[len(tensor)])


def ppo_loss(actor, critic, inputs, actor_target, critic_target):
    return (
        torch.nn.functional.mse_loss(actor(observations(inputs)), actor_target)
        + torch.nn.functional.mse_loss(critic(inputs), critic_target)
        + 0.01 * actor.log_std.square().mean()
    )


def main(input_dim=57):
    torch.manual_seed(7)
    actor = ToyActor(input_dim)
    critic = torch.nn.Linear(input_dim, 1)
    explicit_actor = copy.deepcopy(actor)
    explicit_critic = copy.deepcopy(critic)
    reference_observations = torch.randn(8, input_dim)
    reference_actions = torch.randn(8, 16)
    inputs = torch.randn(6, input_dim)
    actor_target = torch.randn(6, 16)
    critic_target = torch.randn(6, 1)
    coefficient = 1.0
    hooked = make_hook(actor, critic, reference_observations, reference_actions, coefficient)
    explicit_optimizer = torch.optim.SGD(
        (*explicit_actor.parameters(), *explicit_critic.parameters()), lr=0.05
    )

    rng_before = torch.random.get_rng_state().clone()
    hooked._next_reference_batch()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    hooked.retention_cursor = 0

    for _ in range(2):
        hooked.optimizer.zero_grad()
        ppo_loss(actor, critic, inputs, actor_target, critic_target).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), hooked.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), hooked.max_grad_norm)
        hooked.optimizer.step()
        assert not hooked._ppo_grads

        explicit_optimizer.zero_grad()
        loss = ppo_loss(explicit_actor, explicit_critic, inputs, actor_target, critic_target)
        prediction = explicit_actor(observations(reference_observations))
        retention = 0.5 * (
            torch.nn.functional.mse_loss(prediction[:, :12], reference_actions[:, :12])
            + torch.nn.functional.mse_loss(prediction[:, 12:], reference_actions[:, 12:])
        )
        (loss + coefficient * retention).backward()
        torch.nn.utils.clip_grad_norm_(explicit_actor.parameters(), hooked.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(explicit_critic.parameters(), hooked.max_grad_norm)
        explicit_optimizer.step()

        for actual, expected in zip(actor.parameters(), explicit_actor.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=1.0e-7, rtol=1.0e-6)
        for actual, expected in zip(critic.parameters(), explicit_critic.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=1.0e-7, rtol=1.0e-6)

    assert all(row["bc_scaled_grad_norm"] > 0 for row in hooked._retention_metrics)
    assert not reference_actions.requires_grad
    prediction = actor(observations(reference_observations))
    bc = torch.nn.functional.mse_loss(prediction, reference_actions)
    assert torch.autograd.grad(bc, actor.log_std, allow_unused=True)[0] is None

    zero_actor = ToyActor(input_dim)
    zero_critic = torch.nn.Linear(input_dim, 1)
    plain_actor = copy.deepcopy(zero_actor)
    plain_critic = copy.deepcopy(zero_critic)
    zero = make_hook(zero_actor, zero_critic, reference_observations, reference_actions, 0.0)
    plain_optimizer = torch.optim.SGD((*plain_actor.parameters(), *plain_critic.parameters()), lr=0.05)
    assert not zero._optimizer_handles and not zero._gradient_handles
    for _ in range(2):
        for current_actor, current_critic, optimizer in (
            (zero_actor, zero_critic, zero.optimizer),
            (plain_actor, plain_critic, plain_optimizer),
        ):
            optimizer.zero_grad()
            ppo_loss(current_actor, current_critic, inputs, actor_target, critic_target).backward()
            torch.nn.utils.clip_grad_norm_(current_actor.parameters(), 0.7)
            torch.nn.utils.clip_grad_norm_(current_critic.parameters(), 0.7)
            optimizer.step()
    for actual, expected in zip(zero_actor.parameters(), plain_actor.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual, expected in zip(zero_critic.parameters(), plain_critic.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print(f"Behavior-retention {input_dim}D hook check passed (joint actor gradient, two steps, coefficient zero).")


if __name__ == "__main__":
    main()
    main(174)
