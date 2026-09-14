"""Post-optimizer rollout KL guard; leaves the native PPO optimization unchanged."""
import json
from pathlib import Path
import torch
from s10_flat_m20_telemetry import command_groups, COMMAND_GROUPS


class BranchStop(Exception):
    """The authorized update boundary was reached; this branch must not continue."""


def gaussian_kl(old_mean, old_std, new_mean, new_std):
    return (torch.log(new_std / old_std) +
            (old_std.square() + (old_mean-new_mean).square()) / (2*new_std.square()) - .5).sum(-1)


def threshold_reasons(kl_mean, groups):
    reasons = ["rollout_mean_KL>0.1"] if kl_mean > .1 else []
    reasons += [name+":mean_KL>0.2" for name,g in groups.items()
                if g['count'] >= 256 and g['mean'] > .2]
    return reasons


def install(runner, env, log_dir):
    alg = runner.alg
    assert alg.schedule == "fixed" and alg.learning_rate == 3e-5
    assert not alg.actor.is_recurrent
    original_update = alg.update
    completed = runner.current_learning_iteration
    directory = Path(log_dir)

    def save_state(reason, storage, completed_updates):
        state = alg.save()
        state.update(iter=completed_updates-1, infos={'round3_stop_reason': reason})
        checkpoint = directory / f'model_{completed_updates-1}.pt'
        torch.save(state, checkpoint)
        # Storage.clear only resets its cursor. Preserve the actual triggering rollout.
        torch.save(dict(observations=storage.observations.cpu(), actions=storage.actions.cpu(),
            old_distribution_params=tuple(x.cpu() for x in storage.distribution_params),
            rewards=storage.rewards.cpu(), dones=storage.dones.cpu(), returns=storage.returns.cpu(),
            values=storage.values.cpu(), advantages=storage.advantages.cpu()), directory/'stop_rollout.pt')
        return checkpoint.name

    def update():
        nonlocal completed
        storage = alg.storage
        failure = None
        try:
            result = original_update()
        except AssertionError as error:
            if str(error) != 'Nonfinite PPO parameters':
                raise
            failure = str(error)  # Native PPO completed; the telemetry finite check caught it.
            result = None
        completed += 1
        reasons = [failure] if failure else []
        summary = dict(completed_updates=completed, new_transitions=completed*env.num_envs*runner.cfg['num_steps_per_env'],
            definition='KL(old rollout distribution || policy AFTER all optimizer steps), sum over 16 actions',
            learning_rate=alg.learning_rate, native_adaptive_minibatch_KL_applicable=False)
        if not failure:
            with torch.inference_mode():
                observation = storage.observations.flatten(0,1)
                old_mean, old_std = (x.flatten(0,1) for x in storage.distribution_params)
                new_std = alg.actor.distribution.log_std_param.exp()
                values, shifts = [], []
                for start in range(0, len(old_mean), 8192):
                    new_mean = alg.actor(observation[start:start+8192])  # Deterministic; no RNG draw.
                    values.append(gaussian_kl(old_mean[start:start+8192], old_std[start:start+8192], new_mean, new_std))
                    shifts.append(new_mean-old_mean[start:start+8192])
                kl, shift = torch.cat(values), torch.cat(shifts)
                finite = bool(torch.isfinite(kl).all() and torch.isfinite(shift).all() and torch.isfinite(new_std).all())
                if finite:
                    groups = command_groups(observation['policy'][:,6:9])
                    by_group = {}
                    for index,name in enumerate(COMMAND_GROUPS):
                        sample = kl[groups == index]
                        by_group[name] = dict(count=len(sample), mean=float(sample.mean()) if len(sample) else None)
                    summary.update(mean=float(kl.mean()), quantiles=dict(zip(['p50','p90','p95','p99','max'],
                        torch.quantile(kl, kl.new_tensor([.5,.9,.95,.99,1.])).tolist())), groups=by_group,
                        action_mean_delta_signed_mean_by_joint=shift.mean(0).tolist(),
                        action_mean_delta_rms_by_joint=shift.square().mean(0).sqrt().tolist(),
                        action_mean_delta_max_abs=float(shift.abs().max()), std=new_std.tolist(),
                        std_delta=(new_std-old_std[0]).tolist(), finite=True)
                    reasons += threshold_reasons(summary['mean'], by_group)
                else:
                    reasons.append('nonfinite_post_update_distribution')
                    summary.update(finite=False)
        summary['stop_reasons'] = reasons
        if reasons:
            summary['checkpoint'] = save_state(reasons, storage, completed)
            (directory/'branch_stop.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        with (directory/'post_update_kl.jsonl').open('a') as stream:
            stream.write(json.dumps(summary,allow_nan=False)+'\n')
        if reasons:
            print('ROUND3_BRANCH_STOP',json.dumps(summary),flush=True)
            raise BranchStop()
        return result

    alg.update = update
