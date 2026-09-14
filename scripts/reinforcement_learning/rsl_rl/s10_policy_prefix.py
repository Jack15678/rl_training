"""Shared, continuously simulated base-gait prefixes; no teacher loss."""
import copy
import json
import numpy as np
import torch
from onnx_actor_warmstart import warmstart_actor_mlp
from s10_stairs_reference import student_storage_view


def install_training_prefix(runner, base, output, actor_onnx, handoff_mask=None):
    """Execute official prefixes; exclude every prefix transition from native PPO minibatches."""
    alg=runner.alg;storage=alg.storage
    assert not alg.actor.is_recurrent and not alg.critic.is_recurrent
    assert not alg.rnd and not alg.symmetry
    official=copy.deepcopy(alg.actor.mlp).eval()
    warmstart_actor_mlp(actor_onnx,official)
    original_act,original_process,original_batches,original_update=alg.act,alg.process_env_step,storage.mini_batch_generator,alg.update
    valid=torch.zeros(storage.num_transitions_per_env,base.num_envs,dtype=torch.bool,device=base.device)
    prefix=None;executed=None;last_student=None;last_done=None;discard=None;handoff=None
    total_prefix=total_student=switches=updates=total_handoff=0
    weighted_sums=torch.zeros(len(base.reward_manager.active_terms),device=base.device)
    trace=[];step_number=0;batch_samples=0
    robot=base.scene['robot']
    moving_ids=(base.stairs_warmup_steps>0).nonzero().flatten()[:4]
    static_ids=(base.stairs_warmup_steps==0).nonzero().flatten()[:4]
    selected=torch.cat((moving_ids,static_ids))
    moving_trace_started=bool(len(moving_ids)); moving_trace=[]; moving_trace_left=0

    def act(obs):
        nonlocal prefix,executed,step_number,switches,last_student,moving_trace_started,moving_trace_left,selected,discard,handoff
        prefix=base.episode_length_buf<base.stairs_warmup_steps
        handoff=torch.zeros_like(prefix) if handoff_mask is None else handoff_mask()
        discard=prefix|handoff
        if last_student is not None:
            assert not (last_student & prefix & ~last_done).any(), 'Student-to-prefix transition without terminal boundary'
        switched=(base.stairs_warmup_steps>0)&(base.episode_length_buf==base.stairs_warmup_steps)
        switches+=int(switched.sum())
        torch.testing.assert_close(obs['policy'][:,41:57],base.action_manager.action)
        valid[storage.step]=~discard
        action=original_act(obs)
        executed=torch.where(discard[:,None],official(obs['policy']),action)
        if not moving_trace_started and prefix.any():
            selected=torch.cat((prefix.nonzero().flatten()[:4],(~prefix).nonzero().flatten()[:4]))
            moving_trace_started=True; moving_trace_left=65
        # Scratch rows carry real executed actions. Their student log-probability is unused.
        alg.transition.actions=executed.detach()
        if step_number<65 or moving_trace_left:
            values=dict(step=step_number,env_ids=selected,episode_step=base.episode_length_buf[selected],
                warmup_steps=base.stairs_warmup_steps[selected],student=~prefix[selected],
                root=robot.data.root_state_w[selected],q=robot.data.joint_pos[selected],dq=robot.data.joint_vel[selected],
                obs=obs['policy'][selected],action=executed[selected],position_target=robot.data.joint_pos_target[selected],
                velocity_target=robot.data.joint_vel_target[selected],applied_torque=robot.data.applied_torque[selected])
            row={k:v.detach().cpu().numpy().copy() if isinstance(v,torch.Tensor) else v for k,v in values.items()}
            if step_number<65: trace.append(row)
            if moving_trace_left:
                moving_trace.append(row); moving_trace_left-=1
        last_student=~prefix.clone();step_number+=1
        return executed

    def process(obs,rewards,dones,extras):
        nonlocal total_prefix,total_student,last_done,total_handoff
        total_prefix+=int(prefix.sum());total_student+=int((~discard).sum());total_handoff+=int(handoff.sum())
        torch.testing.assert_close(obs['policy'][~dones.bool(),41:57],executed[~dones.bool()].clamp(-100,100))
        weighted_sums.add_(base.reward_manager._step_reward[~discard].sum(0))
        # End the last student return at handoff, before the discarded base-policy row.
        # Otherwise its zero-reward GAE can leak back into the final student advantage.
        boundary = discard if handoff_mask is None else discard | handoff_mask()
        filtered=extras.copy()
        if 'time_outs' in filtered: filtered['time_outs']=filtered['time_outs']*(~boundary)
        original_process(obs,torch.where(discard,0.,rewards),dones.bool()|boundary,filtered)
        last_done=dones.bool().clone()

    def batches(num_mini_batches,num_epochs=8):
        nonlocal batch_samples
        view=student_storage_view(storage,valid,not alg.normalize_advantage_per_mini_batch)
        assert view.num_envs>=num_mini_batches
        # Use the installed RSL-RL generator and optimizer unchanged.
        for batch in original_batches.__func__(view,num_mini_batches,num_epochs):
            batch_samples+=len(batch.actions)
            yield batch

    def update():
        nonlocal updates,batch_samples
        batch_samples=0
        result=original_update();updates+=1
        expected=(int(valid.sum())//alg.num_mini_batches)*alg.num_mini_batches*alg.num_learning_epochs
        assert batch_samples==expected
        with (output/'prefix_ppo_audit.jsonl').open('a') as f:
            f.write(json.dumps(dict(new_updates=updates,prefix_physics_samples=total_prefix,student_samples=total_student,
                switches=switches,rollout_student_samples=int(valid.sum()),optimizer_samples=batch_samples,
                prefix_optimizer_samples=0,handoff_optimizer_samples=0,handoff_physics_samples=total_handoff,reward_terms=base.reward_manager.active_terms,
                student_mean_weighted_reward_rate=(weighted_sums/max(1,total_student)).tolist(),losses=result))+'\n')
        if trace and step_number>=65:
            np.savez_compressed(output/'prefix_switch_trace.npz',**{k:np.asarray([r[k] for r in trace]) for k in trace[0]})
            trace.clear()
        if moving_trace and not moving_trace_left:
            np.savez_compressed(output/'curriculum_moving_prefix_trace.npz',**{k:np.asarray([r[k] for r in moving_trace]) for k in moving_trace[0]})
            moving_trace.clear()
        return result

    alg.act,alg.process_env_step,storage.mini_batch_generator,alg.update=act,process,batches,update

    def external_reset_boundary():
        """Mark an explicit whole-environment reset in zero-PPO checks."""
        nonlocal last_student,last_done
        last_student=last_done=None
    return external_reset_boundary

