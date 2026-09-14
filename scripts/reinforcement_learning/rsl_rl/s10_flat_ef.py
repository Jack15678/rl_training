"""Nominal E/F flat training: continuous costs, complete command episodes, and PPO telemetry."""
import json
from pathlib import Path
import torch
from isaaclab.managers import RewardTermCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand
from s10_flat_acceptance import acceptance_cases


def huber(error):
    value = error.abs()
    return torch.where(value < 1, .5*value.square(), value-.5)


def axis_tracking_cost(env, axes, command_name="base_velocity"):
    command = env.command_manager.get_command(command_name)
    data = env.scene["robot"].data
    velocity = torch.cat((data.root_lin_vel_b[:,:2],data.root_ang_vel_b[:,2:3]),-1)
    scale = (.4*command[:,axes].abs()).clamp_min(.1)
    return huber((velocity[:,axes]-command[:,axes])/scale).sum(-1)


def stop_body_cost(env):
    data = env.scene["robot"].data
    zero = env.command_manager.get_command("base_velocity").abs().amax(-1) <= 1e-6
    return zero*(data.root_lin_vel_b[:,:2].norm(dim=-1)+data.root_ang_vel_b[:,2].abs())/.02


def stop_wheel_cost(env):
    robot = env.scene["robot"]
    if not hasattr(env, "_flat_ef_wheels"):
        env._flat_ef_wheels = robot.find_joints(env.cfg.wheel_joint_names, preserve_order=True)[0]
    zero = env.command_manager.get_command("base_velocity").abs().amax(-1) <= 1e-6
    return zero*robot.data.joint_vel[:,env._flat_ef_wheels].abs().mean(-1)


def command_phase(step, motion_steps=500):
    """Relative 50 Hz steps; the default exactly preserves the original E/F phases."""
    return torch.where(step < 150, 0, torch.where(step < 150+motion_steps, 1,
        torch.where(step < 250+motion_steps, 2, 3)))


class CompleteFlatCommands(UniformThresholdVelocityCommand):
    """Stagger full episodes by zero padding; never randomize elapsed episode time."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motion_steps = round(getattr(cfg, "motion_seconds", 10.)/.02)
        self.motion_end = 150+self.motion_steps
        self.switch_step = 150+self.motion_steps//2
        self.complete_step = 500+self.motion_steps
        self.cases = acceptance_cases()
        self.first = torch.tensor([c["first"] for c in self.cases], device=self.device)
        self.second = torch.tensor([c["second"] or c["first"] for c in self.cases], device=self.device)
        # Initial official deficits: double the four low-speed lateral/yaw cases; retain every case.
        extra = [i for i,c in enumerate(self.cases) if c["name"] in ("vy_-0.25","vy_+0.25","yaw_-0.25","yaw_+0.25")]
        self.bank = torch.tensor(list(range(len(self.cases)))+extra, device=self.device)
        ids = torch.arange(self.num_envs, device=self.device)
        self.offset_steps = ((ids//len(self.bank))%5)*200
        self.episode_number = torch.full_like(ids, -1)
        self.case_id = torch.zeros_like(ids)
        self.phase_id = torch.zeros_like(ids)
        self.counted = torch.zeros_like(ids, dtype=torch.bool)
        self.unsafe = torch.zeros_like(self.counted)
        self.started = torch.zeros(len(self.cases), dtype=torch.long, device=self.device)
        self.completed = torch.zeros_like(self.started)
        self.completed_safe = torch.zeros_like(self.started)
        self.braked = torch.zeros_like(self.counted)
        self.brake_completed = torch.zeros_like(self.started)
        self.brake_safe = torch.zeros_like(self.started)
        self.motion_samples = torch.zeros(len(self.cases),2,dtype=torch.long,device=self.device)
        self.total_samples = 0
        self.non_wheels = [i for i,name in enumerate(env.scene["contact_forces"].body_names) if "wheel" not in name]

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device)
        self.episode_number[ids] += 1
        self.case_id[ids] = self.bank[(ids+self.episode_number[ids]*7)%len(self.bank)]
        self.started.add_(torch.bincount(self.case_id[ids],minlength=len(self.cases)))
        self.counted[ids] = False
        self.braked[ids] = False
        self.unsafe[ids] = False
        self.phase_id[ids] = 0
        self.vel_command_b[ids] = 0
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False

    def _update_command(self):
        step = self._env.episode_length_buf-self.offset_steps
        self.phase_id.copy_(command_phase(step,self.motion_steps))
        self.vel_command_b.zero_()
        before_switch = (step >= 150)&(step < self.switch_step)
        after_switch = (step >= self.switch_step)&(step < self.motion_end)
        self.vel_command_b[before_switch] = self.first[self.case_id[before_switch]]
        self.vel_command_b[after_switch] = self.second[self.case_id[after_switch]]
        contact = self._env.scene["contact_forces"].data.net_forces_w_history[:,:,self.non_wheels].norm(dim=-1).amax((1,2))
        self.unsafe |= (contact > 1) | (-self.robot.data.projected_gravity_b[:,2] < .5)
        brake_done = (step >= self.motion_end+100)&~self.braked
        self.brake_completed.add_(torch.bincount(self.case_id[brake_done],minlength=len(self.cases)))
        self.brake_safe.add_(torch.bincount(self.case_id[brake_done&~self.unsafe],minlength=len(self.cases)))
        self.braked |= brake_done
        done = (step >= self.complete_step)&~self.counted
        self.completed.add_(torch.bincount(self.case_id[done],minlength=len(self.cases)))
        self.completed_safe.add_(torch.bincount(self.case_id[done&~self.unsafe],minlength=len(self.cases)))
        self.counted |= done

    def record_samples(self):
        """Count commands actually supplied to PPO steps, excluding zero-command static cases."""
        step = self._env.episode_length_buf-self.offset_steps
        active = self.vel_command_b.abs().amax(-1)>1e-6
        half = (step >= self.switch_step).long()
        self.motion_samples.add_(torch.bincount((self.case_id*2+half)[active],
            minlength=len(self.cases)*2).reshape(-1,2))
        self.total_samples += self.num_envs

    def coverage(self):
        return dict(cases=[c["name"] for c in self.cases], started=self.started.tolist(),
            completed=self.completed.tolist(), completed_without_nonwheel_contact_or_fall=self.completed_safe.tolist(),
            brake_completed=self.brake_completed.tolist(),brake_completed_safe=self.brake_safe.tolist(),
            motion_seconds=self.motion_steps*.02,total_samples=self.total_samples,
            actual_nonzero_samples=int(self.motion_samples.sum()),
            actual_nonzero_fraction=float(self.motion_samples.sum())/max(1,self.total_samples),
            motion_samples_first_second=self.motion_samples.tolist(),
            motion_seconds_first_second=(self.motion_samples*.02).tolist(),
            offset_seconds=(self.offset_steps*.02).tolist(),
            definition=f"Actual uninterrupted 3s settle +{self.motion_steps*.02:g}s motion/switch +2s brake +5s hold; completion is not stop-performance success.")


def complete_episode_timeout(env):
    command = env.command_manager.get_term("base_velocity")
    return env.episode_length_buf >= command.offset_steps+command.complete_step+2


def configure_ef(cfg, variant, motion_seconds=10.):
    if variant not in ("E", "F"):
        raise ValueError("E/F only")
    assert cfg.sim.dt == .0025 and cfg.decimation == 8
    if motion_seconds not in (10.,30.):
        raise ValueError("Frozen motion-duration comparison supports 10 or 30 seconds")
    cfg.observations.policy.enable_corruption = False
    for actuator in cfg.scene.robot.actuators.values():
        actuator.min_delay = actuator.max_delay = 0
    cfg.events.randomize_reset_base.params = {
        name:{axis:(0.,0.) for axis in ("x","y","z","roll","pitch","yaw")}
        for name in ("pose_range","velocity_range")}
    cfg.episode_length_s = 26.04+motion_seconds
    cfg.terminations.time_out.func = complete_episode_timeout
    cfg.commands.base_velocity.class_type = CompleteFlatCommands
    cfg.commands.base_velocity.motion_seconds = motion_seconds
    cfg.commands.base_velocity.resampling_time_range = (1000.,1000.)
    cfg.commands.base_velocity.heading_command = False
    cfg.scene.contact_forces.history_length = 8
    for name, axes, weight in (("track_lin_vel_xy_exp",[0,1],-5.),("track_ang_vel_z_exp",[2],-2.)):
        term = getattr(cfg.rewards,name)
        term.func, term.params, term.weight = axis_tracking_cost, {"axes":axes}, weight
    cfg.rewards.zero_velocity_cost = RewardTermCfg(func=stop_body_cost,weight=-1.)
    cfg.rewards.zero_wheel_velocity_cost = RewardTermCfg(func=stop_wheel_cost,weight=-.2)
    cfg.rewards.hipx_joint_pos_penalty.params["stand_still_scale"] = 5. if variant == "E" else 1.


def verify_continuation(source, restored, output):
    original = torch.load(source,map_location="cpu",weights_only=True)
    def equal(a,b):
        if isinstance(a,torch.Tensor): assert torch.equal(a.cpu(),b.cpu())
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a: equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b): equal(x,y)
        else: assert a==b
    for key in ("actor_state_dict","critic_state_dict","optimizer_state_dict"):
        equal(original[key],restored[key])
    assert restored["iter"]==original["iter"]+1
    Path(output).write_text(json.dumps(dict(actor_critic_optimizer_exploration_exact=True,
        source_iteration=original["iter"],next_iteration=restored["iter"],
        simulation_state_restored=False),indent=2))


def install_telemetry(runner, env, log_dir):
    """Read native PPO buffers; no extra optimizer step, sampled action, or critic warmup."""
    log_dir = Path(log_dir)
    alg, command = runner.alg, env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"].data
    torch.save(dict(root=robot.root_state_w.cpu(),q=robot.joint_pos.cpu(),dq=robot.joint_vel.cpu(),
        episode_length=env.episode_length_buf.cpu()),log_dir/"fresh_simulation_state.pt")
    names = list(env.reward_manager.active_terms)
    sums = torch.zeros(len(command.cases)*4,len(names),device=env.device)
    counts = torch.zeros(len(command.cases)*4,device=env.device)
    original_act, original_process, original_update, original_save = alg.act, alg.process_env_step, alg.update, runner.save
    slots = None
    phases = []
    updates = runner.current_learning_iteration

    def act(obs):
        nonlocal slots
        command.record_samples()
        slots = (command.case_id*4+command.phase_id).clone()
        phases.append(command.phase_id.clone())
        return original_act(obs)

    def process(*args, **kwargs):
        result = original_process(*args, **kwargs)
        sums.index_add_(0,slots,env.reward_manager._step_reward)
        counts.index_add_(0,slots,torch.ones(env.num_envs,device=env.device))
        return result

    def update():
        nonlocal updates
        st = alg.storage
        with torch.no_grad():
            raw_adv = (st.returns-st.values).flatten()
            normalized = st.advantages.flatten()
            returns = st.returns.flatten().clone()
            observations = st.observations.flatten(0,1)
            before_values = st.values.flatten().clone()
            sample = observations[::max(1,len(observations)//256)].clone()
            before_actions = alg.actor(sample).clone()
            std_before = alg.actor.distribution.log_std_param.exp().clone()
            parameters = torch.cat([p.detach().flatten() for p in alg.actor.parameters()]).clone()
            phase = torch.stack(phases).flatten()
            stats = dict(completed_updates=updates+1,raw_adv_mean=float(raw_adv.mean()),raw_adv_std=float(raw_adv.std()),
                raw_adv_p05=float(torch.quantile(raw_adv,.05)),raw_adv_p95=float(torch.quantile(raw_adv,.95)),
                negative_adv_fraction=float((raw_adv<0).float().mean()),normalized_adv_mean=float(normalized.mean()),
                normalized_adv_std=float(normalized.std()),returns_mean=float(returns.mean()),returns_std=float(returns.std()),
                critic_rmse_before=float((returns-before_values).square().mean().sqrt()),
                explained_variance_before=float(1-(returns-before_values).var()/returns.var().clamp_min(1e-8)),
                raw_adv_by_phase=[float(raw_adv[phase==i].mean()) if (phase==i).any() else None for i in range(4)])
        losses = original_update()
        with torch.no_grad():
            after_values = alg.critic(observations).flatten()
            after_actions = alg.actor(sample)
            std_after = alg.actor.distribution.log_std_param.exp()
            kl = torch.log(std_after/std_before)+(std_before.square()+(before_actions-after_actions).square())/(2*std_after.square())-.5
            stats.update(critic_rmse_after=float((returns-after_values).square().mean().sqrt()),
                explained_variance_after=float(1-(returns-after_values).var()/returns.var().clamp_min(1e-8)),
                actor_parameter_update_l2=float((torch.cat([p.detach().flatten() for p in alg.actor.parameters()])-parameters).norm()),
                mean_action_change_rms=float((after_actions-before_actions).square().mean().sqrt()),
                policy_kl_mean=float(kl.sum(-1).mean()),std_min=float(std_after.min()),std_max=float(std_after.max()),losses=losses)
        with (log_dir/"ppo_telemetry.jsonl").open("a") as f:
            f.write(json.dumps(stats,allow_nan=False)+"\n")
        phases.clear()
        updates += 1
        return losses

    def save(path, *args, **kwargs):
        result = original_save(path,*args,**kwargs)
        p = Path(path)
        p.with_suffix(".coverage.json").write_text(json.dumps(command.coverage(),indent=2))
        p.with_suffix(".rewards.json").write_text(json.dumps(dict(cases=[c["name"] for c in command.cases],
            phases=["initial","motion","brake","hold"],terms=names,
            samples=counts.reshape(-1,4).tolist(),
            weighted_rate=(sums/counts[:,None].clamp_min(1)).reshape(len(command.cases),4,-1).tolist()),indent=2))
        return result

    alg.act, alg.process_env_step, alg.update, runner.save = act, process, update, save
