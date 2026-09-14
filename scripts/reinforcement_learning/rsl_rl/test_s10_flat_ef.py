"""CPU check for continuous costs, complete windows, E/F isolation and changed evaluation states."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from s10_flat_acceptance import acceptance_cases, perturb_initial_state


def main():
    class Parent:
        def __init__(self,cfg,env):
            self.device="cpu";self.num_envs=256;self._env=env;self.robot=env.scene["robot"]
            self.vel_command_b=torch.zeros(256,3)
            self.is_standing_env=torch.zeros(256,dtype=torch.bool)
            self.is_heading_env=self.is_standing_env.clone()
    source=Path(__file__).with_name("s10_flat_ef.py")
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    ns=dict(torch=torch,UniformThresholdVelocityCommand=Parent,acceptance_cases=acceptance_cases,
            RewardTermCfg=lambda **kw:NS(**kw))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),"exec"),ns)
    x=torch.tensor([0.,.5,1.,2.5,10.],requires_grad=True)
    costs=ns['huber'](x);costs.sum().backward()
    assert torch.all(costs[1:]>costs[:-1]) and x.grad[-1]==1 and x.grad[-2]==1
    torch.testing.assert_close(ns['command_phase'](torch.tensor([149,150,649,650,749,750,1000])),torch.tensor([0,1,1,2,2,3,3]))
    data=NS(projected_gravity_b=torch.tensor([[0.,0.,-1.]]).repeat(256,1))
    env=NS(scene={"robot":NS(data=data),"contact_forces":NS(body_names=['base','fl_wheel'],
        data=NS(net_forces_w_history=torch.zeros(256,8,2,3)))},episode_length_buf=torch.zeros(256,dtype=torch.long))
    command=ns['CompleteFlatCommands'](None,env); ids=torch.arange(256)
    command._resample_command(ids)
    env.command_manager=NS(get_term=lambda _:command)
    assert set(command.case_id.tolist())==set(range(30))
    for step in [149,150,399,400,649,650,749,750,999]:
        env.episode_length_buf=command.offset_steps+step
        command._update_command()
        assert not command.completed.any()
        if 650<=step: assert not command.vel_command_b.any()
        if step==150: torch.testing.assert_close(command.vel_command_b,command.first[command.case_id])
        if step==400: torch.testing.assert_close(command.vel_command_b,command.second[command.case_id])
    env.episode_length_buf=command.offset_steps+1000
    command._update_command();command._update_command()
    assert command.completed.sum()==256 and command.completed_safe.sum()==256
    assert not ns['complete_episode_timeout'](env).any()
    env.episode_length_buf+=2
    assert ns['complete_episode_timeout'](env).all()
    command._resample_command(ids);env.episode_length_buf=command.offset_steps+500
    command._update_command();command._resample_command(ids)
    assert command.completed.sum()==256  # A reset before hold completion is never counted.
    extended=ns['CompleteFlatCommands'](NS(motion_seconds=30.),env)
    extended._resample_command(ids);env.command_manager=NS(get_term=lambda _:extended)
    assert extended.switch_step==900 and extended.motion_end==1650 and extended.complete_step==2000
    for step in (149,150,899,900,1649,1650,1749,1750,1999,2000):
        env.episode_length_buf=extended.offset_steps+step;extended._update_command()
        if step in (150,899): torch.testing.assert_close(extended.vel_command_b,extended.first[extended.case_id])
        if step in (900,1649): torch.testing.assert_close(extended.vel_command_b,extended.second[extended.case_id])
        if step>=1650: assert not extended.vel_command_b.any()
        assert int(extended.brake_completed.sum())==(256 if step>=1750 else 0)
        assert int(extended.completed.sum())==(256 if step>=2000 else 0)
        extended.record_samples()
    extended._update_command()
    assert extended.completed.sum()==256 and extended.completed_safe.sum()==256
    assert extended.total_samples==2560
    assert extended.motion_samples.sum()==4*(extended.first[extended.case_id].abs().sum(-1)>0).sum()
    assert not ns['complete_episode_timeout'](env).any()
    env.episode_length_buf+=2;assert ns['complete_episode_timeout'](env).all()
    cfg=NS(sim=NS(dt=.0025),decimation=8,observations=NS(policy=NS(enable_corruption=True)),
        scene=NS(robot=NS(actuators={'wheel':NS(min_delay=0,max_delay=2)}),contact_forces=NS(history_length=3)),
        events=NS(randomize_reset_base=NS(params={}),randomize_reset_joints=NS(params={})),
        commands=NS(base_velocity=NS()),terminations=NS(time_out=NS()),
        rewards=NS(track_lin_vel_xy_exp=NS(),track_ang_vel_z_exp=NS(),hipx_joint_pos_penalty=NS(params={'stand_still_scale':5.},weight=-3)))
    e,f=copy.deepcopy(cfg),copy.deepcopy(cfg)
    ns['configure_ef'](e,'E');ns['configure_ef'](f,'F')
    assert e.rewards.hipx_joint_pos_penalty.params['stand_still_scale']==5
    assert f.rewards.hipx_joint_pos_penalty.params['stand_still_scale']==1
    f.rewards.hipx_joint_pos_penalty.params['stand_still_scale']=5
    assert e==f
    longer=copy.deepcopy(cfg);ns['configure_ef'](longer,'E',30.)
    assert longer.episode_length_s==56.04
    longer.episode_length_s=e.episode_length_s;longer.commands.base_velocity.motion_seconds=10.
    assert longer==e
    perturb_initial_state(cfg)
    assert cfg.events.randomize_reset_base.params['velocity_range']['x']==(-.03,.03)
    assert cfg.events.randomize_reset_joints.params['position_range']==(.98,1.02)
    print('S10_FLAT_EF_CPU_CHECK_OK')


if __name__=='__main__':
    main()
