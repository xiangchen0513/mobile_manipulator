"""独立、极低速 base 固定合并 collider–leg 首次 contact 验证。"""
import numpy as np
import torch

from mobile_manipulator.scene.collision_geometry import UrdfBodyPoses,pose_matrix,clearance


def run_probe(demo,app,shapes,observer,original_step):
    from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT
    from mobile_manipulator.sensors.wrist_camera_demo import move_camera_arm
    from mobile_manipulator.config.camera_demo_cfg import REAL_INTRINSICS_OBSERVATION_JOINT5_DEG
    fk=UrdfBodyPoses(MOBILE_MANIPULATOR_ROOT/'generated/mobile_manipulator_v02_isaac.urdf')
    saved_guard=demo.safety_guard;saved_speed=demo.keyboard.linear_speed
    rows=[]
    try:
        for trial in range(2):
            if trial:
                demo.reset()
                while demo.settle_steps:original_step()
                for _ in range(60):original_step()
            observation=demo.arm_home[0].cpu().numpy().copy()
            observation[4]=np.deg2rad(REAL_INTRINSICS_OBSERVATION_JOINT5_DEG)
            move_camera_arm(demo,app,observation.tolist(),'probe_observation_at_spawn')
            observer.clear()
            q=dict(zip(demo.robot.joint_names,demo.robot.data.joint_pos[0].cpu().numpy().tolist()))
            index=demo.robot.body_names.index('base_footprint')
            root_state=demo.robot.data.body_state_w[0,index,:7].cpu().numpy()
            yaw_quat=[1.,0.,0.,0.]
            # 抬高 wrist，对齐前腿；先证明整个机器人与桌子无穿透。
            contact_x=None
            for x in np.arange(.5,.85,.001):
                bodies=fk.evaluate(pose_matrix([x,.34,root_state[2]],yaw_quat),q)
                if clearance(shapes,bodies,groups=('base',))['clearance_lower_bound_m']<=0:
                    contact_x=float(x);break
            assert contact_x is not None
            x=contact_x-.035
            bodies=fk.evaluate(pose_matrix([x,.34,root_state[2]],yaw_quat),q)
            initial=clearance(shapes,bodies)
            assert initial['clearance_lower_bound_m']>.025,initial
            # 一次性诊断 setup，不移动 target，不添加 probe/fake collider。
            pose=torch.tensor([[x,.34,root_state[2],*yaw_quat]],dtype=torch.float32,device=demo.robot.device)
            demo.robot.write_root_pose_to_sim(pose)
            demo.robot.write_root_velocity_to_sim(torch.zeros((1,6),device=demo.robot.device))
            demo.robot.reset();demo.robot.update(demo.sim.cfg.dt)
            demo.keyboard.clear()
            demo.safety_guard=None  # 仅本 bounded probe；结束立即恢复旧 guard。
            for _ in range(12):original_step()
            assert not observer.latched,'Unexpected unsafe contact during nonpenetrating setup'
            start=demo.snapshot()['position']
            demo.keyboard.linear_speed=.005
            demo.keyboard.direction=(1,0,0)
            detected=False;steps=0;max_speed=0.
            for steps in range(1,1001):
                assert app.is_running() and demo.sim.is_playing()
                original_step()
                state=demo.snapshot()
                max_speed=max(max_speed,float(np.linalg.norm(state['velocity'][:2])))
                assert np.isfinite(demo.robot.data.joint_pos.cpu().numpy()).all()
                if observer.latched:
                    detected=True
                    # contact 回调已完成；在下一 physics step 前立即清零。
                    demo.keyboard.clear();demo.controller.apply([0.,0.,0.])
                    break
                assert state['position'][0]-start[0]<.037,'Bounded probe exceeded maximum displacement'
            demo.keyboard.clear();demo.controller.apply([0.,0.,0.])
            event=observer.snapshot()
            assert detected and event['base_table'],event
            assert set(observer.latched)=={'base_table'},event
            contact_pose=demo.snapshot()['position']
            # 后续只发零命令，检查 0.2 s 内无 NaN/大幅 roll/pitch；不持续压入。
            for _ in range(24):original_step()
            final=demo.snapshot()
            assert max_speed<.02,max_speed
            assert np.max(np.abs(np.rad2deg(final['rpy'][:2])))<2.,final
            rows.append(dict(pass_test=True,trial=trial+1,setup_one_time_root_placement=True,
                initial_geometry=initial,command_body_m_s=[.005,0,0],start_position=start,
                first_contact_position=contact_pose,steps_to_first_contact=steps,
                max_planar_speed_m_s=max_speed,zero_command_before_next_step=True,
                zero_command_followup_steps=24,final_state=final,contacts=event))
    finally:
        demo.keyboard.clear();demo.controller.apply([0.,0.,0.])
        demo.safety_guard=saved_guard;demo.keyboard.linear_speed=saved_speed
    return dict(pass_test=len(rows)==2,trials=rows,
                old_guard_bypassed_only_for_bounded_probe=True,old_guard_restored=True,
                hard_contact_response='DEFERRED; no sustained root velocity against a static object')
