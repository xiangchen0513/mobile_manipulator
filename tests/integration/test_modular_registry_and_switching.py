"""模块化重构回归测试：模块目录、配置切换、严格报错、新旧路径兼容与在线/离线隔离。"""
from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.modules import (
    ModuleConfigError,
    ModuleDependencyError,
    UnsupportedCombinationError,
    get_category,
    get_option,
    list_categories,
    list_options,
    load_pipeline_config,
    render_catalog_markdown,
    run_configured_pipeline,
)

CONFIG_DIR = ROOT / 'launch/experiments/exp11_module_check/configs'
BASELINE_DIR = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'


class TestModularCatalogAndCLI(unittest.TestCase):
    def test_twelve_categories_unique_options_and_lightweight_import(self) -> None:
        code = (
            "import sys; "
            "from mobile_manipulator.modules import list_categories, list_options, render_catalog_markdown; "
            "cats = list_categories(); opts = list_options(); md = render_catalog_markdown(); "
            "assert len(cats) == 12; assert len(opts) >= 50; assert len(md) > 5000; "
            "bad = [m for m in ('torch','curobo','isaacsim','omni','matplotlib','open3d','trimesh') if m in sys.modules]; "
            "assert not bad, f'heavy modules imported: {bad}'"
        )
        proc = subprocess.run([sys.executable, '-B', '-c', code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_catalog_query_and_cli_commands(self) -> None:
        cats = list_categories()
        self.assertEqual([c.order for c in cats], list(range(1, 13)))
        self.assertEqual(get_category('grasp_generation').order, 4)
        self.assertEqual(get_option('offcenter_analytical').category_id, 'grasp_generation')
        with self.assertRaises(ModuleConfigError):
            get_category('no_such_category')
        with self.assertRaises(ModuleConfigError):
            get_option('no_such_option')

        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'mobile_manipulator.modules', 'categories', '--json'],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data), 12)


class TestCompatibilityAndFrozenInvariants(unittest.TestCase):
    def test_old_and_new_imports_preserve_identity(self) -> None:
        pairs = [
            ('mobile_manipulator.tasks.grasp_executor_6dof', 'GraspPose6D', 'mobile_manipulator.contracts.grasp_types', 'GraspPose6D'),
            ('mobile_manipulator.tasks.grasp_executor_6dof', 'FastConstrainedIK', 'mobile_manipulator.kinematics.dls_ik', 'FastConstrainedIK'),
            ('mobile_manipulator.tasks.grasp_executor_6dof', 'UsdCollisionValidator', 'mobile_manipulator.scene.usd_collision_validator', 'UsdCollisionValidator'),
            ('mobile_manipulator.tasks.grasp_executor_6dof', 'GraspPlanner6D', 'mobile_manipulator.planning.self_grasp_planner', 'GraspPlanner6D'),
            ('mobile_manipulator.control.arm_kinematics', 'UrdfArmChain', 'mobile_manipulator.kinematics.chain', 'UrdfArmChain'),
            ('mobile_manipulator.planning.curobo_batch_ik', 'BatchIK', 'mobile_manipulator.planning.curobo.batch_ik', 'BatchIK'),
            ('mobile_manipulator.planning.curobo_grasp_planner', 'CuRoboGraspPlanner', 'mobile_manipulator.planning.curobo.grasp_planner', 'CuRoboGraspPlanner'),
            ('mobile_manipulator.perception.grasp_interface', 'GripperFrameAdapter', 'mobile_manipulator.grasping.interface', 'GripperFrameAdapter'),
            ('mobile_manipulator.perception.offcenter_grasp_generator', 'OffCenterAnalyticalGraspGenerator', 'mobile_manipulator.grasping.generators.analytical', 'OffCenterAnalyticalGraspGenerator'),
            ('mobile_manipulator.perception.compound_geom_eval', 'evaluate_candidate_compound_geom', 'mobile_manipulator.evaluation.compound_geom_eval', 'evaluate_candidate_compound_geom'),
            ('mobile_manipulator.perception.grasp_diagnostics', 'compute_online_grasp_diagnostics', 'mobile_manipulator.grasping.online_diagnostics', 'compute_online_grasp_diagnostics'),
            ('mobile_manipulator.perception.grasp_diagnostics', 'compute_offline_gt_grasp_diagnostics', 'mobile_manipulator.evaluation.offline_diagnostics', 'compute_offline_gt_grasp_diagnostics'),
            ('mobile_manipulator.perception.observation_replay', 'OnlineReplayCase', 'mobile_manipulator.perception.online_replay', 'OnlineReplayCase'),
            ('mobile_manipulator.perception.observation_replay', 'OfflineGtCase', 'mobile_manipulator.evaluation.replay', 'OfflineGtCase'),
        ]
        for m_old, s_old, m_new, s_new in pairs:
            self.assertIs(
                getattr(importlib.import_module(m_old), s_old),
                getattr(importlib.import_module(m_new), s_new),
            )

    def test_chains_patch_object_and_profile7_markers(self) -> None:
        from mobile_manipulator.planning import curobo_grasp_planner as cp_old
        from mobile_manipulator.planning.curobo import grasp_planner as cp_new
        self.assertIs(cp_old, cp_new)
        sentinel = {'ok': True}
        with patch.object(cp_old, 'build_curobo_robot_config_dict', return_value=sentinel):
            self.assertIs(cp_new.CuRoboGraspPlanner.__init__.__globals__['build_curobo_robot_config_dict'](), sentinel)

        from mobile_manipulator.planning.curobo_batch_ik import BatchIK
        src_lines, _ = inspect.getsourcelines(BatchIK.solve)
        for marker in (
            'if self.per_slot:', 'for slot in range(self.capacity', 'p=t.as_tensor',
            'result=self.ik.solve_pose', 'ids=result.debug_info', 'vals=t.cat',
            'for k,(ix,r,_,_)', 'times.append',
        ):
            self.assertTrue(any(ln.strip().startswith(marker) for ln in src_lines), msg=f'Missing marker {marker}')

    def test_frozen_executor_ast_and_sim_runtime_unchanged(self) -> None:
        snap_path = BASELINE_DIR / 'old_api_snapshot.json'
        if not snap_path.exists():
            self.skipTest('Stage 0 snapshot not present')
        snap = json.loads(snap_path.read_text(encoding='utf-8'))

        exec_path = ROOT / 'mobile_manipulator/tasks/grasp_executor_6dof.py'
        tree = ast.parse(exec_path.read_text(encoding='utf-8'))
        by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for fn, old_h in snap['frozen_executor_ast_hashes'].items():
            cur_h = hashlib.sha256(ast.dump(by_name[fn], include_attributes=False).encode('utf-8')).hexdigest()
            self.assertEqual(cur_h, old_h, msg=f'Frozen executor function {fn} AST changed!')

        # exp18 经明确授权在 sim/runtime.py 仅向 RuntimeOptions 末尾追加 initial_arm_q=None
        # 并在 __init__/reset 中使用实例私有配置；此处严格验证全部核心控制/保护/步进/相机方法 AST 未变！
        rt_tree = ast.parse((ROOT / 'mobile_manipulator/sim/runtime.py').read_text(encoding='utf-8'))
        rt_opts = next(n for n in rt_tree.body if isinstance(n, ast.ClassDef) and n.name == 'RuntimeOptions')
        opt_fields = [it.target.id for it in rt_opts.body if isinstance(it, ast.AnnAssign) and isinstance(it.target, ast.Name)]
        self.assertEqual(
            opt_fields[:11],
            [
                'device', 'gripper_type', 'scene', 'enable_camera', 'camera_cfg', 'render',
                'base_safety_mode', 'legacy_guard_enabled', 'report_target_contacts',
                'settle_steps', 'strict_demo_asserts',
            ],
        )
        self.assertEqual(opt_fields[11:], ['initial_arm_q'])
        rt_cls = next(n for n in rt_tree.body if isinstance(n, ast.ClassDef) and n.name == 'SimulationRuntime')
        rt_methods = {
            m.name: hashlib.sha256(ast.dump(m, include_attributes=False).encode('utf-8')).hexdigest()
            for m in rt_cls.body if isinstance(m, ast.FunctionDef)
        }
        frozen_rt_method_hashes = {
            'step': 'a9b9c500df924076a93d3520eb20d0d65d55eaf7cb2ee3473d4bceca85ca5b4f',
            'update_contact_safety': '720ca5fe8abcb91ec9ef54b6a7e50f6527adbcf77344b2a140fd525b2e0eafb6',
            'on_contact': '32c1812ab406259094257db0bc26495f7b9506117c89b67bcc4ec249c177114f',
            'snapshot': '90407c74ed198dacde5734f4cd19295f7047866928fd505df08aa626a84914e1',
            'actual_arm_q': '9953c621274697bc27c061eb22f5603b8769b349d8928f32589512685323e234',
            'actual_gripper_opening': 'a2fdaff89ddb43249e6577a80c0c18af5d68835e04082c70e0fa4d0e532a201a',
            'robot_state': '7eaf98004d9dec39bd254c13d2035ff46aebfe75db9252c5fac4bc65e1797394',
            'control_limits': '21bfcc04efd9c3b5c5f7336b8bd9ffef87e1baa906682ebfab05a429e78b7f49',
            '_capture_camera_frame': '0bb79a4c2a2a67cfafd3525274325a9b9d4ce1e6e05a9293b3e4fb19afe7517f',
            'read_rgbd': 'fe33d229f5e758c1254a030cdf76a84871c5ff24fab455643c38b9416d4fdce4',
            'capture_rgbd': 'cde1f93b87d56bcd104f8aa5bbd7a7b7c95ee8d393dd20adcb46d259b4f100e8',
            'close': 'ff5efc85cb252f6ffdfdcab497cfb7ef64183cedfb468b65aee7b018fe7f37c8',
        }
        for mname, exp_h in frozen_rt_method_hashes.items():
            self.assertEqual(rt_methods.get(mname), exp_h, msg=f'Frozen SimulationRuntime.{mname} AST changed!')


class TestConfigSwitchingAndStrictErrors(unittest.TestCase):
    def test_segmentation_switching(self) -> None:
        r_ora = run_configured_pipeline(CONFIG_DIR / 'seg_oracle.yaml')
        r_deg = run_configured_pipeline(
            CONFIG_DIR / 'seg_oracle.yaml',
            overrides=['segmentation.method=degraded_controlled', 'segmentation.params.condition_id=N2_moderate', 'segmentation.params.seed=101'],
        )
        r_rep = run_configured_pipeline(
            CONFIG_DIR / 'seg_oracle.yaml',
            overrides=['segmentation.method=replay_precomputed_masks'],
        )
        self.assertTrue(r_ora['result']['target_found'])
        self.assertTrue(r_deg['result']['target_found'])
        self.assertNotEqual(r_ora['result']['target_mask_sha256'], r_deg['result']['target_mask_sha256'])
        self.assertEqual(r_ora['result']['target_mask_sha256'], r_rep['result']['target_mask_sha256'])

    def test_grasp_generation_switching_and_cached_readonly(self) -> None:
        r_off = run_configured_pipeline(CONFIG_DIR / 'grasp_offcenter.yaml')
        r_cen = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=['grasp_generation.method=centered_analytical'],
        )
        r_pos = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=['grasp_generation.method=offcenter_pos_only'],
        )
        self.assertEqual(r_off['n_generated'], 38)
        self.assertEqual(r_cen['n_generated'], 24)
        self.assertEqual(r_pos['n_generated'], 38)
        self.assertEqual(r_off['four_stage']['n_stage3_plan_feasible'], 8)
        self.assertEqual(r_cen['four_stage']['n_stage3_plan_feasible'], 7)

        r_cached = run_configured_pipeline(
            CONFIG_DIR / 'grasp_offcenter.yaml',
            overrides=[
                'case_id=C08_shelf_mug_handle_back',
                'reachability.prior=none',
                'rm4d_min_threshold=null',
                'k_plan_budget=32',
                'grasp_generation.method=cached_proposals_readonly',
                f'grasp_generation.params.cache_path={EDGEGRASP_CACHE}',
            ],
        )
        self.assertEqual(r_cached['source_kind'], 'cached_readonly_replay')
        self.assertEqual(r_cached['n_generated'], 150)
        self.assertEqual(r_cached['four_stage']['feasible_ids'], ['edgegrasp_std_0002'])

    def test_ik_and_full_plan_switching(self) -> None:
        r_ik = run_configured_pipeline(CONFIG_DIR / 'ik_dls.yaml', overrides=['max_endpoints=4'])
        self.assertEqual(r_ik['n_endpoints'], 4)
        self.assertEqual(r_ik['actual_backends']['ik']['method_id'], 'dls_constrained_ik')

        r_pos = run_configured_pipeline(CONFIG_DIR / 'plan_self.yaml', overrides=['case_tag=C02_pos_offcenter'])
        r_rej = run_configured_pipeline(CONFIG_DIR / 'plan_self.yaml', overrides=['case_tag=C10_rej_offcenter'])
        self.assertTrue(r_pos['result']['valid'])
        self.assertFalse(r_rej['result']['valid'])
        self.assertEqual(r_rej['result']['failure_stage'], 'L4_approach')

    def test_strict_errors_no_silent_fallback(self) -> None:
        with self.assertRaises(ModuleConfigError):
            load_pipeline_config(CONFIG_DIR / 'grasp_offcenter.yaml', overrides=['bad_key=1'])
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(CONFIG_DIR / 'grasp_offcenter.yaml', overrides=['grasp_generation.method=unknown_xyz'])
        with self.assertRaises(UnsupportedCombinationError):
            run_configured_pipeline(
                CONFIG_DIR / 'plan_self.yaml',
                overrides=['grasp_planning.params.ik_backend=curobo_batch_ik'],
            )
        with self.assertRaises(UnsupportedCombinationError):
            run_configured_pipeline(
                CONFIG_DIR / 'ik_dls.yaml',
                overrides=['ik.params.require_scene_collision=true'],
            )
        with self.assertRaises(NotImplementedError):
            run_configured_pipeline(CONFIG_DIR / 'seg_oracle.yaml', overrides=['segmentation.method=instance_slot'])
        if importlib.util.find_spec('torch') is None:
            for cfg_name, ov in (
                ('seg_oracle.yaml', ['segmentation.method=semantic_lite_unet']),
                ('grasp_offcenter.yaml', ['grasp_generation.method=vgn_pretrained']),
                ('grasp_offcenter.yaml', ['grasp_generation.method=edgegrasp_std']),
                ('grasp_offcenter.yaml', ['grasp_generation.method=graspgenx_moe']),
                ('ik_dls.yaml', ['ik.method=curobo_batch_ik']),
                ('plan_self.yaml', ['grasp_planning.method=curobo_grasp_planner']),
            ):
                with self.assertRaises(ModuleDependencyError):
                    run_configured_pipeline(CONFIG_DIR / cfg_name, overrides=ov)

    def test_online_pipeline_works_with_offline_gt_deleted(self) -> None:
        src = OBS_REPLAY_DIR / 'C02_shelf_simple_box'
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / 'C02_shelf_simple_box'
            shutil.copytree(src, dst)
            for fn in ('offline_gt_meta.json', 'offline_gt.npz'):
                (dst / fn).unlink(missing_ok=True)
            res = run_configured_pipeline(
                CONFIG_DIR / 'grasp_offcenter.yaml',
                overrides=[f'case_dir={dst}'],
            )
            self.assertEqual(res['n_generated'], 38)
            self.assertEqual(res['four_stage']['n_stage3_plan_feasible'], 8)


if __name__ == '__main__':
    unittest.main()
