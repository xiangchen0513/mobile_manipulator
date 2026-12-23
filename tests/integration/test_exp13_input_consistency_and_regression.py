"""exp13_refactor_regression 任务 13A：输入一致性、缓存校验、模式互斥与严格类型回归测试。

覆盖范围：
1. Codex `probe.py` 复现的全部 4 类输入错配（经 Python dict、YAML 和 CLI 入口）；
2. `cached.py` 重复歧义缓存条目、缺 `n_views`、方法名/基座位姿/视角顺序/坐标系/单位冲突及旧缓存兼容性字段声明；
3. `online_replay.py` 视角数量不足（严格拒收 vs 显式 `allow_fewer_views=True` 分列请求/可用/实际视角数）、
   视角序号错乱/重复、非法单位/光学系约定、meta 与 npz 基座位姿不一致；
4. `pipeline.py` 固定用例与现场生成严格互斥、`bool("false")` 拦截、`allowed_flips` / `verify_only` /
   预算 / 负索引与越界索引拦截、候选生成/选择/规划三段溯源分离；
5. C02、C08、C10 正确配对保持完全通过。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.grasping.generators.cached import CachedProposalsGenerator
from mobile_manipulator.modules.pipeline import run_configured_pipeline
from mobile_manipulator.modules.spec import ModuleConfigError
from mobile_manipulator.perception.online_replay import load_online_observation_case

CONFIG_DIR = ROOT / 'launch/experiments/exp11_module_check/configs'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'


class Test13AInputConsistencyAndRegression(unittest.TestCase):
    def test_codex_four_probe_counterexamples_rejected_via_dict_yaml_and_cli(self) -> None:
        c02 = 'C02_shelf_simple_box'
        c08 = 'C08_shelf_mug_handle_back'

        # 1) Legitimate C02 & C08 cached replays still pass with matching provenance
        for cid in (c02, c08):
            res = run_configured_pipeline(dict(
                mode='grasp_generation',
                case_id=cid,
                n_views=2,
                include_proposals=True,
                evaluate_four_stages=False,
                grasp_generation=dict(
                    method='cached_proposals_readonly',
                    params=dict(cache_path=str(EDGEGRASP_CACHE), case_id=cid, n_views=2),
                ),
            ))
            self.assertEqual(res['case_id'], cid)
            self.assertEqual(res['n_views'], 2)
            self.assertEqual(res['requested_n_views'], 2)
            self.assertEqual(res['actual_n_views'], 2)
            self.assertEqual(res['n_generated'], 150)
            self.assertEqual(res['provenance']['candidate_source_mode'], 'cached_proposals_readonly')
            self.assertEqual(res['provenance']['candidate_selection']['mode'], 'not_evaluated')
            self.assertFalse(res['provenance']['planning']['executed'])
            # Legacy exp06 cache lacks view_names; must be explicitly reported as unverifiable!
            cmeta = res['provenance']['candidate_generation']['cache_entry_meta']
            self.assertIn('base_pose_w', cmeta['verified_fields'])
            self.assertIn('view_names_order_absent_in_legacy_cache', cmeta['unverifiable_fields'])

        # 2) Probe 1: Top-level C02, cache params specify C08 -> MUST RAISE ModuleConfigError!
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(dict(
                mode='grasp_generation',
                case_id=c02,
                n_views=2,
                evaluate_four_stages=False,
                grasp_generation=dict(
                    method='cached_proposals_readonly',
                    params=dict(cache_path=str(EDGEGRASP_CACHE), case_id=c08, n_views=2),
                ),
            ))

        # 3) Probe 2: Top-level n_views=1, cache params specify n_views=2 -> MUST RAISE ModuleConfigError!
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(dict(
                mode='grasp_generation',
                case_id=c02,
                n_views=1,
                evaluate_four_stages=False,
                grasp_generation=dict(
                    method='cached_proposals_readonly',
                    params=dict(cache_path=str(EDGEGRASP_CACHE), case_id=c02, n_views=2),
                ),
            ))

        # Also in full_plan live mode with cached_proposals_readonly!
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(dict(
                mode='full_plan',
                case_id=c02,
                n_views=2,
                grasp_generation=dict(
                    method='cached_proposals_readonly',
                    params=dict(cache_path=str(EDGEGRASP_CACHE), case_id=c08, n_views=2),
                ),
                grasp_planning=dict(method='self_grasp_planner_6d', params={}),
            ))

        # 4) Probe 3: Request n_views=3 when C02 only has 2 views -> MUST RAISE by default!
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(dict(
                mode='grasp_generation',
                case_id=c02,
                n_views=3,
                evaluate_four_stages=False,
                grasp_generation=dict(method='offcenter_analytical'),
            ))
        # Explicit allow_fewer_views=True distinguishes requested=3 vs available=2 vs actual=2!
        res_allow = run_configured_pipeline(dict(
            mode='grasp_generation',
            case_id=c02,
            n_views=3,
            allow_fewer_views=True,
            evaluate_four_stages=False,
            grasp_generation=dict(method='offcenter_analytical'),
        ))
        self.assertEqual(res_allow['requested_n_views'], 3)
        self.assertEqual(res_allow['available_n_views'], 2)
        self.assertEqual(res_allow['actual_n_views'], 2)
        self.assertEqual(res_allow['n_views'], 2)
        self.assertTrue(res_allow['provenance']['observation']['view_count_shortfall'])

        # 5) Probe 4: plan_self.yaml (fixed fixture) + live keys (case_id/grasp_generation/candidate_index) -> MUST RAISE!
        for bad_ov in (
            ['case_id=C08_shelf_mug_handle_back'],
            ['grasp_generation.method=bogus'],
            ['candidate_index=-99'],
            ['case_id=C08_shelf_mug_handle_back', 'grasp_generation.method=bogus', 'candidate_index=-99'],
        ):
            with self.subTest(fixture_override=bad_ov):
                with self.assertRaises(ModuleConfigError):
                    run_configured_pipeline(CONFIG_DIR / 'plan_self.yaml', overrides=bad_ov)

        # Verify via CLI subprocess as well (non-zero exit code!)
        proc = subprocess.run(
            [
                sys.executable, '-B', '-m', 'mobile_manipulator.modules', 'run',
                '--config', str(CONFIG_DIR / 'plan_self.yaml'),
                '--set', 'case_id=C08_shelf_mug_handle_back',
                '--set', 'grasp_generation.method=bogus',
                '--set', 'candidate_index=-99',
            ],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('mutually exclusive', proc.stderr + proc.stdout)

        # Legitimate live full_plan mode works when plan_case_fixture=null, and rejects negative/oob candidate_index!
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(
                CONFIG_DIR / 'plan_self.yaml',
                overrides=[
                    'plan_case_fixture=null',
                    'case_tag=null',
                    f'case_id={c02}',
                    'grasp_generation.method=offcenter_analytical',
                    'candidate_index=-99',
                ],
            )
        with self.assertRaises(ModuleConfigError):
            run_configured_pipeline(
                CONFIG_DIR / 'plan_self.yaml',
                overrides=[
                    'plan_case_fixture=null',
                    'case_tag=null',
                    f'case_id={c02}',
                    'grasp_generation.method=offcenter_analytical',
                    'candidate_index=9999',
                ],
            )

    def test_strict_booleans_allowed_flips_verify_only_and_budgets(self) -> None:
        # bool("false") traps MUST all raise ModuleConfigError!
        for key, val in (
            ('evaluate_four_stages', 'false'),
            ('include_proposals', 'false'),
            ('allow_fewer_views', 'false'),
            ('k_plan_budget', 0),
            ('k_plan_budget', -3),
            ('k_plan_budget', True),
            ('n_views', 0),
            ('n_views', True),
            ('rm4d_min_threshold', -0.1),
            ('rm4d_min_threshold', '0.05'),
        ):
            with self.subTest(grasp_gen_bad=(key, val)):
                cfg = dict(
                    mode='grasp_generation',
                    case_id='C02_shelf_simple_box',
                    n_views=2,
                    evaluate_four_stages=False,
                    grasp_generation=dict(method='offcenter_analytical'),
                )
                cfg[key] = val
                with self.assertRaises(ModuleConfigError):
                    run_configured_pipeline(cfg)

        # ik mode: verify_only="false", max_endpoints=0 / True
        for ov in (['verify_only="false"'], ['max_endpoints=0'], ['max_endpoints=true']):
            with self.subTest(ik_bad=ov):
                with self.assertRaises(ModuleConfigError):
                    run_configured_pipeline(CONFIG_DIR / 'ik_dls.yaml', overrides=ov)

        # full_plan mode: allowed_flips=["false"], [], [false, false]
        for bad_flips in (['false'], [], [False, False], [0, 1]):
            with self.subTest(bad_flips=bad_flips):
                with self.assertRaises(ModuleConfigError):
                    run_configured_pipeline(dict(
                        mode='full_plan',
                        plan_case_fixture='generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json',
                        case_tag='C02_pos_offcenter',
                        n_views=2,
                        allowed_flips=bad_flips,
                        grasp_planning=dict(method='self_grasp_planner_6d', params={}),
                    ))

    def test_cached_generator_duplicate_entry_and_metadata_mismatches_rejected(self) -> None:
        base_entry = dict(
            case_id='C02_shelf_simple_box',
            n_views=2,
            method='edgegrasp_std',
            base_pose_w=[0.28, 0.0, 0.0],
            view_names=['SV_front_mid', 'SV_left_oblique'],
            frame_id='world',
            units='m',
            proposals=[dict(
                candidate_id='p0',
                grasp_center=[0.8, 0.0, 0.6],
                approach_dir=[1.0, 0.0, 0.0],
                closing_dir=[0.0, 1.0, 0.0],
                predicted_width_m=0.05,
                frame_id='world',
                units='m',
            )],
        )
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)

            # 1) Clean match passes
            p_ok = b / 'ok.json'
            p_ok.write_text(json.dumps([base_entry]), encoding='utf-8')
            gen = CachedProposalsGenerator(
                cache_path=p_ok,
                case_id='C02_shelf_simple_box',
                n_views=2,
                expected_method='edgegrasp_std',
                expected_views=['SV_front_mid', 'SV_left_oblique'],
                expected_base_pose_w=[0.28, 0.0, 0.0],
            )
            props = gen.generate()
            self.assertEqual(len(props), 1)
            self.assertIn('view_names_order', gen.last_entry_meta['verified_fields'])

            # 2) Duplicate ambiguous entries -> REJECTED!
            p_dup = b / 'dup.json'
            p_dup.write_text(json.dumps([base_entry, copy.deepcopy(base_entry)]), encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(cache_path=p_dup, case_id='C02_shelf_simple_box', n_views=2).generate()

            # 3) Missing n_views in entry -> REJECTED (never defaults to requested n_views)!
            e_no_nv = copy.deepcopy(base_entry)
            del e_no_nv['n_views']
            p_nonv = b / 'no_nv.json'
            p_nonv.write_text(json.dumps([e_no_nv]), encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(cache_path=p_nonv, case_id='C02_shelf_simple_box', n_views=2).generate()

            # 4) Wrong view order -> REJECTED!
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(
                    cache_path=p_ok,
                    case_id='C02_shelf_simple_box',
                    n_views=2,
                    expected_views=['SV_left_oblique', 'SV_front_mid'],
                ).generate()

            # 5) Wrong base_pose_w -> REJECTED!
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(
                    cache_path=p_ok,
                    case_id='C02_shelf_simple_box',
                    n_views=2,
                    expected_base_pose_w=[0.45, 0.0, 0.0],
                ).generate()

            # 6) Wrong method -> REJECTED!
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(
                    cache_path=p_ok,
                    case_id='C02_shelf_simple_box',
                    n_views=2,
                    expected_method='graspgenx_moe',
                ).generate()

            # 7) Wrong frame_id or units -> REJECTED!
            e_mm = copy.deepcopy(base_entry)
            e_mm['units'] = 'mm'
            p_mm = b / 'mm.json'
            p_mm.write_text(json.dumps([e_mm]), encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(cache_path=p_mm, case_id='C02_shelf_simple_box', n_views=2).generate()

            e_cam = copy.deepcopy(base_entry)
            e_cam['frame_id'] = 'camera_color_optical_frame'
            p_cam = b / 'cam.json'
            p_cam.write_text(json.dumps([e_cam]), encoding='utf-8')
            with self.assertRaises(ModuleConfigError):
                CachedProposalsGenerator(cache_path=p_cam, case_id='C02_shelf_simple_box', n_views=2).generate()

    def test_online_replay_view_order_units_frame_and_base_pose_checks(self) -> None:
        src = OBS_REPLAY_DIR / 'C02_shelf_simple_box'
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)

            # 1) Wrong depth_unit='mm' -> rejected
            d_unit = b / 'bad_unit'
            shutil.copytree(src, d_unit)
            m = json.loads((d_unit / 'online_meta.json').read_text(encoding='utf-8'))
            m['depth_unit'] = 'mm'
            (d_unit / 'online_meta.json').write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_online_observation_case(d_unit)

            # 2) Wrong camera_frame_convention -> rejected
            d_conv = b / 'bad_conv'
            shutil.copytree(src, d_conv)
            m = json.loads((d_conv / 'online_meta.json').read_text(encoding='utf-8'))
            m['camera_frame_convention'] = 'opengl_y_up_z_back'
            (d_conv / 'online_meta.json').write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_online_observation_case(d_conv)

            # 3) Swapped view order (view_index 1 before 0) -> rejected
            d_ord = b / 'bad_order'
            shutil.copytree(src, d_ord)
            m = json.loads((d_ord / 'online_meta.json').read_text(encoding='utf-8'))
            m['views'] = list(reversed(m['views']))
            (d_ord / 'online_meta.json').write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_online_observation_case(d_ord)

            # 4) online_meta.json view base_pose_w mismatches npz base_pose_w -> rejected
            d_bp = b / 'bad_bp'
            shutil.copytree(src, d_bp)
            m = json.loads((d_bp / 'online_meta.json').read_text(encoding='utf-8'))
            m['views'][0]['base_pose_w'] = [0.99, 0.0, 0.0]
            (d_bp / 'online_meta.json').write_text(json.dumps(m), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_online_observation_case(d_bp)

            # 5) case_id vs case_dir mismatch in pipeline -> rejected
            with self.assertRaises(ModuleConfigError):
                run_configured_pipeline(dict(
                    mode='grasp_generation',
                    case_id='C08_shelf_mug_handle_back',
                    case_dir=str(src),
                    n_views=2,
                    evaluate_four_stages=False,
                    grasp_generation=dict(method='offcenter_analytical'),
                ))

    def test_c02_c08_c10_original_pairings_still_pass(self) -> None:
        for tag, exp_valid, exp_cand in (
            ('C02_pos_offcenter', True, 'off_0130'),
            ('C10_rej_offcenter', False, 'off_0044'),
            ('C08_net_edgegrasp_std', True, 'edgegrasp_std_0002'),
        ):
            with self.subTest(case_tag=tag):
                r = run_configured_pipeline(CONFIG_DIR / 'plan_self.yaml', overrides=[f'case_tag={tag}'])
                self.assertEqual(r['candidate_id'], exp_cand)
                self.assertEqual(r['result']['valid'], exp_valid)
                self.assertEqual(r['provenance']['candidate_source_mode'], 'fixed_plan_case_fixture')
                self.assertEqual(r['provenance']['candidate_selection']['mode'], 'fixed_fixture_case_tag')
                self.assertEqual(r['provenance']['planning']['method_id'], 'self_grasp_planner_6d')

    def test_expected_views_and_base_pose_override_bypass_blocked_in_gen_and_full_plan(self) -> None:
        """Codex 反例：倒序缓存同时显式覆盖倒序 expected_views（或偏置 expected_base_pose_w）须在生成与指定规划两入口均被拒收。"""
        raw_rows = json.loads((ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json').read_text(encoding='utf-8'))
        c02_entry = copy.deepcopy(next(r for r in raw_rows if r['case_id'] == 'C02_shelf_simple_box' and r['n_views'] == 2))
        c02_entry['view_names'] = ['SV_left_oblique', 'SV_front_mid']  # reversed vs real ['SV_front_mid', 'SV_left_oblique']
        with tempfile.TemporaryDirectory() as td:
            rev_cache = Path(td) / 'rev_c02.json'
            rev_cache.write_text(json.dumps([c02_entry]), encoding='utf-8')
            for mode, extra in (
                ('grasp_generation', dict(evaluate_four_stages=False)),
                ('full_plan', dict(candidate_index=0, grasp_planning=dict(method='self_grasp_planner_6d'))),
            ):
                # Reversed cache without override -> blocked by CachedProposalsGenerator
                with self.subTest(mode=mode, case='reversed_cache_no_override'):
                    with self.assertRaises(ModuleConfigError):
                        run_configured_pipeline(dict(
                            mode=mode,
                            case_id='C02_shelf_simple_box',
                            n_views=2,
                            grasp_generation=dict(
                                method='cached_proposals_readonly',
                                params=dict(cache_path=str(rev_cache)),
                            ),
                            **extra,
                        ))
                # Reversed cache WITH matching reversed expected_views -> MUST STILL BE BLOCKED against real observation!
                with self.subTest(mode=mode, case='reversed_cache_with_reversed_expected_views'):
                    with self.assertRaises(ModuleConfigError) as ctx:
                        run_configured_pipeline(dict(
                            mode=mode,
                            case_id='C02_shelf_simple_box',
                            n_views=2,
                            grasp_generation=dict(
                                method='cached_proposals_readonly',
                                params=dict(
                                    cache_path=str(rev_cache),
                                    expected_views=['SV_left_oblique', 'SV_front_mid'],
                                ),
                            ),
                            **extra,
                        ))
                    self.assertIn('expected_views', str(ctx.exception))
                # Shifted expected_base_pose_w -> MUST BE BLOCKED against real observation!
                with self.subTest(mode=mode, case='shifted_expected_base_pose_w'):
                    with self.assertRaises(ModuleConfigError) as ctx:
                        run_configured_pipeline(dict(
                            mode=mode,
                            case_id='C02_shelf_simple_box',
                            n_views=2,
                            grasp_generation=dict(
                                method='cached_proposals_readonly',
                                params=dict(
                                    cache_path=str(rev_cache),
                                    expected_base_pose_w=[0.28, -0.14, 0.0],
                                ),
                            ),
                            **extra,
                        ))
                    self.assertIn('expected_base_pose_w', str(ctx.exception))

    def test_full_plan_submission_gate_separates_backend_valid_from_eligible(self) -> None:
        """C06 ctr_0001 指定索引强送规划器须明确标记 L1/在线碰撞失败且不可提交物理执行。"""
        mb_dir = ROOT / 'generated/experiments/exp06_batch3/multibase_replay_v1'
        r_c06 = run_configured_pipeline(dict(
            mode='full_plan',
            obs_replay_dir=str(mb_dir),
            case_id='C06_shelf_mug_handle_side_multibase',
            n_views=4,
            candidate_index=0,
            grasp_generation=dict(method='offcenter_analytical', params={}),
            grasp_planning=dict(method='self_grasp_planner_6d', params={}),
        ))
        self.assertEqual(r_c06['candidate_id'], 'ctr_0001')
        self.assertFalse(r_c06['result']['l1_geometry_ok'])
        self.assertFalse(r_c06['result']['online_collision_check']['ok'])
        self.assertEqual(r_c06['result']['online_collision_check']['reject_reason'], 'col:finger_early_hit_target')
        self.assertFalse(r_c06['result']['eligible_for_physical_submission'])
        self.assertTrue(r_c06['result']['direct_index_bypassed_prefilter'])
        self.assertFalse(r_c06['result']['physical_executed'])

        r_c02 = run_configured_pipeline(CONFIG_DIR / 'plan_self.yaml', overrides=['case_tag=C02_pos_offcenter'])
        self.assertTrue(r_c02['result']['backend_plan_valid'])
        self.assertTrue(r_c02['result']['l1_geometry_ok'])
        self.assertTrue(r_c02['result']['online_collision_check']['ok'])
        self.assertTrue(r_c02['result']['eligible_for_physical_submission'])

    def test_full_plan_flip_constraint_only_allows_narrowing_for_fixture_and_proposal(self) -> None:
        """Codex 17:45 反例：调用方只能收窄原候选/固定用例的 allowed_flips，冲突或扩宽必须显式报错。"""
        base_fix_path = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline/fixed_plan_cases_baseline.json'
        rows = json.loads(base_fix_path.read_text(encoding='utf-8'))
        c02_row = copy.deepcopy(rows[0])
        c02_row['allowed_flips'] = [True]

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'c02_flip_true_only.json'
            p.write_text(json.dumps([c02_row]), encoding='utf-8')

            # Default None respects fixture's [True] -> backend False, eligible False
            r_def = run_configured_pipeline(dict(
                mode='full_plan',
                plan_case_fixture=str(p),
                case_tag=c02_row['tag'],
                grasp_planning=dict(method='self_grasp_planner_6d'),
            ))
            self.assertEqual(r_def['provenance']['candidate_selection']['source_allowed_flips'], [True])
            self.assertEqual(r_def['provenance']['candidate_selection']['allowed_flips'], [True])
            self.assertFalse(r_def['result']['eligible_for_physical_submission'])

            # Conflicting [False] or widening [False, True] -> MUST raise ModuleConfigError!
            for bad_flips in ([False], [False, True]):
                with self.subTest(fixture_bad_flips=bad_flips):
                    with self.assertRaises(ModuleConfigError) as ctx:
                        run_configured_pipeline(dict(
                            mode='full_plan',
                            plan_case_fixture=str(p),
                            case_tag=c02_row['tag'],
                            allowed_flips=bad_flips,
                            grasp_planning=dict(method='self_grasp_planner_6d'),
                        ))
                    self.assertIn('allowed_flips', str(ctx.exception))

            # Legal narrowing on full [False, True] fixture (C02 & C08) still works!
            r_c02_narrow = run_configured_pipeline(dict(
                mode='full_plan',
                plan_case_fixture=str(base_fix_path),
                case_tag='C02_pos_offcenter',
                allowed_flips=[False],
                grasp_planning=dict(method='self_grasp_planner_6d'),
            ))
            self.assertTrue(r_c02_narrow['result']['backend_plan_valid'])
            self.assertFalse(r_c02_narrow['result']['flipped_180'])
            self.assertTrue(r_c02_narrow['result']['eligible_for_physical_submission'])

            r_c08_orig = run_configured_pipeline(dict(
                mode='full_plan',
                plan_case_fixture=str(base_fix_path),
                case_tag='C08_net_edgegrasp_std',
                grasp_planning=dict(method='self_grasp_planner_6d'),
            ))
            self.assertTrue(r_c08_orig['result']['backend_plan_valid'])
            self.assertTrue(r_c08_orig['result']['eligible_for_physical_submission'])

            # Live/cached proposal with restricted metadata.allowed_flips=[True] also rejects conflicting [False]!
            c02_meta = json.loads((OBS_REPLAY_DIR / 'C02_shelf_simple_box/online_meta.json').read_text(encoding='utf-8'))
            c02_prop_cache = Path(td) / 'c02_restricted_flip_cache.json'
            c02_prop_cache.write_text(json.dumps([{
                'case_id': 'C02_shelf_simple_box',
                'n_views': 2,
                'method': 'edgegrasp_std',
                'base_pose_w': c02_meta['base_pose_w'],
                'view_names': [v['view_name'] for v in c02_meta['views']],
                'frame_id': 'world',
                'units': 'm',
                'proposals': [{
                    'candidate_id': 'flip_true_only_0',
                    'grasp_center': list(c02_row['grasp']['grasp_center_w']),
                    'approach_dir': list(c02_row['grasp']['approach_dir_w']),
                    'closing_dir': list(c02_row['grasp']['closing_axis_w']),
                    'predicted_width_m': float(c02_row['grasp']['grasp_width_m']),
                    'frame_id': 'world',
                    'units': 'm',
                    'gripper_convention': 'xarm_parallel_internal',
                    'metadata': {'allowed_flips': [True]},
                }],
            }]), encoding='utf-8')
            with self.assertRaises(ModuleConfigError) as ctx_p:
                run_configured_pipeline(dict(
                    mode='full_plan',
                    case_id='C02_shelf_simple_box',
                    n_views=2,
                    candidate_index=0,
                    allowed_flips=[False],
                    grasp_generation=dict(
                        method='cached_proposals_readonly',
                        params=dict(cache_path=str(c02_prop_cache)),
                    ),
                    grasp_planning=dict(method='self_grasp_planner_6d'),
                ))
            self.assertIn('allowed_flips', str(ctx_p.exception))

    def test_dynamic_history_audit_injection_sensitivity(self) -> None:
        """exp13A 动态历史审计器不得硬编码结论：注入错配与缺记录须真实翻转分类、计数与勘误建议。"""
        from launch.experiments.exp13_refactor_regression.run_13a_history_audit import (
            _load_obs_meta_maps,
            audit_exp06_to_exp11,
            run_injection_sensitivity_tests,
        )
        obs_map, _ = _load_obs_meta_maps()
        sens = run_injection_sensitivity_tests(obs_map)
        self.assertTrue(sens['all_passed'])
        self.assertFalse(sens['baseline_clean_synthetic']['historical_errata_required'])
        self.assertTrue(sens['injected_confirmed_mismatch']['historical_errata_required'])
        self.assertEqual(sens['injected_confirmed_mismatch']['batch_category_counts']['confirmed_mismatch'], 1)
        self.assertEqual(sens['injected_insufficient_records']['batch_category_counts']['insufficient_records'], 1)
        self.assertTrue(sens['injected_insufficient_records']['unverifiable_archive_gaps_present'])

        real = audit_exp06_to_exp11()
        self.assertEqual(real['batch_category_counts']['confirmed_mismatch'], 0)
        self.assertGreater(real['batch_category_counts']['insufficient_records'], 0)
        self.assertGreater(real['traceable_archive_category_counts']['insufficient_records'], 0)
        self.assertEqual(real['errata_recommendation'], 'no_confirmed_mismatch_but_incomplete_archive_records')


if __name__ == '__main__':
    unittest.main()
