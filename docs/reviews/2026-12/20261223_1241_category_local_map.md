# 按类别抓取与局部建图的可用范围复核

2026-12-23 · review · Codex · Q2、Q3、Q12

**已能在有限类别、单目标实例的仿真条件下按类分割。当前权重在近期场景有明显漏检，不能把受控掩膜下的规划成绩当作自主识别成绩。** 仅做 CPU 回放与历史证据复核。未启动仿真或实机，未训练，未执行抓取。

## 评审对象与版本

工作区 HEAD 76b410c，含未提交重构。核对[语义分割器](../../../mobile_manipulator/perception/segmenter.py)、[早期物理脚本](../../../launch/experiments/exp03b_observed_grasp_candidates/run_exp03b3_physx.py)和[早期报告](../../experiments/platform/exp03b_observed_grasp_candidates/20261216_1510_exp03b3_segmenter_report.md)。本机 exp03b_observed_grasp_candidates 下 20261216_145937、20261216_150222 两份 summary.json 合计目标存在 5 幕，4 幕物理抓取通过、1 幕规划拒止，另有缺席拒止 1 幕。均为历史仿真。现有 Lite U-Net 权重含背景、盒、罐、瓶、挡板。实例后端需另提供预测函数。

## 独立检查与反例

- 对 exp04_batch1_diag/obs_replay_v1 的 C01–C10 共 20 帧，网络只接收 RGB 和原任务类别。用缓存目标掩膜事后算交并比，保持相机、深度、位姿和场景先验不变，分别向[回放融合](../../../mobile_manipulator/perception/online_replay.py)和[统一局部环境](../../../mobile_manipulator/perception/unified_local_env.py)输入受控掩膜或预测掩膜。
- 盒类 12 帧中 6 帧报告找到，只有 2 帧目标交并比 ≥ 0.5。C02 正视未检出，斜视 0.5224。C10 双视均漏检。马克杯 8 帧全部为词表外请求，未运行分类推理。本组无瓶、罐目标，不用于估计整体识别率。
- 受控掩膜下 10 幕均能建立目标局部栅格，改为预测掩膜后仅 C01、C02、C04、C09 建立。建成不保证几何正确。C10 回放融合有 583 个障碍点、零目标点。统一环境保留帧历史，累计至少 15 个目标点才初始化目标附近的三维栅格。
- 另以 exp06_batch3/multibase_replay_v1 受控掩膜和已知位姿重建四视图。C06 未知比例 59.75% 降至 50.55%，C10 从 65.61% 降至 56.11%。未核实真实定位误差、目标移动后旧图失效、同类实例关联及轨迹所需空间是否看清。

## 结论和未决项

保留理想掩膜用于隔离规划问题，按类别识别应在相同输入下单独对照，并追踪分割错误对目标几何和误抓的影响。未找到、类别不支持与目标确实缺席须分开报告。

复核路径为 `generated/experiments/exp03b_observed_grasp_candidates/20261223_124113_codex_rgb_review_4WcLUF/`。在仓库根以 `CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ~/miniconda3/envs/env_curobo/bin/python -B <目录>/check.py` 复核。输出存于 result.jsonl。
