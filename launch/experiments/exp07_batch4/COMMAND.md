# 第四批复现

在 mobile_manipulator 仓库根目录执行。原结果位于 generated/experiments/exp07_batch4/20261221_155731_audit。新建未用过的时间戳目录，按段串行。旧网络缓存、第三批 Plotly 及第一批 obs_replay_v1 须保留。硬件与单实例规则见 AGENTS.md，下面是本机 RTX 2060 的配置。

```bash
L=launch/experiments/exp07_batch4
O=generated/experiments/exp07_batch4/$(date +%Y%m%d_%H%M%S)_audit
mkdir "$O" || exit 1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mm_mpl
E="$HOME/miniconda3/envs"
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -E 'isaacsim|isaaclab| kit '
python3 "$L/online.py" "$O" > "$O/online.log" 2>&1
sha256sum "$O"/{baseline,stripped,coverage}.json
python3 "$L/audit.py" "$O" > "$O/audit.log" 2>&1
python3 "$L/check.py" "$O"
cat "$O/safety.json"
```

下段为可选单幕物理复现，仅在确认没有其他 Isaac 实例、轨迹和安全复核一致且设备资源合适时启动。只读分析已有试次则将 O 指向原结果目录，跳过启动。不要覆盖原始结果。

```bash
nvidia-smi
ps -eo pid,comm,args | grep -E 'isaacsim|isaaclab| kit '
systemd-run --user --scope -p MemoryMax=3400M "$E/env_isaaclab/bin/python" "$L/trace_isaac.py" \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group shelf --bundle-json "$O/single.json" --out-json "$O/physical.json" > "$O/isaac.log" 2>&1
python3 "$L/contact.py" "$O"
python3 "$L/viewer.py" "$O"
python3 "$L/depth.py" "$O"
```

视角、种子、超宽对照。生成及 recheck 会跳过已保存条目，原始提案的作用域是文件名加候选 ID。候选跨种子不沿用规划或物理标签。仅推理使用 GPU 0，检查用 CPU。图文件及 plotly.min.js 一起保留。

```bash
python3 "$L/fixtures.py" "$O"
nvidia-smi
"$E/env_edgegrasp/bin/python" "$L/generate.py" "$O" edgegrasp_std vn_edgegrasp > "$O/edge.log" 2>&1
systemd-run --user --scope -p MemoryMax=3200M "$E/env_graspgenx/bin/python" "$L/generate.py" "$O" graspgenx_moe > "$O/gg_cpu_knn.log" 2>&1
"$E/env_edgegrasp/bin/python" "$L/recheck.py" "$O"
python3 "$L/views.py" "$O"
python3 "$L/wide.py" "$O"
python3 "$L/summary.py" "$O"
python3 "$L/verify_html.py" "$O"
```
