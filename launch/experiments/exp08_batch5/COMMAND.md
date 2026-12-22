# 第五批复现

在 mobile_manipulator 根目录运行。原归档为 generated/experiments/exp08_batch5/20261221_184550_fixed。保留第三批原始 std 输出、第四批目录与第一批观测。只读复核原归档时直接设置 O，执行 sha256sum -c "$O/manifest.sha256"。新实验请使用空目录。

```bash
git status -sb
git log -1 --oneline
hostname
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit '
L=launch/experiments/exp08_batch5
P=launch/experiments/exp07_batch4
B=generated/experiments/exp07_batch4/20261221_155731_audit
O=generated/experiments/exp08_batch5/$(date +%Y%m%d_%H%M%S)_fixed
E=$HOME/miniconda3/envs
mkdir -p generated/experiments/exp08_batch5
mkdir "$O" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mm5_mpl PYTHONPATH=$PWD:$PWD/$P PYTHONDONTWRITEBYTECODE=1
cp $L/protocol.json $O/
sha256sum $O/protocol.json >$O/protocol.sha256
python3 $L/hybrid.py retrospective $O
python3 $L/hybrid.py replay $O >$O/replay.log 2>&1
find $O/{clean,original} $B/{coverage,baseline,stripped,recheck} -name '*.json' | sort | xargs sha256sum >$O/frozen.sha256
python3 $L/checks5.py blind $O >$O/blind.log
python3 $L/holdout.py render $O >$O/render.log
"$E/env_edgegrasp/bin/python" $L/holdout.py infer $O >$O/live.log 2>&1
find $O/live -name '*.json' | sort | xargs sha256sum >$O/live.sha256
"$E/env_edgegrasp/bin/python" $L/extend.py $O >$O/extend.log
find $O/extended -name '*.json' | sort | xargs sha256sum >$O/ext.sha256
python3 $L/controls5.py clouds $O
"$E/env_edgegrasp/bin/python" $L/controls5.py clouds $O
"$E/env_edgegrasp/bin/python" $L/reconcile.py $O >$O/restore.log
g++ -O3 -fPIC -shared $L/strip.cpp -o $O/strip.so
python3 $L/local_mesh.py $O >$O/mesh.log
python3 $L/checks5.py verify $O >$O/verify2.log
python3 $L/safety.py $O
sha256sum $O/{bundle.json,safety.json,F?.usda} >$O/phys.sha256
python3 $L/dual.py cohort $O
python3 $L/dual.py selfcheck $O >$O/self.log
PYTHONPATH=$PWD/third_party/curobo:$PYTHONPATH "$E/env_curobo/bin/python" $L/dual.py cu $O >$O/cu.log 2>&1
PYTHONPATH=$PWD/third_party/curobo:$PYTHONPATH "$E/env_curobo/bin/python" $L/controls5.py control $O >$O/cu_controls.log 2>&1
python3 $L/analysis5.py $O
```

下段只适用于核实无其他 Isaac 进程的本机 RTX 2060，须先检查 safety.json 和 bundle.json。四幕合并为一次短验收。原归档第一次因未启用场景查询，两个 F 件未通过启动自检。后续只对未运动的两幕在 pair/ 补测。现入口已启用查询，新复现直接在 O 中完成。无需为复核已有数据再次仿真。

```bash
nvidia-smi
free -h
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit '
sha256sum -c $O/phys.sha256
systemd-run --user --scope -p MemoryMax=3400M "$E/env_isaaclab/bin/python" $L/phys.py \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group shelf --bundle-json $O/bundle.json --out-json $O/physical.json >$O/isaac.log 2>&1
python3 $L/contacts5.py $O
python3 $L/hole.py $O
python3 $L/motion.py $O >$O/motion.log
python3 $L/detail.py $O
python3 $L/visual.py $O
python3 $L/verify.py $O >$O/html_check.log
python3 $L/summary5.py $O
find $L $O -type f ! -name manifest.sha256 | sort | xargs sha256sum >$O/manifest.sha256
```
