# 第六批复现与只读复核

工作目录为 mobile_manipulator。原归档 O 为 generated/experiments/exp09_batch6/20261221_191848_backend。执行下面第一段即可验档。后续各段为新实验，需保持第五批及其依赖原位。全部使用本机已安装环境，禁止向第三方源码目录写入。日志中的早期 smoke.log 留作单环境缓存错误的复现证据。

```bash
git status -sb
git log -1 --oneline
git -C third_party/curobo rev-parse HEAD
hostname
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit |python.*isaac'
L=launch/experiments/exp09_batch6
F=launch/experiments/exp08_batch5
P=launch/experiments/exp07_batch4
E=$HOME/miniconda3/envs
G=$E/env_curobo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mm5_mpl PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD/third_party/curobo:$PWD:$PWD/$P:$PWD/$F
O=generated/experiments/exp09_batch6/20261221_191848_backend
sha256sum -c "$O/manifest.sha256" --quiet
```

## 空目录内重建

使用 RTX 2060 的 CUDA 0 顺序运行离线进程。每次单独初始化，旧的 compiled kernel cache 可复用。无目标跟踪和 PhysX 之前可独立完成所有离线段。论文引用时记录新目录和日志，GPU 重新求解不能保证逐位相同。

```bash
set -e
O=generated/experiments/exp09_batch6/$(date +%Y%m%d_%H%M%S)_backend
mkdir "$O"
cp $L/protocol.json $O/
python3 $L/freeze.py $O
sha256sum $O/{set,inputs,online,protocol,world}.json >$O/freeze.sha256
python3 $L/track.py $O
$G -u $L/smoke.py $O >$O/smoke2.log 2>&1
run_ik6() { "$G" -u "$L/ik6.py" "$O" "$1" "$2" "$3" >"$O/${1}_${2}_${3}.log" 2>&1; }
run_ik6 probe 8 slot
run_ik6 probe 8 multi
run_ik6 full 1 single
run_ik6 full 8 multi
for mode in kin raw self static neighbor full; do run_ik6 "$mode" 8 slot; done
for task in self pose online joint front; do
  py=$G
  if [ "$task" = self ]; then py=python3; fi
  "$py" -u $L/chains.py $O "$task" >"$O/$task.log" 2>&1
done
find $O/{pose,online,joint,front} -name '*.json' | sort | xargs sha256sum >$O/chain.sha256
for cap in 1 8 32 128; do "$G" -u $L/ik6.py $O bench "$cap" single >"$O/bench_$cap.log" 2>&1; done
for mode in kin full detour; do "$G" -u $L/extra.py $O "$mode" >"$O/extra_$mode.log" 2>&1; done
python3 -u $L/explain.py $O >$O/explain.log 2>&1
g++ -shared -O3 -fPIC $F/strip.cpp -o $O/strip.so
sha256sum -c $O/chain.sha256 --quiet
python3 -u $L/audit6.py $O >$O/safety.log 2>&1
sha256sum $O/{bundle.json,safety.json,F0.usda,F1.usda} $L/physical6.py >$O/phys.sha256
cat $O/safety.log
```

事后诊断不参与抓姿选择。原运行在物理结束后补做以下优化器对照，亦可提前离线完成。reseed.py 依赖原 FK 第 60 行的两个分支，若本次重跑未保留两支，请用对应原始 bench1.npz 单独复核。

```bash
for mode in full self kin; do "$G" -u $L/reseed.py $O 8 "$mode" >"$O/reseed8_$mode.log" 2>&1; done
"$G" -u $L/reseed.py $O 1 full >$O/reseed1_full.log 2>&1
"$G" -u $L/known.py $O >$O/known.log 2>&1
for cap in 8 1; do "$G" -u $L/early.py $O "$cap" >"$O/early$cap.log" 2>&1; done
```

## 物理与归档

复核安全日志及 bundle。原包仅含 C02/C06 移走目标的跟踪段、自研 F1_34、cu C08 和 cu F1_34。重新生成发生否决时保留否决，不要补选其他在线排名。下面只适用于本机已核实无残留 Isaac 和 GPU 求解进程，单次 CPU 物理、GPU 0 渲染。原运行约四分钟含启动。长批按 AGENTS.md 另行确认。

```bash
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit |python.*isaac|cu[Rr]obo'
sha256sum -c $O/phys.sha256
systemd-run --user --scope -p MemoryMax=3400M "$E/env_isaaclab/bin/python" $L/physical6.py \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group shelf --bundle-json $O/bundle.json --out-json $O/physical.json >$O/isaac.log 2>&1
U=$(echo $E/env_isaaclab/lib/python3.10/site-packages/isaacsim/extscache/omni.usd.libs-*)
PYTHONPATH=$U LD_LIBRARY_PATH=$U/bin "$E/env_isaaclab/bin/python" $L/usd_read.py $O >$O/drive.log 2>&1
for task in measure components grip review; do python3 -u $L/$task.py $O >"$O/$task.log" 2>&1; done
"$E/env_edgegrasp/bin/python" $L/view.py $O
find "$O" "$L" mobile_manipulator/planning/curobo_batch_ik.py -type f ! -name manifest.sha256 ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >"$O/manifest.sha256"
sha256sum -c "$O/manifest.sha256" --quiet
```
