# 第七批命令

## 从 mobile_manipulator 根目录只读验档

```bash
git status -sb
git log -1 --oneline
git -C third_party/curobo rev-parse HEAD
hostname
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit |python.*isaac|cu[Rr]obo'
L=launch/experiments/exp10_batch7
P=launch/experiments/exp07_batch4
F=launch/experiments/exp08_batch5
S=launch/experiments/exp09_batch6
B=generated/experiments/exp07_batch4/20261221_155731_audit
H=generated/experiments/exp08_batch5/20261221_184550_fixed
X=generated/experiments/exp09_batch6/20261221_191848_backend
O=generated/experiments/exp10_batch7/20261222_100215_fixed
E=$HOME/miniconda3/envs
G=$E/env_curobo/bin/python
export PYTHONPATH=$PWD/third_party/curobo:$PWD:$PWD/$P:$PWD/$F:$PWD/$S
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mm5_mpl PYTHONDONTWRITEBYTECODE=1
sha256sum -c "$X/manifest.sha256" --quiet
sha256sum -c "$O/manifest.sha256" --quiet
sha256sum -c "$O/dependencies.sha256" --quiet
python3 $L/verify7.py $O
```

## 新建独立复算目录和离线对照

```bash
O=generated/experiments/exp10_batch7/$(date +%Y%m%d_%H%M%S)_replay
mkdir "$O" || exit 1
cp "$L/protocol.json" "$O/"
python3 $L/common7.py $O
sha256sum $O/{pool,static,inputs,history,protocol}.json >$O/frozen.sha256
g++ -shared -O3 -fPIC $F/strip.cpp -o $O/strip.so
python3 $L/tracking7.py $O old >$O/old_final.log 2>&1
python3 $L/filter7.py $O >$O/filter.log 2>&1
python3 $L/recheck7.py $O >$O/recheck_final.log 2>&1
python3 $L/held7.py $O >$O/held.log 2>&1
"$E/env_edgegrasp/bin/python" $L/view7.py $O
```

## 本机 RTX 2060 顺序离线求解

```bash
hostname
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit |python.*isaac|cu[Rr]obo'
sha256sum -c $O/frozen.sha256
for N in 1 4 8 32; do
  python3 -u $L/bench7.py $O cpu "$N" hard >$O/cpu$N.log 2>&1 || break
done
python3 -u $L/bench7.py $O cpu 4 mix >$O/cpu4mix.log 2>&1
for M in kin full; do
  for N in 1 4 8 32; do
    "$G" -u $L/bench7.py $O "$M" "$N" hard >$O/$M$N.log 2>&1 || break 2
  done
done
"$G" -u $L/bench7.py $O full 4 mix >$O/full4mix.log 2>&1
python3 $L/results7.py $O >$O/results.log 2>&1
"$G" -u $L/profile7.py $O >$O/profile.log 2>&1
sha256sum $L/positive7.py $X/bench1.npz $X/full8_slot.npz >$O/positive.sha256
"$G" -u $L/positive7.py $O >$O/positive.log 2>&1
python3 $L/branch7.py $O >$O/branch.log 2>&1
```

## 原单实例诊断命令，仅复现隔离环境中的保护中止

先核实无 Isaac 或离线求解进程。原配置在 FF_C02 展开时中止，不得移除保护或跳过前置条件单独执行有目标幕。

```bash
hostname
nvidia-smi
free -h
df -h .
ps -eo pid,comm,args | grep -Ei 'isaaclab|isaacsim| kit |python.*isaac|cu[Rr]obo'
python3 $L/stage7.py $O
sha256sum $L/{phys7,guard7,stage7}.py $O/phys/{drive,bundle}.json >$O/drive.sha256
sha256sum -c $O/{frozen,drive}.sha256
systemd-run --user --scope -p MemoryMax=3400M "$E/env_isaaclab/bin/python" $L/phys7.py \
  --headless --device cpu --render-gpu 0 --rendering_mode performance \
  --scene-group shelf --bundle-json $O/phys/bundle.json --out-json $O/phys/physical.json >$O/phys/isaac.log 2>&1
```

## 对同一中止结果离线归档

```bash
python3 $L/tracking7.py $O $O/phys new >$O/new_final.log 2>&1
python3 $L/diagnose7.py $O >$O/diagnose.log 2>&1
python3 $L/verify7.py $O >$O/verify.log
find "$B/observed" "$H/inputs" "$H/sections.json" "$P" "$F" "$S" mobile_manipulator/planning mobile_manipulator/tasks/grasp_executor_6dof.py mobile_manipulator/sim/runtime.py -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >"$O/dependencies.sha256"
find "$O" "$L" -type f ! -name manifest.sha256 ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >"$O/manifest.sha256"
sha256sum -c "$O/manifest.sha256" --quiet
```
