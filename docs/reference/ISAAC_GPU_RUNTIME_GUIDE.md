# Isaac GPU 启动与分层排查

适用：本项目 Isaac Sim 4.5 / Isaac Lab v2.1.1；2026-12-07 双 RTX 3070 Ti。实际结果和失败记录见 [阶段验收](../archive_legacy_codex/version_log/FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)。不把当前设备编号推广为其他机器的默认编号。

## 设备分别控制什么

| 层 | 含义与检查 |
|---|---|
| NVIDIA driver / NVML | 内核驱动与用户态管理库必须兼容；`nvidia-smi` 正常不等于 Isaac 全部可用 |
| PyTorch CUDA | `cuda:N` 是进程可见计算设备；受 CUDA_VISIBLE_DEVICES 影响；torch.version.cuda 是构建运行时版本 |
| PhysX / SimulationContext | `SimulationCfg(device=args.device)` 决定 CPU/GPU Physics 和状态张量设备；本项目原先就正确传递 |
| RTX / Vulkan | 场景、相机及 GUI 渲染用 GPU；CPU Physics 仍需正常 GPU 渲染；Kit GPU 表的 Active、PCI/显示与编号需一起核对 |
| 显示设备 | 此服务器 PCI 67:00.0 / GPU 1 接活动显示；不是所有机器都应使用 GPU 1 |
| multiGpu | RTX 多卡渲染开关，不是 PhysX device，不合并两张卡的显存，也不关闭 IOMMU |

当前驱动为 580.196.07；nvidia-smi 的 CUDA 13.0 是驱动支持能力，torch 2.7.0+cu128 的构建 CUDA 是 12.8，二者不能混写成安装了同一种 CUDA toolkit。

## 项目最小改动与参数优先级

GUI、Mission01/02 和独立诊断都使用 `mobile_manipulator/config/launch_device.py`。没有修改第三方 AppLauncher，也没有改 SimulationCfg 的物理调参。

1. 物理 `--device` 覆盖现有 simulation.yaml 默认 cpu，原样传给实际 SimulationCfg；不自动改 CUDA_VISIBLE_DEVICES。
2. 新增 `--render-gpu N` 为可选非负整数，通过 `--/renderer/activeGpu=N` 传给 Kit；不写死 GPU 1，不改变物理 device。YAML 数据结构不变，避免引入新的机器相关默认值。
3. 未指定 render-gpu 时，已有 Kit activeGpu 优先；均未指定时保留 AppLauncher 默认选择。Lab 2.1.1 `_resolve_device_settings` 会根据 device 同时写 active_gpu/physics_gpu，CPU 情况下 device_id 默认 0，因此多 GPU CPU Physics 也应显式指定渲染卡。
4. 已有 kit_args 原字符串保留，仅缺省追加渲染选择和 multiGpu=false；同一参数重复、格式错误、render-gpu 与 Kit activeGpu 冲突在创建 App 前报错，不悄悄按出现顺序覆盖。显式 multiGpu=true 保留，但本轮未验多卡渲染。
5. GUI 保留原 AppLauncher(multi_gpu=False)；公共层显式 Kit false 消除上层默认/experience 歧义。Mission 的框架参数交给同一 GUI 解析，不各自再配置设备。
6. `LAUNCH_REQUEST` 是请求，`LAUNCH_RUNTIME` 是实际 Kit settings 和 SimulationContext 读回。`/physics/cudaDevice` 在 CPU 模式可能仍保留 GPU 上下文编号，不能据此否定 CPU Physics；须结合 sim.device 和刚体张量设备。

本地 Lab `_resolve_kit_args` 使用 `str.split()`，不是 shell/shlex。外层 `--kit_args="... ..."` 必须作为一个参数传给 Python；内部含空格的复杂引用路径不因本模块得到新的解析支持。启动日志显示最终字符串。

## 先检查宿主，再启动一个实例

```bash
conda activate env_isaaclab
nvidia-smi
nvidia-smi --query-gpu=index,name,pci.bus_id,display_active,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits
cat /proc/driver/nvidia/version
free -h
swapon --show
printenv CUDA_VISIBLE_DEVICES
ps -eo pid,comm,args | grep -E 'python|kit|isaacsim'
findmnt -T /home/xiangchen
journalctl -k -b --no-pager | grep -Ei 'NVRM|Xid|oom|out of memory|I/O error|EXT4-fs error'
```

Codex 需在宿主进程空间检查；沙箱看到的只读 bind mount 不能据此判断系统盘只读。不要因 grep 匹配自身命令或系统 Python 服务而误杀进程。出现 mismatch 时比较内核版本与 NVML，交用户/管理员处理；不要自动重启或安装驱动。不要在当前进程使用 CUDA_VISIBLE_DEVICES 掩盖设备问题。

## 独立运行环境诊断

每次只执行一条，默认 120 步 dt=0.01 s，自动退出。先确认没有现有 Isaac：

```bash
cd ~/isaac/projects/mobile_manipulator
# 双 3070 Ti GUI，渲染与 Physics 均 GPU 1
python tools/diagnostics/check_isaac_runtime.py --device cuda:1 --render-gpu 1
# 同一显示 GPU，CPU Physics
python tools/diagnostics/check_isaac_runtime.py --device cpu --render-gpu 1
# Headless GPU Physics
python tools/diagnostics/check_isaac_runtime.py --headless --device cuda:1 --render-gpu 1
```

工具不加载机器人、相机、任务或 PPO；生成一个有质量和碰撞的方块，测量真实 Z 下降及地面稳定高度。空场景“循环走完”不能冒充刚体动力学。报告包含请求/实际设备、张量 device、初末 Z、全部采样和退出码；默认存于 generated/evidence/isaac_runtime。`--steps` 限 60–1200，`--run-dir` 可选，已有 report.json 的目录拒绝覆盖。

有界保存日志示例（bash，选择新的结果目录）：

```bash
run_dir=generated/evidence/isaac_runtime/manual_gui_gpu
mkdir -p "$run_dir"
timeout --signal=INT --kill-after=15s 180s python -u tools/diagnostics/check_isaac_runtime.py --device cuda:1 --render-gpu 1 --run-dir "$run_dir" > "$run_dir/run.log" 2>&1
runtime_exit=$?
printf '%s\n' "$runtime_exit" > "$run_dir/exit_code.txt"
```

工具外层只有普通 Python 监督进程，内层仅一个 Isaac 实例。默认 Kit fast shutdown 可能直接终止 Python，故在 close 前写物理结果，外层在子进程退出后核对真实退出码并输出 FINAL PASS/FAIL。不是创建第二个仿真。诊断试验曾禁用 fast shutdown：close 返回且内部 PASS 后进程仍 139；该失败已保留，最终实现恢复默认退出方式。不要仅凭日志中的 PASS 忽略退出码、close_requested 或 application_closed。外部超时/信号与宿主残留检查仍须单独核实。

## 黑屏/无响应按层定位

1. 驱动/NVML、系统内存/磁盘、已有进程正常后，先做很小的 PyTorch CUDA 运算；该 PASS 不证明 Vulkan GUI 可呈现。
2. 运行独立诊断并比较 AppLauncher 前/后、SimulationContext 前/后、Reset、首次步进。GUI 失败而 headless 成功说明差异与 GUI/渲染路径有关，但不能直接认定 GPU 损坏。
3. 核对日志 GPU 表、activeGpu、实际 Physics device。不同 GPU 的计算、呈现和显存分别判断，不能把两张 8 GB 当作 16 GB。
4. `Waiting for RtPso async group async compilation` 表示正在等待 RTX pipeline 编译；驱动/缓存变化可能增加等待，但仅凭该行不能确诊唯一根因。结合后续进度、资源与有界时限，不循环盲启，也不自动删缓存。
5. 独立诊断通过后才加载 empty，再加载机器人相机、50 cm 场景和已有 40 cm 抓取。机器人失败与最小环境失败分别记录，不通过修改安全/物理参数绕过。
6. IOMMU 信息结合实际 Kit 日志；仅有 DMAR ACPI 表或解析报错不足以判断启用。不得自动改 BIOS/GRUB。

Kit 日志默认在 `~/miniconda3/envs/env_isaaclab/lib/python3.10/site-packages/omni/logs/Kit/Isaac-Sim/4.5/`。终端 traceback 未必完整进入 Kit 文件，因此两者都保存。可用 `tail -n 100 run.log` 和 `rg -n 'LAUNCH_|RUNTIME|Error|Traceback|RtPso|IOMMU' run.log` 查看，截图用系统图片查看器打开 PNG，原始深度 NPY 为米制光轴 Z 而非着色图。

## 本次恢复事实与边界

用户确认服务器重启后内核驱动/NVML 一致，两卡 CUDA 运算 PASS；临时脚本 A（GUI GPU1）、B（GUI CPU）、C（headless GPU1）正常。用户进一步确认显式 `--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1` 后，empty、50 cm RGB-D、Mission02 正常。这些属于用户人工证据。

本轮自动验证结果另列阶段报告，不能把人工确认或旧日志改成新的自动 PASS。历史笔记本超时及服务器此前黑屏的唯一根因仍未确定；shader 编译、设备选择、临时启动状态均为可能因素。没有修改驱动/依赖、环境变量、Foundation 参数或第三方源码。CPU/GPU 算法全回归、所有硬件组合、多 GPU 渲染、50 cm 全抓取构型不属于本轮验收。
