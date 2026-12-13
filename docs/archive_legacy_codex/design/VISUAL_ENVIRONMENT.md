# 视觉环境基线（C2.5）

2026-09-30 审计结论：**VISUAL ENVIRONMENT BASELINE = PASS；C2.5 = PASS**。

后续 Occlusion Scene 和 RL 应以当前 `tabletop40`、`real_intrinsics` + `real-intrinsics` 推荐观察姿态、现有灯光/材质、RTX `performance` preset、无人工 sensor noise 为初始基线。`sim_default` 继续作为 C1 regression baseline；Camera 全局默认不变。本轮未创建 Occlusion Scene，也未修改模型、控制、相机参数、观察姿态、场景几何、目标 pose 或接触参数。

## Lighting baseline

实际遍历运行时 USD stage（包括 instance proxies），只有 **1 个 light prim**：

| 项目 | 运行时结果 |
| --- | --- |
| Prim / 类型 | `/World/Light` / `DistantLight` |
| 来源 | `launch/mobile_manipulator_gui.py::Demo.__init__` 显式创建，当前匿名 World layer author |
| World position / orientation | `(0,0,0)` m / identity quaternion wxyz=`(1,0,0,0)` |
| 光线方向 | 无穷远平行光，局部 −Z；identity 下朝 world −Z；位置不影响光照 |
| Intensity / exposure | `3000` / `0` |
| Color | `(1,1,1)` |
| Color temperature | `6500 K`，`enableColorTemperature=false`，未启用 |
| Angle / normalize | `0.53°` / `false` |

没有额外 stage 默认 DomeLight、DistantLight 或其他 light prim。`/rtx/useViewLightingMode=false`，没有开启 viewport camera/default lighting。另有 `/rtx/sceneDb/ambientLightIntensity=1.0`，来源是已有 Isaac Lab `performance` preset：它是渲染器环境光设置，不是第二个 light prim，必须与上面的灯一并保留。

实际 RGB 中桌面和 cube 清楚，未见明显过曝、极暗区域或异常阴影。保留现状，不重做光照，也不新增 lighting config；目前只有一处明确创建，集中配置没有实际收益。

## Material baseline

区分 visual shader 和 physics/contact 属性。Isaac Lab cuboid spawner 会把两者 author 到同一个 USD Material prim，但它们仍是不同用途的参数。

| 对象 | Visual material | Physics/contact material |
| --- | --- | --- |
| Table top + 四腿 | `UsdPreviewSurface`；diffuse=`(0.48,0.32,0.18)`；roughness=`0.5`，metallic=`0`，opacity=`1`，emissive=`(0,0,0)` | 各自 `geometry/material` 上 `UsdPhysics.MaterialAPI`；static/dynamic friction=`0.5/0.5`，restitution=`0`；combine=`average` |
| Target cube | `UsdPreviewSurface`；diffuse=`(0.85,0.12,0.06)`；其余同 table | `/World/Scene/Target/geometry/material`；friction=`0.5/0.5`，restitution=`0`；combine=`average` |
| Ground | `/World/Looks/visual_material`，`UsdPreviewSurface`，diffuse=`(0.5,0.5,0.5)`；其余未显式 author，继承 shader 默认 | 实际 enabled Plane collider 使用 `/physicsScene/defaultMaterial`：friction=`0.5/0.5`，restitution=`0`，combine=`average` |

Table/target 材质绑定到各自 `geometry/mesh`。Ground visual mesh `/World/Ground/geom` 的 collision 关闭，唯一 enabled collider 是 `/World/Ground/collisionPlane`。GroundPlane 构造时还创建了 `/World/Physics_Materials/physics_material`（friction=`0.5/0.5`，restitution≈`0.8`），但它不是该 Plane 的实际 PhysX material；不能把存在但未生效的 material 当作当前接触参数。实际 Plane 的 material path 由 PhysX runtime 查询确认。

轮子继续使用 `/World/Materials/PlanarWheelSupport`，friction=`0/0`、restitution=`0`、friction combine=`min`，ground–wheel 有效切向摩擦为 0，沿用已冻结 support abstraction。本轮只读取并记录，未改 C2 抓取或其他接触配置。

## Renderer baseline

本机 Isaac Sim 4.5.0 / Isaac Lab 2.1.1，runtime settings：

| 设置 | 读回 |
| --- | --- |
| `/rtx/rendermode` | `RaytracedLighting`（RTX Real-Time） |
| Launcher preset | `performance` |
| AA / DLSS | `/rtx/post/aa/op=3`（DLSS）；`/rtx/post/dlss/execMode=0`（Performance） |
| Shadows | `true` |
| Indirect diffuse / AO / reflections / translucency | 均 `false` |
| DLSS frame generation / DL denoiser | 均 `false` |
| Tonemap | `op=6`，filmIso=`100`，cameraShutter=`50`，fNumber=`5` |
| Auto exposure histogram | `/rtx/post/histogram/enabled=false` |
| Ambient / view lighting | `1.0` / `false` |

GUI、Camera mission 和 C1 diagnostic 都运行同一 `launch/mobile_manipulator_gui.py::Demo`，显式默认同一 `performance` preset。启用相机时 AppLauncher 加载 `isaaclab.python.rendering.kit`；未启用相机时 experience 不同，但已有显式 preset 和同一 Demo 场景创建路径保持上述相关设置一致。当前运行同时存在主 Perspective viewport 与已有 Wrist Camera Preview，共用 stage；没有为 preview 创建灯或另选 renderer。本轮未分别重新运行所有入口，仅做共享入口代码审计及带 preview 的 runtime 读回。

无需切换 RTX/Path Tracing、DLSS 或 quality preset。输出为 640×480；日志中的 DLSS 低内部输入分辨率调整提示不改变 sensor 输出 shape。既有 Kit Documents 目录及 neuraylib 目录报错仍出现，本轮未修改用户环境，最终采集完成且没有 PhysX fatal 或 Camera 输出失败。

## RGB baseline

C2.5 当时执行旧入口 `02_wrist_camera_rgbd.py --camera-profile real_intrinsics --camera-preview`，沿用 `tabletop40` 和推荐观察姿态 `[-4,-94,-2.6,-0.5,34,-2.3]°`。该入口现已更名为 `02_ground_truth_grasp_rgbd.py` 并执行 RGB-D 真值抓取；以下历史证据保持原样。主证据为 [RGB](../../generated/evidence/wrist_camera_rgbd/20260930_134443_551464/rgb_initial.png) 与 [camera_info.json](../../generated/evidence/wrist_camera_rgbd/20260930_134443_551464/camera_info.json)，完整采集 home、观察、腕部小动作、返回 home。

观察帧为 640×480 RGB uint8。桌面、桌腿和完整红色 cube 可辨，阴影合理，无明显过曝/欠曝，无 wrist/gripper 异常黑块遮挡目标。RGB channel 范围为 `14–243`，全黑/全白像素均为 0；cube projected bounds≈`[277.17,64.02,321.59,117.66] px`，最小边缘余量≈`64.02 px`。画面属于清晰工程仿真，不以摄影真实性为验收目标。

单实例成功补采的 mission 为 `generated/evidence/wrist_camera_rgbd/20260930_135341_563817/`，runtime/连续帧证据见 [runtime_audit.json](../../generated/evidence/visual_environment/c25/runtime_audit.json)、[analysis.json](../../generated/evidence/visual_environment/c25/analysis.json) 和 `steady_frames.npz`。同一观察采集时刻的重启对照：RGB 平均绝对差≈`0.03235`（8-bit channel 值），raw Depth 完全一致。30 个连续新帧的最大相邻 RGB MAE≈`0.155`，最大相邻 Depth MAE≈`0.000098 m`；相机 world position 在该 1 simulation second 内的 x/y/z range≈`[0.812,0.0684,0.000417] mm`，存在正常物理微动。

这里 deterministic 指固定场景/视觉配置、无随机扰动、输出稳定可重复；不保证 GPU temporal rendering 和尚有微动物理状态下的 RGB 逐字节相等。没有为了追求字节相等切换 renderer 或禁用 DLSS。

## Depth baseline

输出继续为 **`distance_to_image_plane`**：ROS optical frame 的 Z-depth，float32，单位 m；不是 Euclidean range 或 D435/D435i 硬件 depth encoding。Clipping range=`0.02–10 m`，`depth_clipping_behavior='none'`；原始 depth 不做无效值替换或人为裁切。

观察帧有效像素 `307200/307200`，范围≈`0.131176–6.356067 m`，NaN、±Inf、0 均为 0。该姿态所有视线均命中场景几何，没有本帧无命中样本或 near/far clipping 异常；不声称本轮专门验证了超出 clipping 的场景。接口继续保留 no-hit/far 的 Inf 语义，depth PNG 仅是显示映射，NPY 保留原始米制值。

示例像素：cube 正面 `(299,90)`≈`0.703457 m`；table `(400,90)`≈`0.853288 m`；ground `(500,450)`≈`0.802155 m`。cube 左边缘第 90 行从 x=276 的 table≈`0.823174 m` 跳到 x=277 的 cube≈`0.702145 m`，边界连续可辨，没有 dropout 或噪声晕圈。全局最小值约 0.131 m 对应画面下沿少量近处机器人几何，不表示 table/cube 距离异常；没有遮挡目标。

**ARTIFICIAL DEPTH NOISE = OFF**。

## Current noise state 与未来原则

对 `mobile_manipulator/`、`launch/`、`tools/`、`tests/` 的 Python 实现搜索并阅读 sensor、capture 和 scene 路径，未发现 RGB noise、brightness perturbation、Gaussian noise、depth Gaussian noise、dropout、invalid pixel injection、附加 depth quantization 或 domain randomization。RGB uint8、depth float32 是既有输出格式，不是新增 sensor noise。`arm_state.py` 中的 float32 quantization 注释描述控制状态数值精度，与视觉噪声无关。

**VISUAL NOISE BASELINE = CLEAN / DETERMINISTIC**。

未来只按以下边界扩展：

```text
Clean sensor output
        ↓
optional perturbation / preprocessing
        ↓
task observation
```

可选扰动应在 task observation 侧明确启用、配置并记录 seed，保留原始 clean RGB/Depth 以便复核。不要污染 `WristCamera` 或原始 RGB/Depth 接口。本轮没有实现 noise pipeline、lighting randomization、RGB noise、Depth noise、D435/D435i high-fidelity noise 或 domain randomization。

## 运行安全与证据范围

本机严格单实例。每次启动前检查宿主进程；停止后确认进程完全退出。沙箱的进程列表不能证明宿主 GUI 已退出。

本轮早期错误地重叠启动了两个 Isaac Sim，已停止并确认退出；该次被中断的补采没有有效 runtime 审计结果，不用于验收。随后单实例补采脚本曾因 PhysX 查询接口写错而退出（`20260930_135146_900892` 的完整 mission 标记为 INCOMPLETE，只有已保存观察帧用于重启对照）；修正并确认宿主无残留后，最终单实例补采完成。审计 helper 及成功日志保存在 `generated/evidence/visual_environment/c25/`，只用于本轮取证，未接入 launch、sensor 或配置。其 table/target PhysX 查询使用父 Xform 得到空列表，不能代表材质缺失；实际 collider 绑定与材质属性由 USD `geometry/mesh` 和 scene spawner 审计确认，ground 使用实际 Plane 查询。

最终没有 Isaac Sim 残留。不进入 Occlusion Scene，不执行 commit/tag。

> v1.0 历史证据政策：本文旧 generated 路径对应的 raw output 已在仓库外 pre-v1.0 archive 保留，可按 manifest 原路径查找；归档 SHA-256 与保留结论见 [V1_0_RELEASE.md](../version_log/V1_0_RELEASE.md)。
