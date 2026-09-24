# beta2-contact diagnostic（2026-09-24）

**结论：重复地面确实存在；但仅去掉重复碰撞不足以恢复 pure yaw。相同单地面条件下，把四轮的有效切向摩擦从 0.5 降为 0，可恢复 ±yaw 和 ±x/±y，且法向支撑正常。当前 fixed-cylinder wheel friction 与 ideal planar velocity abstraction 不兼容。**

本轮只有独立测试场景的 runtime override。没有改正式 collisionfix USD、控制器、质量/惯量、wheel joints、xArm 或地面材质；所有实验的保护哈希检查通过。没有将候选配置晋升为正式 beta2，也没有进入 G2。

## 1. 两个地面不是同一 shape 的两个名字

原始场景的 hierarchy：

```text
/World/Ground                         Xform
├── geom                             Mesh + PhysicsCollisionAPI，enabled=true
└── collisionPlane                   Plane + PhysicsCollisionAPI，enabled=true
```

两个 prim 都没有 RigidBodyAPI，PhysX 将其创建为各自的静态 actor。运行时统计明确为 **2 static rigids、1 triangle mesh shape、1 plane shape**。接触报告在同一 stage 内分别返回：

| Ground shape | collider handle | actor handle | actor owner |
| --- | ---: | ---: | --- |
| geom | 50945 | 50945 | /World/Ground/geom |
| collisionPlane | 51201 | 51201 | /World/Ground/collisionPlane |

这些是该次运行的 stage-scoped API handle，不是导出的 C++ PxShape 指针；不同运行不能只靠数值比较。两个 shape 同时与相同轮子产生独立 contact points / friction anchors，并有独立冲量记录。结合运行时 shape/actor 统计，可确认是 **两个真实同时工作的重叠 collider**，不是仅凭路径作判断。

诊断 single-ground 场景只设置 `Ground/geom.physics:collisionEnabled=false`，保留原 Plane。之后所有 wheel-ground 接触只来自 `collisionPlane`。禁用后 PhysX 的注册对象统计仍保留 mesh/actor，不能把“注册数”当作“正在参与接触的数量”；实际参与接触的地面 shape 已为一个。

本机 `isaacsim.core.api/objects/ground_plane.py` 调用 `addGroundPlane()` 后，又将 `/geom` 包装为 `SingleGeometryPrim(..., collision=True)`，与观察到的双 collider 一致。本轮只在诊断场景禁用 mesh，没修改 SDK 或正式场景代码。射线查询未返回有效命中，未用它作为结论依据。

## 2. 材质与有效接触对摩擦

轮子和地面 collider 没有直接绑定有效的 Physics Material；PhysX 的 `get_materials_paths()`、articulation shape material tensor 与 contact material IDs 都确认实际使用 `/physicsScene/defaultMaterial`。USD 中继承到的 visual material 不等于 physics material；不能据此推断摩擦。

原始 scene default 是 Lab 在场景中 author 的：static=0.5、dynamic=0.5、restitution=0、friction/restitution combine=average。它不是从实车测出的轮胎参数。GroundPlane 创建过另一个材质对象，但并不是接触报告最终使用的材质。

| 同一单地面下的组别 | 四轮 static/dynamic | ground static/dynamic | 轮 friction combine | **有效 pair static/dynamic** |
| --- | --- | --- | --- | --- |
| A 原参数 | 0.5 / 0.5 | 0.5 / 0.5 | average | **0.5 / 0.5** |
| B 有效零摩擦 | 0 / 0 | 不变 | min | **0 / 0** |
| C 有效低摩擦 | 0.05 / 0.05 | 不变 | min | **0.05 / 0.05** |

恢复系数始终为 0，restitution combine 始终 average。B/C 只给四个 support Cylinder 绑定临时材质；chassis、arm、gripper、ground 材质不变。

**合成方式也是显式记录的诊断差异：** 若轮子=0 而仍用 average，ground=0.5 会得到 pair=0.25，不能称为有效零摩擦。PhysX 用双方优先级较高的 combine mode；min 高于 average，所以只改变轮材质就可获得真正的 0/.05 接触对。有效值来自运行时材质确认加官方合成规则计算，API 没有另外暴露一个 pair-mu 查询。[PhysX PxCombineMode 官方说明](https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_combine_mode.html)

## 3. Pure yaw 与平移回归

CPU、dt=1/120 s。每次先零指令落地 240 steps，再 ±0.4 rad/s 各运行 240 steps / 2 s；保持 xArm 原 position targets。每个测量段前独立恢复初始状态。实际速度在 physics step 后采样，写入后的 pre-step wz 已从 PhysX 直接读回。

| 条件 | +yaw 平均实际 wz | −yaw 平均实际 wz | 2 s yaw 变化 + / − |
| --- | ---: | ---: | --- |
| 原始双地面、原摩擦 | -0.00307 | +0.00340 | +0.0369° / -0.0292° |
| 单地面、原摩擦 0.5 | +0.01483 | -0.00790 | +0.2782° / -0.1397° |
| 单地面、有效摩擦 0 | **+0.39985** | **-0.39985** | **+45.7963° / -45.8442°** |
| 单地面、有效摩擦 0.05 | +0.35707 | -0.35694 | +40.3276° / -40.3774° |

wz 单位为 rad/s。前两组近乎锁住；低摩擦组恢复方向，但 yaw 速度仍比目标低约 11%。零摩擦最符合当前名义速度接口。原始条件下极小的 post-step 速度符号与最终极小姿态变化可不一致，不能把这些接近零的抖动当作有效转动。

| 回归输入 | 有效摩擦 0：平均实际 | 有效摩擦 0.05：平均实际 |
| --- | ---: | ---: |
| vx=+0.2 | +0.200000 m/s | +0.195923 m/s |
| vx=-0.2 | -0.200000 m/s | -0.195929 m/s |
| vy=+0.2 | +0.200000 m/s | +0.195914 m/s |
| vy=-0.2 | -0.200000 m/s | -0.195914 m/s |

组合 [0.15,0.10,0.25] 的实际平均 body 速度：原双地面约 [0.10992,0.06972,0.19588]；单地面原摩擦约 [0.11688,0.07568,0.18986]；零摩擦约 [0.15023,0.09970,0.24991]；低摩擦约 [0.14688,0.09763,0.24554]。

## 4. 法向支撑与摩擦冲量

使用本机官方 `get_full_contact_report()`，读取接触点 normal impulse 和 friction-anchor impulse。表中的 Jt 为各锚点切向冲量模长之和，不是合向量模长；Jz 是关于 root 原点的切向角冲量。

| 单地面 +yaw | 平均 Jn (N·s/step) | 平均 Σ|Jt| (N·s/step) | 平均 friction Jz (N·m·s/step) |
| --- | ---: | ---: | ---: |
| 原摩擦 | 2.32990 | 1.16340 | -0.32449 |
| 零摩擦 | **2.32988** | **0** | **0** |
| 低摩擦 | 2.32988 | 0.11649 | -0.03440 |

`28.5 × 9.81 / 120 ≈ 2.329875 N·s/step`，与法向冲量吻合。零切向摩擦没有取消法向碰撞或重力支撑。

零/低摩擦运动段四轮接触覆盖率均为 100%。root z 稳定在约 -0.000264 m。零摩擦运动段最大 roll/pitch 约 0.000022°/0.000150°，低摩擦约 0.000026°/0.000162°；这些是数值记录，不代表实车精度。计入每次落地，最大 pitch 分别约 0.00591°/0.00979°，z 最大变化约 30.28/30.27 mm，属于从 30 mm 初始 placement 落地。全程 arm 最大偏差分别约 1.183°/1.192°，保持 gate 通过。

没有倾覆、NaN/Inf、solver/articulation error 或 PhysX Error/Fatal。原始双地面仍有 `PxShape::getMaterialFromInternalFaceIndex` Warning；单地面三组该警告均未出现。Kit Documents 目录 Error 单独保留。

## 5. 为什么 combined 能转

相同单地面、原摩擦下，pure +yaw 的平均摩擦角冲量约 **-0.32449 N·m·s/step**；combined 时约 **-0.08872**，抵抗 yaw 的角冲量明显减小，而实际 yaw 从近零变为约 0.18986 rad/s。

这与“平移引起切向滑移，原地摩擦锁定减弱，yaw 得以保留”一致，**但 static→sliding 的状态转换仍标为 strong inference**：本机 full contact report 没有直接提供静摩擦/滑动模式标志。当前 μs=μd=0.5，也不能解释成“切换到了较小的动摩擦系数”；接触速度方向和摩擦力矩分配的变化更符合现有证据。

可以确认的是：在固定单地面等其他条件不变时，wheel-only 摩擦 A/B 已建立因果证据，**当前固定圆柱轮的切向摩擦是 pure-yaw failure 的主要原因**。双地面是另一个需要清理的问题，但不是唯一原因。

## 6. 推荐与复现

推荐下一轮正式候选为：**一个有效 ground collider + 四轮有效切向摩擦 0**，供 nominal ideal planar 控制使用。优先放入独立的 **scene runtime configuration**：场景知道所采用的接触抽象，也能保证 ground 唯一；PlanarBaseController 继续只负责命令与坐标转换。不要把材质副作用藏进 controller.apply()，也不要把这种任务抽象混入通用 collisionfix 资产。若以后需要独立分发，可另导出 planar USD variant；本轮没有创建或替换正式 simulation asset。

脚本：`scripts/diagnose_beta2_contact.py`。在 env_isaaclab 中运行：

```bash
python scripts/diagnose_beta2_contact.py --ground original --friction original --headless
python scripts/diagnose_beta2_contact.py --ground single --friction original --headless
python scripts/diagnose_beta2_contact.py --ground single --friction zero --headless
python scripts/diagnose_beta2_contact.py --ground single --friction low --headless
```

日志按相同 `<ground>_<friction>.log` 保存到 `generated/beta2_contact/` 后，运行 `python scripts/summarize_beta2_contact.py` 汇总。目录中有逐场景 schema/material/runtime audit、逐测试 JSON/NPZ、完整 contact points / friction anchors 及日志。

总报告：[generated/beta2_contact/contact_diagnostic_summary.json](generated/beta2_contact/contact_diagnostic_summary.json)。原 beta2 acceptance 不被覆盖或改成 PASS；正式采用候选配置并重跑完整 beta2 验收属于下一轮。本轮到此停止。
