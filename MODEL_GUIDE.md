# 从 URDF 看懂本项目的 Isaac Sim 模型

这份说明只解释本项目。现在使用的正式模型是 **`assets/mobile_manipulator_v02_collisionfix.usd`**：它已通过机械臂保持姿态时的平地静态测试，底盘运动控制还没有实现。

**URDF 没有被抛弃，只是多了一步“翻译”。**

你熟悉的 URDF 负责描述机器人有哪些 link、怎样连接、长什么样、质量和碰撞是什么。Isaac 的 importer 把这些描述转换成 USD；Isaac Sim 加载 USD 后，由 **PhysX 物理引擎**计算重力、关节运动和地面接触。项目用 Isaac Lab 的 Python 脚本创建场景、加载机器人、运行和记录测试；这里用 Isaac Lab 不代表在做 RL。

```text
项目内 Xacro → v0.2 URDF → Isaac 专用 URDF
                                   ↓ importer，合并 fixed joints
                              merged USD
                                   ↓ 修复五个支撑碰撞的设置
                         collisionfix USD（正式使用）
                                   ↓ 加入地面、灯光并运行
                              PhysX 计算运动
```

“Isaac 专用 URDF”主要把 mesh 文件路径改为 importer 能找到的路径。ROS 原工程没有被修改。

**界面里的这些名字，可以这样对应 URDF。**

| Isaac 中的概念 | 用 URDF 的经验理解 |
| --- | --- |
| Stage | 当前打开的完整场景，包含机器人、地面、灯光等 |
| Prim | 场景树里的一个节点；可能是坐标系、几何、关节等，不一定是 link |
| Xform / frame | 保存位置和朝向的坐标节点，类似只用于定位的 link |
| Rigid body | PhysX 真正按质量、惯量计算运动的刚体 |
| Collider | 真正参与接触计算的形状，对应 URDF collision 的用途 |
| Joint / articulation | 关节，以及由关节连起来的一整套机器人动力学结构 |
| Drive | 关节上的驱动设置，例如让关节尽量保持目标角度 |
| Schema / API | 节点的功能声明，例如 CollisionAPI 表示该节点具有碰撞功能 |

所以，**看见一个轮子，只能证明它的外观被加载了；能不能承重，还要看物理碰撞是否生效。** 同样，一个相机坐标系可以保留名字和位姿，却不需要有独立质量。

**v0.2 的改进，主要解决了三个问题。**

1. **URDF 的质量不够。** 原声明总质量约 15.66 kg，实车是 28.5 kg。我们保留 xArm、夹爪、车轮和传感器原有质量，把差额集中到 `base_link`，并按简化长方体重新计算底盘惯量。主底盘碰撞改成 box；轮子保留 cylinder 并修正朝向。外观 mesh 保持不变。

2. **一个 URDF link 不应总是一个独立刚体。** 不合并 fixed joints 时，相机、光学、TCP 等没有 inertial 的 link 被创建为独立刚体，产生默认或推导质量，实际总质量变成约 38.67 kg。启用 `merge_fixed_joints=True` 后，固定连接的部件由同一个刚体承担动力学计算，实际总质量回到约 28.500002 kg。

   模型仍有原来的 link/frame 信息，但只剩 **13 个物理刚体**：1 个底盘总成、6 个机械臂活动刚体、6 个夹爪活动刚体。12 个运动关节全部保留，轮心、TCP、相机等坐标节点也都保留，只是部分场景路径改变了。例如轮子随底盘一起运动，不必单独计算一套刚体状态。

3. **碰撞几何存在，但支撑没有生效。** 导入器把碰撞放进一个“合并 mesh 碰撞”的集合，而底盘 box 和轮子 cylinder 是 primitive（基本几何体），不是 mesh。本机 A/B 实验确认：这种配置下它们会穿地；给 primitive 直接启用 CollisionAPI 后才正常落地。

   因此正式导入流程增加了明确的后处理：只把 **1 个底盘 Cube + 4 个轮子 Cylinder** 从合并集合中排除，再逐个启用碰撞，避免重复计算。没有加隐藏支撑，也没有重做机械臂碰撞。这就是文件名里 `collisionfix` 的含义。

**为什么 assets 里有这么多 USD？**

| 文件 | 用途 |
| --- | --- |
| `mobile_manipulator.usd` | v0.1，保留最初导入结果 |
| `mobile_manipulator_v02.usd` | 不合并 fixed joints 的对照，有额外质量问题 |
| `mobile_manipulator_v02_merged.usd` | 合并后的对照，质量正确，支撑碰撞尚未修复 |
| **`mobile_manipulator_v02_collisionfix.usd`** | **正式 v0.2 仿真入口** |

USD 可以引用其他 USD，并用一层小文件补充或覆盖设置。collisionfix 就是在 merged 模型上叠加碰撞修复，**不是重新复制一台机器人**。`assets/configuration/` 中的关联文件也是模型依赖，搬工程时应整体保留 `assets/`。

**最后的 C1/C2 到底验证了什么？**

C1 使用现有关节 drive 保持 reset 后的机械臂姿态，运行 1500 步（12.5 秒）。整车稳定，六关节最大偏差约 1.16°。这说明当前质量、惯量和支撑接触在该条件下可以正常工作。

C2 只关闭六个机械臂关节的保持：机械臂在重力下下垂并碰到地面，底盘仍未倾覆。这个对照说明，**模型能站稳和机械臂会保持姿态是两件事**。目前的保持只是测试用途，正式控制属于下一阶段。

当前仍是刚性底盘、固定车轮，没有悬挂和真实麦轮滚子；没有 vx/vy/wz 控制、RL 或 ROS 联动。通过平地静态测试，也不等于已验证所有机械臂姿态、碰撞场景或实车动力学。

想看正式模型，在项目目录运行：

```bash
conda activate env_isaaclab
python scripts/load_mobile_manipulator.py --v02-sim
```

参数细节和完整实验记录见 [README](README.md)；日常理解模型时，先记住上面的 URDF → 导入 → 碰撞后处理 → 仿真这条流程即可。
