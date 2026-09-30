# AGENTS.md

本文件定义 mobile_manipulator 项目的长期开发规则。
除非用户在当前任务中明确要求修改，否则默认遵守。

## 1. 文档规则

项目自建说明文档默认使用中文。

以下内容可以保留英文：
- API、类名、函数名、变量名
- 文件名
- CLI 命令
- JSON key
- frame / joint 名称
- 标准技术术语

已有中文文档继续使用中文。
新建项目文档不要默认写成英文。

项目根目录的项目说明文档只保留：

- README.md
- COMMAND.md

AGENTS.md 作为 Codex 项目规则文件保留在根目录。

其他项目文档统一放入：

docs/

其中：

docs/version_log/

专门保存开发历史、阶段记录和历史验收文档。

其他文档根据实际类型在 docs/ 下建立最少量的分类目录。
不要为了目录结构提前创建大量空目录。

移动文档后必须同步更新仓库内相关 Markdown 链接和路径引用。

---

## 2. 先检查现有实现

本机严格禁止同时运行多个 Isaac Sim 实例。启动前必须在宿主进程空间确认没有已有实例；停止后必须确认进程完全退出，才可启动下一次。沙箱内的进程检查或停止结果不能作为宿主 GUI 已退出的证据。

修改代码前先阅读相关代码和已有文档。

不要根据文件名、经验或假设直接重写已有功能。

如果代码与文档存在冲突：
先确认实际运行行为，再进行最小修改。

### COMMAND.md 与用户入口

COMMAND.md 只记录用户直接操作项目所需的命令，命令入口应位于 `launch/`。
`tools/` 和 `tests/` 属于开发、诊断和自动验收，不写入 COMMAND.md。
人工操作型 entry script 应优先放在 `launch/` 下合适的子目录。

---

## 3. 不要主动扩大任务范围

优先完成当前任务要求。

当前阶段以 RL-ready infrastructure 和 state/action interface 为终点；未经用户明确要求，不接入具体 RL 算法、训练框架或最终 reward。

不要因为当前功能可以继续扩展，就自动加入：

- ROS2
- cuRobo
- MoveIt
- RL
- domain randomization
- 复杂框架
- 高保真碰撞仿真

除非当前任务明确需要。

---

## 4. 保持已冻结的 Common Action

未经用户明确批准，不得修改：

Base:
[vx, vy, wz]
body frame
m/s, m/s, rad/s

Arm:
q_cmd[6]
absolute joint position
rad
xarm_joint1 ... xarm_joint6

Gripper:
g_cmd ∈ [0,1]
0 = closed
1 = open

Backend 实现不得改变这些公共接口语义。

---

## 5. 保护 Foundation

Base、Arm、Gripper 及已有 Beta 验收已经形成基础基线。

新任务出现问题时，不要为了让测试通过而随意修改：

- actuator 参数
- joint limits
- gripper mimic
- robot URDF / USD
- physics tuning
- 已有 Beta acceptance 条件

如果确认 Foundation 本身存在 blocker，
先报告原因和证据，再决定是否修改。

---

## 6. 采用最小工程实现

本课题优先考虑：

- 稳定
- 可验证
- 简单
- 能支持后续实验

不要为了“更真实”或“架构更完整”主动复杂化。

尤其碰撞问题：
只做到当前课题所需的安全约束和必要物理接触。

不要主动建设完整高保真碰撞系统。

任务真正需要的接触，例如：

- gripper 与物体
- 物体与桌面

应保留正常物理接触。

---

## 7. 禁止为了 PASS 制造假结果

除非任务明确要求，否则不要通过以下方式制造成功：

- teleport manipulated object
- 把物体 parent 到 gripper
- 临时 fixed constraint
- 每帧同步物体位置
- 关闭物体重力
- 关闭任务必要 collision
- 偷偷移动目标到更简单的位置

如果使用简化方法，必须明确说明。

---

## 8. Git 安全

开始任务时检查：

git status
git diff --check

不得未经用户允许执行：

git reset
git restore
git checkout .
git clean
git stash

不得丢失现有工作区修改。

默认不要自动执行：

git add
git commit
git tag

任务结束时再次执行：

git diff --check
git status

---

## 9. 最终回复

Codex 最终回复默认使用中文。

如果用户提供了固定的最终报告格式，
必须按该格式输出，不要自行改成自由格式总结。
