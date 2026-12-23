# 被遮挡的目标，什么时候值得移动底盘？

**受限环境下移动机械臂自主抓取研究　｜　2026 年 12 月 18 日组会**

**5 分钟版**　PDF 第 1–3 页讲实验，第 5–6 页讲 ActPerMoMa 和 Kim 等，第 13 页讨论下一步。其余各页供追问。

机器人已经到达桌前，能看到一部分目标。如果第一轮没找到抓法，下一步应该留在原位多算几个抓法、换个角度再看，还是直接移动底盘？

全向底盘、xArm6、平行夹爪与单腕部 RGB-D。已知固定结构和局部位姿，可移动物体的三维几何从观测估计。禁止主动搬动邻物，目标须完整出架并稳定保持 2 秒。

**当前判断**　建议先验证原位搜索、补观和换位分别解决什么困难。若简单规则已经足够，就把精力投向仍会失败的环节。

![04C 货架斜移出口](../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/overview_3p/04C_R04C_g4_extract_shifted_clear.png)

### 开场参考（约 45 秒）

我最初想解决的是桌前物体被挡住以后，机器人应该怎样调整自己。现在货架平台能连续完成观察、移动、抓取和取出。最让我意外的是，六个原位搜索没找到解的任务里，固定底盘实际完成了四个。另有一例离线能找到三个解，在线却没有找到。今天想请大家一起判断，这些差异有多少来自搜索方法，有多少需要通过真实移动获得新信息或改善构型。这个判断决定下一步应该把时间花在感知、规划还是策略学习上。

## 01　60 幕基线结果

20 个开发任务 × 3 种规则策略，每个组合一次。18 个局部可见主任务使用理想分割掩膜和定位，目标为同一水瓶 10 次、罐头 4 次、盒子 4 次。

|策略 | 主任务成功 | 观察 / 次 | 移动 / 次 | 规划 / 次 | 仿真时间 / 秒|
|--- | --- | --- | --- | --- | ---|
|B3　固定底盘 | 15 / 18 | 2.00 | 0.00 | 32.0 | 29.0|
|B4b　分阶段移动 | 17 / 18 | 2.29 | 0.57 | 45.7 | 32.6|
|B5　联合贪心 | 18 / 18 | 1.00 | 0.14 | 18.3 | 24.4|

成功数按 18 个主任务统计。其余四列仅比较三者共同成功的 14 个任务，均为每任务均值，观察含首帧。规划耗时另计。

**13 / 18**　B5 只看一次且未移底盘。另有 3 幕移一次，2 幕移两次。

**03C**　窄夹指通道中，B4b 用 4 视 2 移、96 次规划，B5 用 1 视 0 移、16 次规划。两者都取出成功。

**扩展任务**　19 号三策略均未出手，B5 仍调用规划 96 次。20 号首帧零像素，三者均恢复取出。两项单列。

02D × B4b 有底盘与地面接触急停，计入失败，单列原因。19 号仅说明预算内未找到方案。

## 02　原位参考搜索和实际抓取的分歧

6 个原位参考搜索零解的主任务中，4 个被固定底盘策略实际完成。

**01C / 01D　纵深限制**　B3 三轮每轮检查 16 个候选均未命中，B5 前移后成功。 原位能否在合理预算内补救？先扩大原位搜索，再判断移动是否必要。

**02C / 02D　粗搜索遗漏**　原位参考解均为 0。B3 首帧找到 2 个和 1 个规划解，B5 首帧直接成功。 B3 的俯仰与方位角为 65° 配 +25° 或 +12°，均不在离线 15° 网格。重放同姿态，分离采样与碰撞模型影响。

**02B　反向例子**　离线原位有 3 个参考解，B3 却连续三轮未命中。两种移动策略均成功。 逐项替换估计几何、候选集和搜索预算，确认是哪一步首次恢复原位解。

**04C / 04D　门洞偏移**　原位参考解均为 0。B3 补观后原位成功，B5 移一次免复观成功。 比较补观、换位及改变退出路线。两个策略同时改变多项条件，不能把收益全归给移动。

离线分级使用有限角度、几何筛选、可达图排序和截断。分歧不能单独归因于 RM4D，规划成功也不等于物理成功。

## 03　逐篇对照

以下按主题对应原设想。论文边界包括作者报告的局限和研究任务差异。待检验的改进均为本课题建议，未对外部方法做本机复现。年份随所引版本或会议，接收稿与预印本分别标明。

### 底盘站位　够得着以后，为什么还要检查整条路径？

从开题的底盘与手臂协同出发，先把站位筛选、动作验证和执行时间分开。

#### 01　[RM4D: A Combined Reachability and Inverse Reachability Map for Common 6-/7-axis Robot Arms by Dimensionality Reduction to 4D](https://mrudorfer.github.io/rm4d/)

Rudorfer · ICRA 2025　｜　RM4D

- 已有成果　把常见六、七轴臂的可达与逆可达查询统一到四维表示，可快速提议底盘位置。
- 证据边界　地图回答末端位姿可达性。相邻物体、腕部相机和持物退出所需的连续净空还需检查。
- 可检验的改进　固定候选站位，检查路径中段后，能否减少误选而不漏掉好站位。

#### 02　[Planning Robot Placement for Object Grasping](https://arxiv.org/pdf/2405.16692)

Saini 等 · 2024 预印本　｜　Planning Robot Placement for Object Grasping

- 已有成果　利用 RGB-D、占据地图和机械臂可达性，先找适合抓取的底盘位置，再评价优劣。
- 证据边界　已与固定导航目标比较。部分可见条件下，原位再找几个抓法是否比换位划算仍需验证。
- 可检验的改进　复用站位筛选，用原位加密搜索和立即换位做同预算对照。

#### 03　[Combining Navigation and Manipulation Costs for Time-Efficient Robot Placement in Mobile Manipulation Tasks](https://h2t.iar.kit.edu/pdf/Reister2022.pdf)

Reister 等 · RA-L 2022　｜　Combining Navigation and Manipulation Costs

- 已有成果　在清桌任务中联合选择站位、手臂和抓法，综合导航和操作时间，并可用传感反馈更新。
- 证据边界　已有工作考虑了移动与操作总耗时。我们的腕部补观还会改变随后转入抓取的起始构型。
- 可检验的改进　比较关节距离、真实可行转场时间两种估计，检查是否选出不同视点和站位。

**对本课题的含义**　可借用可达图和时间代价。值得检验的是，何时再算一次，何时挪动机器人。

### 主动观察　何时值得换个角度再看？

先看目标、预测抓法、沿移动路径看，是三种已经存在的选择依据。

#### 04　[Closed-Loop Next-Best-View Planning for Target-Driven Grasping](https://arxiv.org/pdf/2207.10543)

Breyer 等 · 2022　｜　Closed-Loop Next-Best-View Planning

- 已有成果　用目标包围盒内被遮挡区域引导观察，持续更新抓法，预测稳定后停止观察。
- 证据边界　抓法跨帧稳定可以支持停观，但不能单独说明瓶身下部能沿退出路径通过。
- 可检验的改进　保留稳定性停观规则，再增加持物通道检查，测能否减少误抓和多余观察。

#### 05　[Affordance-Driven Next-Best-View Planning for Robotic Grasping](https://proceedings.mlr.press/v229/zhang23i.html)

Zhang 等 · CoRL 2023　｜　ACE-NBV

- 已有成果　预测未访问视角下的抓取质量，据此选择下一视角。抓取质量已经可以直接指导观察。
- 证据边界　预测高分的视点可能需要大幅回撤才能转入执行。评价视点时还需考虑转场是否可行。
- 可检验的改进　让两个视点提供相近抓取质量，但转场代价不同，比较总任务时间。

#### 06　[Active-Perceptive Motion Generation for Mobile Manipulation](https://sjauhri.github.io/actpermoma/)

Jauhri 等 · ICRA 2024　｜　ActPerMoMa

- 已有成果　沿底盘路径累计信息增益，结合末站抓取可达性与路径成本，加入抑制反复换向的机制。
- 证据边界　作者在 III-E 报告仍有振荡。头部相机可沿途采图，本平台收臂行驶时没有同等观测。
- 可检验的改进　只给实际采集的腕部帧计收益，保留换向惩罚，再比较先移与先看。

**对本课题的含义**　比较时应给成熟方法保留其已有能力，尤其是稳定性停观和换向惩罚。

### 进入与退出　抓得住，能否把目标完整取出来？

扫掠空间指运动过程中手臂、夹爪及被抓物体先后占据的全部位置。

#### 07　[COMPASS: Confined-space Manipulation Planning with Active Sensing Strategy](https://arxiv.org/abs/2509.14787)

Li 等 · ICRA 2026 接收　｜　COMPASS

- 已有成果　用腕部深度相机建图，兼顾信息增益、运动代价和可操作度，分层考察遮挡与运动学限制。
- 证据边界　论文的受限空间实验使用固定基座。关节可操作度与某一条实际转场的耗时含义不同。
- 可检验的改进　同一初态比较留在原位转臂与收臂后换站位，检查实际转场是否改变决策。

#### 08　[Choosing Grasps to Enable Collision-Free Post-Grasp Manipulations](https://crlab.cs.columbia.edu/humanoids_2018_proceedings/media/files/0054.pdf)

Pardi 等 · Humanoids 2018　｜　Choosing Grasps for Post-Grasp Manipulation

- 已有成果　给定物体抓后的期望运动，评价不同抓法完成后续运动时的碰撞代价。
- 证据边界　问题给定期望轨迹。在货架里，退出方向也可以选，直退受阻时可能允许改道。
- 可检验的改进　先给固定站位增加侧向折线退出，核查其能否替代一次底盘移动。

#### 09　[Integrating Active Sensing and Rearrangement Planning for Efficient Object Retrieval from Unknown, Confined, Cluttered Environments](https://arxiv.org/pdf/2411.11733#page=3)

Kim、Ren、Qureshi · ICRA 2025　｜　Active Sensing and Rearrangement Planning

- 已有成果　从多抓法中选小扫掠体积的参考路径，区分空手伸入与持物退出，补看路径盲区并规划重排。
- 证据边界　原文第 3 页已提出按取出路径补看。允许搬开挡路物，与本任务的动作权限有差别。
- 可检验的改进　禁重排条件下保留补看与重规划，再测同时保留多个出口能否少看一次。

**对本课题的含义**　“抓前检查抓后路径”和“对路径盲区补看”都有明确先例。

### 取出与泛化　任务成功的终点在哪里？

把技术方案放回各自的测试条件，避免用不同成功判据的百分数给方法排名。

#### 10　[FetchBench: A Simulation Benchmark for Robot Fetching](https://proceedings.mlr.press/v270/han25a.html)

Han 等 · CoRL 2024　｜　FetchBench

- 已有成果　在程序化场景中评测接近、抓取和取回，覆盖传统规划与学习方法，并提供示范生成流程。
- 证据边界　基准已覆盖完整取回。单腕部视角下是否应花时间挪底盘，需要能单独控制动作权限。
- 可检验的改进　借用布局生成和分段成功判据，隔离新布局，再按固定与可移动底盘配对。

#### 11　[FetchBot: Learning Generalizable Object Fetching in Cluttered Scenes via Zero-Shot Sim2Real](https://proceedings.mlr.press/v305/liu25c.html)

Liu 等 · CoRL 2025　｜　FetchBot

- 已有成果　以百万级合成场景和 50 万条示范训练深度条件策略，通过局部占据预测处理遮挡。
- 证据边界　大规模训练展示了泛化路线。它没有直接回答相同观测下，预测盲区和实际补看哪个划算。
- 可检验的改进　在同组遮挡下比较几何保守处理、占据预测和实际补观，分别报告代价与失败。

#### 12　[Post-Grasp Retrieval in Cluttered Scenes via Zero-Shot VLM-guided Spatial Reasoning and Active Perception](https://arxiv.org/pdf/2612.04919)

Jeong 等 · RA-L 接收稿，2026　｜　Post-Grasp Retrieval in Cluttered Scenes

- 已有成果　结合主动感知、语义推理与持物扫掠净空选择取出方向，关注取出时对邻物的扰动。
- 证据边界　仿真取出对比从已验证的持物姿态开始，隔离了取出能力。抓前决策仍有单独检验的空间。
- 可检验的改进　给两组同一抓后改道能力，仅改变抓前能否预评估退出，测额外收益。

**对本课题的含义**　本课题保留完整出架和稳定保持，同时单列邻物位移、提前终止与误拒。

### 移动与学习　底盘、相机和抓取联合控制已有多接近？

最初还考虑过桌前动态避障。它需要新的时序感知和安全评测，先看已有方法的边界。

#### 13　[Distributed Reinforcement Learning of Targeted Grasping with Active Vision for Mobile Manipulators](https://arxiv.org/pdf/2007.08082)

Fujita 等 · 2020　｜　Targeted Grasping with Active Vision

- 已有成果　用分布式强化学习训练移动机器人，通过底盘和腕部相机运动，在杂乱托盘中抓取指定目标。
- 证据边界　已覆盖移动底盘与腕部主动视觉的组合。托盘取物与低净空下持物穿过货架入口的要求不同。
- 可检验的改进　把相同物品从开放桌面移入货架，分开统计定位、入架、夹稳和退出失败。

#### 14　[Visibility-Aware Mobile Grasping in Dynamic Environments](https://anxingxiao.com/assets/doc/Mobile_Grasping.pdf)

Hu 等 · 2026 预印本　｜　Visibility-Aware Mobile Grasping

- 已有成果　动态环境中关注全身轨迹经过的区域及目标可见性，在线更新运动。成功要求抬升并稳定保持。
- 证据边界　独立相机能在手臂运动时转向。若改用腕部相机，重新观察可能需要中断接近或退回。
- 可检验的改进　若重启动态避障，先测一次可控遮挡变化下的停机与恢复时间，独立于静态主任务。

#### 15　[COWBOY: A Scalable Sim-to-Real Framework for Learning Contextual Whole-Body Manipulation](https://arxiv.org/html/2610.28948v1)

Yang 等 · 2026 预印本　｜　COWBOY

- 已有成果　把全身控制器与局部强化学习专家蒸馏为视觉策略，联合调整底盘、机械臂、灵巧手和相机。
- 证据边界　使用独立可动相机。第 4 节实机按无碰抬高 10 cm 计成功，和整件物品离开货架有差别。
- 可检验的改进　同一批轨迹分别判定抬高成功与完整出架，量化终点定义到底改变多少结论。

**对本课题的含义**　先找出短程规划反复犯错的情形，再决定是否需要学习动作价值。

### 信息与风险　什么时候已有的信息足够行动？

三篇工作分别处理搜索中的信息、地图中的不确定性和决策规则的统计风险。

#### 16　[Leveraging the Value of Information in POMDP Planning](https://arxiv.org/pdf/2604.01434)

Laouar 等 · ICAPS 2026　｜　VOIMCP

- 已有成果　在部分可观测决策的树搜索中，按信息价值决定哪些观测分支值得继续展开，减少计算。
- 证据边界　搜索中忽略一次观测分支和实机取消一次抬臂采图是两个决策，成本与状态变化不同。
- 可检验的改进　让补观真正改变腕部构型，和直接改抓法、换位、原位多算比较净收益。

#### 17　[Map Space Belief Prediction for Manipulation-Enhanced Mapping](https://arxiv.org/abs/2502.20606)

Marques 等 · RSS 2025　｜　CNABUs

- 已有成果　在货架中切换视角或移动物品，学习更新语义地图，对未知区域的预测置信度进行校准。
- 证据边界　其目标是识别货架中的物品。地图上一个体素的置信度不能直接解释整次任务的失败概率。
- 可检验的改进　同样的未知体素数量，分别位于退出路径内外，检查两种布局是否需要不同动作。

#### 18　[Conformal Risk Control](https://arxiv.org/pdf/2208.02814)

Angelopoulos 等 · ICLR 2024　｜　Conformal Risk Control

- 已有成果　在样本可交换、损失随参数单调等条件下控制期望损失，给出了有限样本理论。
- 证据边界　不能直接承诺每个新物体、每次自适应选择或仅已出手任务的失败率都低于阈值。
- 可检验的改进　先冻结整套策略，按独立布局校准。分报出手比例、出手后失败率和全任务失败率。

**对本课题的含义**　校准需要明确对象、分母和样本单位。当前成功轨迹不足以验证失败预测。

#### 19　[When to Make a Decision: Task-Sufficient Active Perception for Mobile Manipulator Robots](https://arxiv.org/pdf/2610.23891)

Barros 等在 2026 年提出按任务信息充分性停观的概念框架，原文将机器人验证列为后续工作。课题仍需给出能运行的判断准则与配对证据。 可以把一次补观带来的动作改变、风险变化和耗时放到同一组比较中。

## 04　17 与 18 号隐藏罐头配对

![17 和 18 号首帧、差分及补观](../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/pair_17_18_verification.png)

**看见了什么**　两幕首帧目标掩膜重合度为 1，隐藏罐为 0 像素，RGB 仍有微差。右图是单独采集的补观示意，三种策略实际都没有补看。

**实际做了什么**　三种策略在两幕均以同一瓶颈抓法取出。报告按抽出路点和圆柱截面估算，18 号最小间隙约 1.3 mm。该数值没有覆盖连续接触过程。

**还缺哪条证据**　保留这对场景，固定抓法后小幅改变障碍间隙，复测取出与邻物扰动。再比较补看后重选抓法能否降低失败。不能凭一次窄间隙成功判定策略冒险。

## 05　如何看待风险学习建议

**结果标签**　60 幕中有 53 次实际抓取，按当前判据全部成功。2,368 条候选记录中，2,315 条未执行，缺少物理结果。 未执行的候选不可直接充当失败样本。现有执行样本没有失败类，无法评价物理失败的 AUROC。

**模型与物理**　11 次离线未通过却实际成功。17/18 共 6 次涉及圆柱与瓶肩差异，01B 有 1 次开口余量偏小，04C/D 有 4 次贴障。 按同一截面重算开口，分列几何裕量、实际接触和邻物位移。04C 的 B4b 虽通过，邻物最大位移仍有 2.9 mm。

**算法与证据**　B5 在开发集已满分，尚未做 PPO、信息价值规划或风险校准的同条件对照。 先检验几何规则能否解释失败。若引入风险模型，评测整套选择策略，并同步报告误拒与成本。

## 06　从最初的桌前遮挡问题重新选方向

**原始问题　遮挡时，留在原位还是移动？**　固定关节初态和观测，比较原位增加计算、腕部补观、移动后复用旧图、移动后复观。若只需扩大候选集，优先改搜索。

**操作问题　站位如何影响整段取出？**　保持目标与抓点不变，比较接近、微抬、带物退出。允许替代退出路线后，若原位就能解决，优先改轨迹。

**感知问题　何时需要补看盲区？**　让隐藏差异有时改变安全抓法，有时不改变。先比较固定补看、几何阈值与多方案比较，再决定是否需要风险学习。

早期还考虑过桌前动态避障。若引入移动障碍，需要控制障碍速度、感知延迟、停车与恢复行为，建议作为独立备选议题。

## 07　低成本判别实验和组会讨论

**01　先核对候选、地图和搜索预算**　使用 02B/C/D、04C/D 的同一初态，交叉指定候选角度与几何来源。先测已知成功姿态能否通过同一检查器，再测生成和排序是否把它漏掉。真值只用于离线归因。

**02　在相同起点比较四个动作**　保留 01C/D 为纵深对照，加入 03C 与 17/18。比较原位多算、原位补观、换位免复观、换位复观。统一执行器、总规划上限与任务时限，允许提前结束。

**03　到独立布局复核后决定是否学习**　记录完整取出率、邻物位移、误拒、仿真时间和计算耗时。开发案例只用于解释，另按预先固定的分布抽取新布局，保留全部结果并按布局配对。

**组会问题**　先验证“多算、补看、换位”的选择依据，还是优先追查异形物体下的夹持与退出误差？

## 复核口径与材料

- [Exp04 报告](../../experiments/platform/exp04_rack_dev/20261217_exp04_rack_dev_v01_60ep_baseline_report.md)与[逐幕记录](../../../generated/experiments/exp04_rack_dev/20261217_all20_exp04_rack35_oracle/episodes_incremental.jsonl)。复算 B5 在主任务为 13/18 一视零移，含 01B、17、18。原报告 §3.6 写 11/18。§3.4 中 02D × B4b 实际为急停，记录 2 视、0 次已完成移动、48 次规划。
- [参考搜索分级](../../../generated/experiments/exp04_rack_dev/v01_quality_grade_exp04_rack35/grading_table.csv)与[离线采样实现](../../../launch/experiments/exp04_rack_dev/grade_rack_dev_scenarios.py#L172)。B3 是允许多视角的固定底盘策略。6 个原位零解主任务只指该参考搜索。
- [原始候选记录](../../../generated/experiments/exp04_rack_dev/20261217_all20_exp04_rack35_oracle/ch3_step_candidates.jsonl)中的未执行样本没有物理标签。几何复算来自报告 §4，未重放连续物理轨迹。图片取自本地模拟器的高画质分级批次，非策略执行录像。原始数据受 Git 忽略。
- [独立调研](../../literature/20261217_independent_direction_and_literature_review.md) · [项目研究问题与下一步判断](../../research/RESEARCH_QUESTIONS.md) · [课题方案](../../archive/2026-12/20261216_thesis_proposal.md)
