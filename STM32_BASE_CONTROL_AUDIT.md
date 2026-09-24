# STM32 底盘控制链审计

审计日期：2026-09-24。范围：当前工作树、当前 CMake 编译入口；只读源码，仅生成本报告与 JSON。工作树原已有修改，未回退、修改或编译这些文件；不能据此证明实车已烧录固件与工作树一致。没有发送硬件命令。资料中的示例和历史默认值不覆盖当前实际 C 源码。

证据等级：**[源码]**＝当前可执行源码或明确的脚本接口声明；**[推导]**＝由公式/调度配置直接计算；**[推测]**＝需要额外假设；**[UNKNOWN]**＝当前源码无法确定。脚本 help 的 SI 声明仅证明软件接口意图，不证明速度跟踪准确、物理尺寸正确或历史 ROS 节点没有缩放。下文“未发现”限于本工作树启用控制路径，不能外推至 C620 固件内部。

## A. 完整真实控制链与编译边界

**[源码] 主输出是 CAN 电流指令，不是 STM32 PWM。** 本工程的分析终点是 CAN1 标准帧 `0x200`；C620 内部电流闭环、功率 PWM 及电机物理响应不在本仓库中。证据：`User/motor/motor_c620.c:134-178`，`motor_c620_update_all()` / `motor_c620_send_current_all()`。

当前编译入口明确包含 `app_main.c、bsp_can.c、bsp_usb_cdc.c、chassis.c、mecanum.c、pid.c、motor_c620.c、ros_cmd.c`，没有第二套启用的 IK 或 PID。`CMakeLists.txt:45-56`，`target_sources()`；HAL/USB/FreeRTOS 与启动源码见 `cmake/stm32cubemx/CMakeLists.txt:5-9,27-88,122-129`。文档中 16000 的旧工程限值、其他协议建议和 UART 示例不是当前控制路径。

| 阶段/上下文 | 实际调用与变量 | 证据 |
|---|---|---|
| 启动 | `main()` → `HAL_Init()` → `SystemClock_Config()` → `MX_GPIO_Init()` / `MX_CAN1_Init()` / `MX_USB_DEVICE_Init()` → `osKernelInitialize()` → `MX_FREERTOS_Init()` → `osKernelStart()` | `Core/Src/main.c:68-104` |
| 初始化任务 | `StartInitTask()` 延迟 500 ticks → `app_main_init()` → `ros_cmd_init()` / `chassis_init()` → `motor_c620_init_all()`；每 10 ticks `app_main_service()` → `bsp_can_init()` | `Core/Src/freertos.c:148-159`；`User/app/app_main.c:11-23`；`User/chassis/chassis.c:39-42` |
| USB 接收中断 | `OTG_FS_IRQHandler()` → `HAL_PCD_IRQHandler()` → `HAL_PCD_DataOutStageCallback()` → `USBD_LL_DataOutStage()` → `USBD_CDC_DataOut()` → 接口 `Receive` → `CDC_Receive_FS()` | `Core/Src/stm32f4xx_it.c:209-218`；`USB_DEVICE/Target/usbd_conf.c:150-153`；`Middlewares/ST/STM32_USB_Device_Library/Core/Src/usbd_core.c:586-674`；`Middlewares/ST/STM32_USB_Device_Library/Class/CDC/Src/usbd_cdc.c:577-594` |
| 接收缓存 | `CDC_Receive_FS()` → `bsp_usb_cdc_rx_callback(Buf,*Len)` → `rx_buf/rx_head/rx_tail`；再 `USBD_CDC_ReceivePacket()` 重新接收 | `USB_DEVICE/App/usbd_cdc_if.c:262-268`；`User/bsp/bsp_usb_cdc.c:3-42` |
| 通信任务 | `StartCommTask()` 每 10 ticks → `app_main_comm_loop()` → `ros_cmd_process_rx()` → `bsp_usb_cdc_read_byte()` → `ros_cmd_feed_byte()` → `ros_cmd_parse_legacy_frame()` → `ros_cmd_store()` | `Core/Src/freertos.c:192-203`；`User/app/app_main.c:45-52`；`User/protocol/ros_cmd.c:64-158` |
| 命令保存 | 三个 `float` 原值复制到 `latest_cmd.{vx,vy,wz}`，处理时写 `stamp_ms=osKernelGetTickCount()`；临界区保护 | `User/protocol/ros_cmd.c:64-75,91-97,160-180` |
| 控制任务 | `StartControlTask()` 每 1 tick → `app_main_control_loop()`（ready/CAN started 门控）→ `chassis_control_loop_1ms()` | `Core/Src/freertos.c:170-181`；`User/app/app_main.c:36-42` |
| 超时/限幅/IK | `ros_cmd_get_latest()` → `ros_cmd_is_timeout()` → 分轴限幅 → `chassis_cmd_vx/vy/wz` → `mecanum_inverse()` → `chassis_wheel_omega_target[i]` → `motor_c620_set_target_omega()` → `motors[i].target_omega` | `User/chassis/chassis.c:44-75`；`User/chassis/mecanum.c:9-24`；`User/motor/motor_c620.c:108-115` |
| CAN 反馈中断，独立支路 | `CAN1_RX0_IRQHandler()` → `HAL_CAN_IRQHandler()` → `HAL_CAN_RxFifo0MsgPendingCallback()` → `motor_c620_rx_callback()`；更新 `rpm_raw/omega/encoder_raw` | `Core/Src/stm32f4xx_it.c:167-175`；`User/bsp/bsp_can.c:83-105`；`User/motor/motor_c620.c:69-105` |
| 速度控制 | `motor_c620_update_all(now,enable)` → 在线检查 → `pid_update(target_omega,omega)` → 电流限幅 → `(int16_t)out` → `c620_current_cmd[i]` | `User/chassis/chassis.c:77-96`；`User/motor/motor_c620.c:134-160`；`User/control/pid.c:43-67` |
| 输出 | `motor_c620_send_current_all()` → `bsp_can_send_std(0x200,data,8)` → `HAL_CAN_AddTxMessage()` → CAN1 → C620；后续 PWM UNKNOWN | `User/motor/motor_c620.c:164-177`；`User/bsp/bsp_can.c:52-80` |

**[源码] 无启用的 UART/RS485 上位机接收链；USB DMA 关闭。** USB OTG FS 为 full-speed、embedded PHY，PA11/PA12；CAN1 PD0/PD1 是电机总线。`USB_DEVICE/Target/usbd_conf.c:327-345`，`USBD_LL_Init()`；`Core/Src/can.c:62-88`，`HAL_CAN_MspInit()`；`chassis.ioc:74-76`；`Core/Inc/stm32f4xx_hal_conf.h:67`。HAL DMA 驱动被编译不代表控制链使用 DMA。

## B. STM32 接收命令格式（Q1–Q3）

**[源码] 接收三个底盘分量 `vx,vy,wz`，不是四轮速度。** 21 字节旧协议，仅接受 ASCII 命令 `101`。偏移从 0 开始，无尾标记、序列号、主机时间戳、ACK 或使能字段。证据：`User/protocol/ros_cmd.c:9-12,78-149`，`ros_cmd_parse_legacy_frame()` / `ros_cmd_feed_byte()`；类型定义 `User/protocol/ros_cmd.h:10-15`。

| 字段 | 偏移/长度 | 类型/内容 | 缩放 | 单位及限幅 |
|---|---|---|---|---|
| header | 0–3 / 4 | `uint8_t` 字节 `4E 55 43 42` = `NUCB` | 无 | 无 |
| payload length | 4 / 1 | `uint8_t`，固定 `0x0C` | 无 | 12 字节 payload |
| command ID | 5–7 / 3 | ASCII `31 30 31` = `101`，不是整数 101 | 无 | 无 |
| vx | 8–11 / 4 | little-endian binary32 → C `float` | ×1 | 脚本声明 m/s；解析器不验范围；后级 [-1,+1] |
| vy | 12–15 / 4 | little-endian binary32 → C `float` | ×1 | 脚本声明 m/s；解析器不验范围；后级 [-1,+1] |
| wz | 16–19 / 4 | little-endian binary32 → C `float` | ×1 | 脚本声明 rad/s；解析器不验范围；后级 [-2,+2] |
| CRC | 20 / 1 | `uint8_t`，对前 20 字节计算 | 无 | CRC-8，poly 0x07，init 0，非反射，xorout 0 |

`memcpy()` 本身依赖 STM32 本机浮点布局；仓库发送器 `struct.pack("<fff",...)` 明确规定 4 字节 little-endian binary32，不是接收器显式逐字节浮点转码。无 ×1000、÷1000、整数速度编码或协议 rpm 缩放。有限 binary32 可表示约 ±3.4028235e38；解析层没有业务 min/max，也未拒绝 NaN/Inf。限幅对有限值生效，Inf 可被裁剪，NaN 无法被比较拦截。证据：`tools/send_ros_cmd.py:24-27`，`build_frame()`；`User/protocol/ros_cmd.c:91-97`；`User/chassis/chassis.c:8-11,28-36,62-64`。

CRC 精确实现：16 位寄存器起始 0，每字节 `crc ^= byte << 8`，逐 bit 若最高位置位则 `crc ^= (0x1070 << 3)`，然后左移，返回 `(uint8_t)(crc >> 8)`；等价上述 CRC-8 参数。证据：`User/protocol/ros_cmd.c:33-47`，`ros_cmd_crc8()`；`tools/send_ros_cmd.py:13-21`，`crc8()`。

正负号：协议不翻转；x 正、y 正和 w 正对应的四轮目标符号分别是 `[-,+,+,-]`、`[-,-,+,+]`、`[-,-,-,-]`。[推导] 物理正方向见 F。

离线调用仓库 `build_frame()` 得到以下样例（没有打开串口）：

```text
x=1,y=0,w=0: 4e 55 43 42 0c 31 30 31 00 00 80 3f 00 00 00 00 00 00 00 00 14
y=1,x=0,w=0: 4e 55 43 42 0c 31 30 31 00 00 00 00 00 00 80 3f 00 00 00 00 33
w=1,x=0,y=0: 4e 55 43 42 0c 31 30 31 00 00 00 00 00 00 00 00 00 00 80 3f b2
```

## C. SI 单位、ROS 缩放和逐级数值（Q4–Q8）

**能够证明接口有 SI 的设计声明；不能证明任意历史 `cmd_vel` 值直接等于包值，更不能证明实车达到相应 SI 速度。** `tools/send_ros_cmd.py:35-37` 的 `main()` 明确声明 x 为 Forward velocity in m/s、y 为 Left velocity in m/s、w 为 Yaw velocity in rad/s；`build_frame()` 不缩放。`FREERTOS_CHASSIS_REFACTOR.md:14-16` 亦声明 SI，但只是设计资料。C 接收和 IK 函数自身未标注物理单位，数值 0.076/0.43 的米制含义是与上述约定相容的解释。

**STM32 源码只能确定从通信包字段之后的缩放，无法确定 geometry_msgs/Twist 到通信包之前的处理。** 本工作树未找到实际 `Twist` 订阅/转换节点，只有命令行发送器；`scripts/test_usb.py` 为空。`tools/send_ros_cmd.py:24-58`，`build_frame()` / `main()`。

所以 `cmd_vel.linear.x=1.0` 的最终包字段是 **UNKNOWN**。仅当主机直接打包 x=1.0 时，下表成立。计算假设有效新鲜包、其余两轴为零、正常闭环分支；不包含超时替换或开环覆盖。

| 步骤 | x 包字段=1 | y 包字段=1 | w 包字段=1 | 证据 |
|---|---|---|---|---|
| 解码 `memcpy` → `latest_cmd` / `ros_cmd_latest_*` | (1,0,0) | (0,1,0) | (0,0,1) | `ros_cmd.c:64-75,91-97` |
| `cmd` / `chassis_cmd_*` 分轴限幅 | (1,0,0) | (0,1,0) | (0,0,1) | `chassis.c:50-70` |
| `wheel_speed[0..3]` | (-1,+1,+1,-1) | (-1,-1,+1,+1) | (-0.43,-0.43,-0.43,-0.43) | `mecanum.c:17-20` |
| `/0.076` → `wheel_omega` → `chassis_wheel_omega_target` → `target_omega` / `c620_target_omega` | (-13.157895,+13.157895,+13.157895,-13.157895) | (-13.157895,-13.157895,+13.157895,+13.157895) | (-5.657895,-5.657895,-5.657895,-5.657895) | `mecanum.c:22-24`；`chassis.c:72-75`；`motor_c620.c:108-115` |

上表简写路径分别位于 `User/protocol/`、`User/chassis/`、`User/motor/`。数值为数学近似，实际 float 有舍入。目标从接收到 PID 之前始终是 float，没有转整数、转 rpm 或 encoder unit。最后只有 PID 电流输出转 `int16_t`。

| 变量级别 | 可证明的软件含义 | 严格单位边界 |
|---|---|---|
| ROS `Twist` → 实际发送字段 | 节点缺失 | UNKNOWN |
| 包 float、`latest_cmd`、`chassis_cmd_*` | 原值/分轴限幅；脚本声明 m/s、rad/s | 声明 SI；历史 host 实际单位 UNKNOWN |
| `wheel_speed` | `±x±y−0.43w` | 按声明与米制几何应为 m/s；裸公式本身不能证明几何单位 |
| `wheel_omega/target_omega` | `wheel_speed/0.076`，直接比较反馈 | 按设计为减速输出轴 rad/s；物理标定 UNKNOWN |
| `rpm_raw` | CAN 两字节 signed 值 | 代码按电机侧 rpm 解释；设备真实语义不能独立实证 |
| `omega` | `rpm_raw×2π/60/G` | 按 rpm 假设为减速输出轴 rad/s |
| `pid.integral` | 累计误差 × 0.001 | 若反馈单位成立，为 rad |
| `out/current_cmd` | CAN 有符号电流指令计数 | 不是 PWM；每 count 对应多少 A 为 UNKNOWN |

若 host 直接发送 x=1.5 或 y=3，本源码都会把对应轴裁到 1，产生相同的单轴轮速幅值。因此“y 需要更大的 ROS 数值”不能由本源码的 y 增益解释。实际发送器转换、烧录版本及物理跟踪仍需核对。证据：`User/chassis/chassis.c:9-11,62-64`。

## D. 实际麦轮 IK（Q9）

**[源码]** `CHASSIS_WZ_SET_SCALE=0.0f`、`MOTOR_DISTANCE_TO_CENTER=0.43f`、`WHEEL_RADIUS=0.076f`。唯一启用函数 `User/chassis/mecanum.c:5-24`，`mecanum_inverse()`。

令 `s=CHASSIS_WZ_SET_SCALE`、`k=0.43`、`r=0.076`，源码原式是：

```text
u0 = -x - y + ( s-1) k w
u1 = +x - y + ( s-1) k w
u2 = +x + y + (-s-1) k w
u3 = -x + y + (-s-1) k w
omega_i = u_i / r
```

当前 s=0，化简为：

```text
omega0 = (-x-y-0.43w)/0.076
omega1 = ( x-y-0.43w)/0.076
omega2 = ( x+y-0.43w)/0.076
omega3 = (-x+y-0.43w)/0.076
```

**[推导]** 正常有限命令经分轴限制 `|x|≤1,|y|≤1,|w|≤2` 后，每轮目标绝对值最多 `(1+1+0.43×2)/0.076≈37.631579`。这不是独立轮速限幅，没有向量范数约束或四轮等比例归一化。纯对角线 x=y=1 允许平移向量幅值 √2（按声明单位理解）。

## E. 几何与实测对比（Q10–Q11）

| 参数 | 当前代码 | 和用户实测对比 | 证据/等级 |
|---|---|---|---|
| wheel radius | 0.076 | 按米制解释为 76 mm，比 75.3 mm 大 0.7 mm，约 +0.9296% | [源码数值 / 条件推导单位] `mecanum.c:7,23` |
| yaw 几何系数 | 0.43 | 若对应标准半轴距+半轮距，则实测 (0.372+0.478)/2=0.425 m；相差 +0.005 m，约 +1.1765% | [条件推导] `mecanum.c:6,17-20` |
| full wheelbase / half wheelbase | 未单独配置 | 代码不能与 372 mm 单独比较 | UNKNOWN |
| full track / half track | 未单独配置 | 代码不能与 478 mm 单独比较 | UNKNOWN |
| reduction ratio | 3591/187≈19.20320856 | 没有实测减速比可比 | [源码] `motor_c620.c:10,96-97` |
| encoder range | 8192，半范围4096 | 电角度计数域，不能等同外接正交编码器 PPR | [源码] `motor_c620.c:8-9,88-97` |

简写路径为 `User/chassis/mecanum.c`、`User/motor/motor_c620.c`。宏名 `MOTOR_DISTANCE_TO_CENTER` 不能证明它是欧氏中心距离，也不能直接把 0.43 当作完整 wheelbase 或 track。只有一个 yaw 系数，无法分别反解两者。未修改差异。

## F. 四轮映射、符号和单轮差异（Q16）

| wheel 数组索引 | motor 协议槽/反馈 ID | 物理 FL/FR/RL/RR | 编码器/反馈符号 | x,y,w 的目标系数符号 | PID | 单轮 scale | 输出极性 |
|---|---|---|---|---|---|---|---|
| 0 | 槽1 / 0x201 | UNKNOWN | 该 ID 的角度、signed rpm；无翻转 | −,−,− | 1500/10/0，独立状态 | 1，无补偿 | signed current 原符号，0x200 字节0–1 |
| 1 | 槽2 / 0x202 | UNKNOWN | 同上 | +,−,− | 同参数，独立状态 | 1，无补偿 | 字节2–3 |
| 2 | 槽3 / 0x203 | UNKNOWN | 同上 | +,+,− | 同参数，独立状态 | 1，无补偿 | 字节4–5 |
| 3 | 槽4 / 0x204 | UNKNOWN | 同上 | −,+,− | 同参数，独立状态 | 1，无补偿 | 字节6–7 |

**[源码]** index=`std_id−0x201`；电流 `int16_t` 大端打包，无独立 PWM polarity、encoder polarity、motor gain、单轮系数。`User/motor/motor_c620.c:40-48,69-97,108-115,164-175`；IK 符号 `User/chassis/mecanum.c:17-23`。

**[UNKNOWN]** CAN ID 实际安装位置、从哪个观察方向定义电机正转、滚子排列、电流正值到地面推进的方向。不能只凭上述矩阵唯一确认 FL/FR/RL/RR。脚本声明 x forward、y left；设计资料提到 w CCW，但 `FREERTOS_CHASSIS_REFACTOR.md:536-547` 同时要求确认实际电机位置、安装方向及 ROS 坐标系。因此“实车符合 x forward / y left / z up”尚不能由本工作树证明。

## G. 编码器与测得速度（Q：encoder → measured speed）

**[源码] 速度没有使用 encoder delta。** CAN 标准数据帧 0x201–0x204，软件要求 DLC≥7：

```text
encoder_raw = uint16_be(data[0:2])
rpm_raw     = int16_be(data[2:4])
torque_raw  = int16_be(data[4:6])
temperature = uint8(data[6])
G = 3591/187
omega = rpm_raw * (6.28318530718/60) / G
      ≈ rpm_raw * 0.00545324260857
```

证据：`User/bsp/bsp_can.c:83-104`，`HAL_CAN_RxFifo0MsgPendingCallback()`；`User/motor/motor_c620.c:6-13,69-105`，`motor_c620_rx_callback()`。变量命名为 `torque_raw` 不证明转矩 N·m 或电流 A；它与温度都未参与控制/保护。

位置累计公式独立于速度控制：

```text
prev = previous encoder_raw（初始化为0）
d = int16(encoder_raw - prev)
if d < -4096: round_count += 1
if d > +4096: round_count -= 1
N = round_count*8192 + encoder_raw
angle = N/8192 * 2*pi/G
```

角度过零处理严格使用 `<` / `>`，恰好±4096不修正；它假设相邻有效反馈不跨过超过半圈的可辨别范围。首帧没有基准初始化：若首个 encoder>4096，会从初始0比较而先减一圈，得到另一圈支上的角度。角度未用于当前速度 PI，不能因此认定速度计算受损。累计 `int32_t` 未实现长期溢出保护。证据：`User/motor/motor_c620.c:40-42,82-97,150-151`。

**[UNKNOWN]** 实际电机型号（代码模块名只证明 C620 接口）、传感器类型、原生 PPR、正交×2/×4、C620 内部 rpm 测量周期/滤波、电流常数、实际减速比/轴端安装关系。STM32 没有配置四路定时器正交采样，8192 只证明接收角度的代码环绕常数。没有 STM32 侧轮速低通。

## H. 控制周期、时钟和 PID（Q12–Q13）

### 周期

| 项目 | 源码配置及可得结论 | 证据 |
|---|---|---|
| 主机命令发送 | 实际 ROS 频率 UNKNOWN；CLI 默认 repeat=1，只有重复发送时默认间隔1/20s | `tools/send_ros_cmd.py:39-58`，`main()` |
| 包解码/命令入库 | commTask 每10 ticks，名义100 Hz扫描；每次排空缓存，可处理多帧，非固定100包/s | `Core/Src/freertos.c:192-203`，`StartCommTask()`；`ros_cmd.c:151-157` |
| control/IK/目标更新 | 每1 tick，名义1 kHz；初始化/CAN门控满足才进入 | `Core/Src/freertos.c:170-181`，`StartControlTask()`；`app_main.c:36-42` |
| PID/电流发送 | 每控制周期更新；PID只对在线且使能轮执行，其他轮清零并reset | `motor_c620.c:134-177` |
| 编码器、rpm更新 | CAN帧到达即解析，无 STM32 固定采样定时器；反馈频率 UNKNOWN | `bsp_can.c:83-105`；`motor_c620.c:69-105` |
| 电机在线检测 | 每轮每≥100 ticks比较接收累计计数 | `motor_c620.c:12,139-147` |
| PWM | C620内部，频率UNKNOWN；不能把1 kHz电流包频率当PWM | `motor_c620.c:164-177` |

表中 User 简写分别位于 app/protocol/motor/bsp 目录。**1 kHz 是源码计划频率，不是实测保证。** ISR、调度负载和发送失败会改变实际时序；`osDelayUntil()` 过期会返回错误而不等待，调用处不检查，超期后可能连续追赶。PID dt 固定0.001而非实测 dt。`Middlewares/Third_Party/FreeRTOS/Source/CMSIS_RTOS_V2/cmsis_os2.c:898-923`；`User/motor/motor_c620.c:46-47`。

**[源码/推导] 时钟：** `Core/Inc/stm32f4xx_hal_conf.h:98-100` HSE=12 MHz；`Core/Src/main.c:123-161`，`SystemClock_Config()`：PLL M=6,N=168,P=2,Q=7，SYSCLK/HCLK=168 MHz，APB1=42 MHz，APB2=84 MHz，USB=48 MHz。`chassis.ioc:153-184` 一致。`system_stm32f4xx.c:50-52` 的25MHz仅 fallback；当前 `USE_HAL_DRIVER` 会由 `Drivers/CMSIS/Device/ST/STM32F4xx/Include/stm32f4xx.h:285-288` 包含 HAL 配置，因此实际宏是12MHz，不是两套同时启用。

- FreeRTOS：`configCPU_CLOCK_HZ=SystemCoreClock`、`configTICK_RATE_HZ=1000`（`Core/Inc/FreeRTOSConfig.h:67-68`）；SysTick 使用核心时钟，reload=168000000/1000−1=167999（`Middlewares/Third_Party/FreeRTOS/Source/portable/GCC/ARM_CM4F/port.c:38-46,679-697`，`vPortSetupTimerInterrupt()`）。
- HAL tick：TIM6 的 APB1 timer clock=2×42=84MHz，PSC=83，ARR=999，所以84MHz/(83+1)/(999+1)=1000Hz。`Core/Src/stm32f4xx_hal_timebase_tim.c:41-101`，`HAL_InitTick()`；`TIM6_DAC_IRQHandler()` → `HAL_TIM_IRQHandler()` → `HAL_TIM_PeriodElapsedCallback()` → `HAL_IncTick()`（`Core/Src/stm32f4xx_it.c:195-203`；`Core/Src/main.c:176-184`）。TIM6不直接调用底盘控制。
- CAN1：42MHz/[3×(1+11+2)]=1Mbps，SJW=1TQ；自动重发和自动bus-off恢复启用。`Core/Src/can.c:30-51`，`MX_CAN1_Init()`。

### PID 结构

**[源码] 位置式输出算法的速度 PI**，不是位置闭环，也不是增量式 PID。四轮分别保存一套 `pid_t` 状态，初始化共用参数 `Kp=1500, Ki=10, Kd=0, dt=0.001`。默认 integral_limit=out_limit=12000，电流限值参数绝对值被裁到≤16000，并每个控制周期同步到四轮。参数是当前源码默认，不证明调试器运行时未改过。证据：`User/motor/motor_c620.c:40-67,134-157`；`User/motor/motor_c620.h:13-30`。

```text
e[n] = target_omega[n] - omega_latest[n]
I[n] = clamp(I[n-1] + e[n]*0.001, -12000, +12000)
D[n] = (e[n]-e[n-1])/0.001
u[n] = clamp(1500*e[n] + 10*I[n] + 0*D[n], -12000, +12000)
current_cmd[n] = int16(clamp(u[n], -configured_current_limit, +configured_current_limit))
```

证据：`User/control/pid.c:43-67`，`pid_update()`；`User/motor/motor_c620.c:150-156`。积分限制限制的是误差积分 I，不是 Ki×I：默认积分项理论可到±120000，最终输出仍只到±12000。有独立 integral clamp，无按输出饱和停止积分、反算 anti-windup、积分分离。D表达式存在但 Kd=0，未产生微分控制贡献；无微分滤波。离线/禁用时重置 I、prev_error、out。无前馈、静摩擦补偿、加减速斜坡、slew-rate limit。这里只记录结构，不评价参数好坏。

## I. deadzone / saturation / accel / filter / delay / watchdog / 状态（Q14）

| 项目 | 当前真正行为 | 证据 |
|---|---|---|
| chassis speed limit | x/y独立±1，w±2；超时先置零再限幅 | `User/chassis/chassis.c:8-11,50-70` |
| 独立轮速上限/最小有效轮速 | 未发现；只有分轴限幅经IK间接约束 | `User/chassis/chassis.c:62-75`；`mecanum.c:17-24` |
| current saturation | 默认±12000，配置硬上限16000；最终signed int16计数 | `User/motor/motor_c620.c:13,51-65,150-153` |
| deadband / 最小电流补偿 | 未发现显式速度死区、最小启动电流、静摩擦补偿 | `User/control/pid.c:43-67`；`motor_c620.c:134-160` |
| 小命令 | 直接进入PI；浮点输出转int16向零截断，小于1 count可能为0；不是提升到最小PWM，也不是按速度阈值裁零 | 同上 |
| 零命令/超时 | 目标轮速0，但在线使能时PI继续；可能输出制动/残余积分电流，非强制电流0 | `chassis.c:52-55,93-96`；`motor_c620.c:150-157` |
| 加速/减速/slew/ramp | 未发现启用实现 | `chassis.c:62-96`；`pid.c:43-67` |
| filter/smoothing | 未发现命令、速度、输出低通或均值滤波；使用最新反馈保持 | `ros_cmd.c:64-75`；`motor_c620.c:97,150-151` |
| 指令保持 | 保存最新有效包，直至新包或超时；错误包不刷新 | `ros_cmd.c:78-97,160-180` |
| 通信timeout | unsigned(now−stamp)>300 ticks；正好300不超时，理想1ms调度下301起置零；stamp是解析时刻 | `ros_cmd.c:64-75,172-180`；`chassis.c:8,52-60` |
| motor反馈失联 | 每100ms检查计数是否增长；无增长则该轮offline，电流0、PID reset；其他轮继续 | `motor_c620.c:139-157` |
| 固定delay / delay compensation | 无显式固定延时模型、预测或包龄补偿；有10ms解析轮询和1ms控制调度 | `freertos.c:170-203` |
| 换向 | 直接改变有符号目标/电流，无换向等待或方向GPIO逻辑 | `mecanum.c:17-23`；`motor_c620.c:150-175` |
| enable / disable | 默认 `chassis_output_enable=1`；禁用会电流清零并reset，IK仍计算 | `chassis.c:16,70-96`；`motor_c620.c:150-157` |
| 开环模式 | 默认关闭；启用且output_enable时先stop_all，再给选定轮直接电流；默认轮0、200 counts、300个控制周期；结束关闭模式及output_enable | `chassis.c:17-21,79-92`；`motor_c620.c:118-131,180-187` |
| 急停/锁轮/刹车专用状态 | 未发现通信急停字段、独立急停状态机、机械锁/专用brake命令；零速PI不等价专用刹车模式 | `ros_cmd.c:78-97`；`chassis.c:44-98` |
| 硬件watchdog | IWDG/WWDG未启用；不能把命令超时等同硬件watchdog | `Core/Inc/stm32f4xx_hal_conf.h:58,72` |
| error state | CAN错误只计数；`Error_Handler()`关中断死循环，无先发零电流；C620自行失联保护UNKNOWN | `User/bsp/bsp_can.c:115-129`；`Core/Src/main.c:194-202` |

表中未全写的文件目录同前。反馈失联不是“最后反馈时间超过100ms”的判据：若某个窗口早期收到最后一帧，本次窗口检查仍在线，下一次才掉线；理想周期下最后反馈后约100–200ms才发现，调度抖动可加长。[推导] `motor_c620.c:139-147`。`last_feedback_ms=HAL_GetTick()`只是记录，在线逻辑未用它与RTOS tick相减。

小命令例：若在线、I=0、反馈=0，纯x包 x=0.00001，首轮速度目标幅值约0.000131579，PI浮点输出幅值约0.197370，转换成电流计数0；持续误差仍会积累积分。这是输出量化，不是固定输入deadzone；历史积分和反馈会改变结果。[推导] `mecanum.c:17-24`；`pid.c:52-63`；`motor_c620.c:151-153`。无法从它推导实车最小可动速度。

USB环形缓存512字节，有效容量511；满时丢弃当前回调剩余数据，drop_count只加一次而非逐丢字节。无帧收集超时。多个有效帧可能在一次扫描内覆盖同一个 latest_cmd，通常只剩最后一帧供之后控制使用，也可能被高优先级控制任务插入。常态无积压时，解析轮询和控制相位分别贡献约0–10ms及0–1ms等待，但不是端到端硬界限或固定11ms延时。证据：`User/bsp/bsp_usb_cdc.c:3-42`；`User/protocol/ros_cmd.c:100-157`；`Core/Src/freertos.c:58-70,170-203`。

## J. x/y scaling 与四轮补偿（Q15–Q16）

**源码未发现独立 lateral scaling。** 接收不缩放，x与y均限幅±1，IK的平移系数绝对值相同，四轮都除同一个0.076、用同一个减速比和相同PI参数。`CHASSIS_WZ_SET_SCALE` 是yaw公式参数且当前为0，不是横移补偿。无斜向修正、轮间增益、单轮速度/电流补偿。证据：`User/protocol/ros_cmd.c:91-97`；`User/chassis/chassis.c:9-11,62-75`；`User/chassis/mecanum.c:5-24`；`User/motor/motor_c620.c:40-48,95-97,150-153`。

## K. Isaac beta2 最小接口模型与可直接复用部分（Q17）

```text
Host command:
    实际ROS Twist → packet：UNKNOWN（缺少部署中的ROS桥接源码）
    仓库CLI vx/vy/wz → binary32 little-endian，scale=1
STM32 command:
    USB CDC，NUCB + 0x0C + ASCII 101 + float x,y,w + CRC8
Internal chassis command:
    最近一次有效包保持；解析时打RTOS时间戳
    age>300ms → (0,0,0)
    vx_internal = clip(x,-1,1)
    vy_internal = clip(y,-1,1)
    wz_internal = clip(w,-2,2)
Mecanum IK:
    [(-x-y-0.43w),(x-y-0.43w),(x+y-0.43w),(-x+y-0.43w)]/0.076
Wheel target:
    4个float；按设计为减速输出轴角速度；无独立轮速限幅
Wheel feedback:
    CAN rpm_raw * (2*pi/60)/(3591/187)，保持最新值
Wheel controller:
    1ms名义周期，四个独立PI(1500,10)，I限幅，输出限幅，int16量化
    online && enable → PI电流；否则0并reset
Motor output:
    CAN1 0x200，4个big-endian signed int16电流计数 → C620
    C620内部PWM/电流闭环及真实base motion：UNKNOWN
Real-world nonidealities explicitly implemented in code:
    分轴饱和；积分/电流饱和；float/电流量化；异步采样与保持；
    命令超时；分轮反馈在线门控；缓存丢数据/发送失败路径
Real-world nonidealities NOT identified by this code:
    实际速度增益、起动死区、加减速能力、时间常数、端到端延迟分布、
    轮地作用/滑移、负载响应、噪声幅度、驱动内部滤波与PWM参数均UNKNOWN
```

上述各模块证据分别见 B–J；这不是已经辨识出的实际动力学模型。可以直接复制**软件行为**：包协议、分轴clip、IK数值矩阵、100Hz通信扫描/1kHz控制的名义离散时序、命令hold与超时、反馈换算、默认PI与电流量化/限幅逻辑。几何0.076/0.43只可用作“复现固件IK”参数，不能替代已经实测的URDF几何。

若 Isaac 输入定义为 SI `[vx_cmd,vy_cmd,wz_cmd]`：可明确把它定义在**STM32 解码字段边界**，并以脚本的SI声明为暂定接口约定；这不等于已证明其与部署ROS节点完全一致。需要先确定真实坐标映射。纯 planar 速度接口可以复现clip/hold/timeout；若省略轮电流动力学，不能把12000电流限值直接翻译成base加速度限值，也不能把轮速PI参数直接用作base一阶时间常数。理想 IK 对应的目标速度不保证实车达到。

**不从源码凭空加入 first-order lag、物理deadzone、固定delay或noise 数值。** 没有显式实现不代表物理效应为零；仿真中省略它们须标注“尚未辨识的理想化”，不可宣称实车无这些效应。

## L. 必须补齐或回实验室标定的事项

| 未决项 | 状态/下一份证据 |
|---|---|
| 实际ROS Twist到包的转换、限幅、发送频率 | UNKNOWN；需部署中的ROS节点源码/配置，不必一定做硬件实验 |
| 当前实车固件是否等于本工作树、运行时参数是否被改 | UNKNOWN；需烧录版本/构建记录/运行参数读数 |
| 四轮ID到FL/FR/RL/RR、正转及yaw方向、滚子安装 | UNKNOWN；需接线/装配记录和单轮方向核对 |
| SI命令到实际base速度的增益与耦合，尤其横移 | UNKNOWN；需外部速度基准测量；不能以未调好PID下的指令直接当真值 |
| 几何有效半径、负载下半径、k实际含义、减速比和反馈rpm语义 | 数值常量已知，物理对应需器件资料/实测确认 |
| 小命令起动阈值、正反向差异、单轮差异 | UNKNOWN；源码无补偿不等于实物无差异 |
| 时间常数、加减速限值、端到端延迟/抖动、反馈刷新率 | UNKNOWN；需要带时间戳日志/阶跃或其他受控测试；本轮未执行 |
| 电流计数到A/力矩、C620内环/PWM/内部滤波、失联保护 | UNKNOWN；需对应驱动资料/固件/测量 |
| 滑移、载荷影响、噪声模型 | UNKNOWN；不能在本轮指定数值或断言存在何种规律 |

## M. 明显软件问题、潜在风险与单位风险（只报告）

1. **[源码+推导] 缺少NaN有效性检查。** CRC合法的float NaN会被接受；`limit_float()`比较不能拦截NaN，传播到IK/PI，污染积分，再转int16没有可依赖的正常控制语义。`User/protocol/ros_cmd.c:91-97`，`User/chassis/chassis.c:28-36`，`User/control/pid.c:52-63`，`User/motor/motor_c620.c:151-153`。未修改。
2. **[源码] CAN启动失败仍宣告started。** `bsp_can_init()`为void，配置/启动失败只计数return；调用者无条件`app_can_started=1`，服务不再重试。`User/bsp/bsp_can.c:18-49`，`User/app/app_main.c:18-23`。这是明确的错误状态传播缺口，不证明正常运行中已发生。
3. **[源码+推导] 积分限制不等于输出anti-windup。** I被限制到12000，Ki×I可到120000；输出饱和仍积累I，命令超时仅目标归零不reset。存在积分残留影响零速/反向响应的结构风险，不评价参数优劣。`User/control/pid.c:52-63`，`User/chassis/chassis.c:52-55,93`。
4. **[源码+推导] 陈旧包按解析时刻刷新“新鲜度”。** 无主机时间戳、序号、帧收集超时；缓存积压的旧包仍可刷新300ms timeout。`User/protocol/ros_cmd.c:64-75,100-157`。包解析失败重置时不会将当前失配字节重新当帧头，例如`NNUCB...`可丢掉重叠有效帧；不是无损重同步器（同文件104-119）。
5. **[源码] CAN发送失败不升级为控制状态。** 邮箱满会abort三个mailbox并丢弃当次发送；上层忽略返回值。`User/bsp/bsp_can.c:62-80`，`User/motor/motor_c620.c:177`。实际驱动保持上一输出多久UNKNOWN。
6. **[源码+推导] 调度超期时固定dt和真实时间可不符。** 任务持续加固定deadline、不处理`osDelayUntil`错误，PI一直使用0.001；不能认定每次真实间隔都为1ms。`Core/Src/freertos.c:170-203`；CMSIS `cmsis_os2.c:898-923`；`User/motor/motor_c620.c:46`。
7. **[源码+推导] encoder首帧基准和累计溢出边界。** 首帧>4096会先减圈；无长期int32累计溢出处理；只影响当前未使用的累计角度路径，速度来自rpm字段。`User/motor/motor_c620.c:40-42,82-97`。
8. **[源码] 开环测试支路不依赖通信超时/在线门控。** 目前默认关闭；若手动启用会用直接电流覆盖闭环，不应把闭环安全条件套到此分支。持续时间是循环计数，不是真正独立计时器。`User/chassis/chassis.c:17-21,79-93`。
9. **[UNKNOWN/单位风险]** 缺少真实ROS桥接、轮位/物理方向与驱动单位证据；r=0.076与实测75.3mm不同；k=0.43不能无条件当某条实测尺寸；电流counts不能当PWM或A。不能由“x=1.5/y=3才可靠运动”推出速度单位或lateral scale。

### Q1–Q17 答案索引

| 问题 | 简答 | 详细证据位置 |
|---|---|---|
| Q1 | 三个底盘分量vx/vy/wz | B |
| Q2 | 3个little-endian binary32，C float | B |
| Q3 | 协议scale=1，无固定整数缩放 | B/C |
| Q4 | 脚本明确声明vx/vy m/s；实车等值及历史ROS映射UNKNOWN | C |
| Q5 | 脚本明确声明wz rad/s；物理yaw等值及方向UNKNOWN | C/F |
| Q6 | x=1 → (-1,1,1,-1)/0.076 | C |
| Q7 | y=1 → (-1,-1,1,1)/0.076 | C |
| Q8 | w=1 → 四轮-0.43/0.076 | C |
| Q9 | 实际数组顺序四式见D | D |
| Q10 | r=0.076,k=0.43；轴距/轮距未分开定义 | E |
| Q11 | 条件米制比较：r大0.7mm，k相对半轴距+半轮距大5mm | E |
| Q12 | 计划1kHz，在线使能时PI执行；实测频率UNKNOWN | H |
| Q13 | 四轮同1500/10/0，dt0.001，状态各自独立 | H |
| Q14 | 有clip/量化/hold/timeout；无显式deadband/accel/filter | I |
| Q15 | x/y scale与限幅相同 | J |
| Q16 | 未发现单轮补偿，只有IK符号不同 | F/J |
| Q17 | 软件层可复现；真实运动增益/动态/坐标与桥接待补齐 | K/L |

验证：离线读取与公式计算，调用现有发送脚本的纯`build_frame()`函数核对三组21字节帧；未运行固件构建、下载、PID调参或硬件试车。JSON与本报告使用相同证据与不确定性边界。

文件完整性复核：178 个源码/配置文件 SHA-256 与审计读取后的基线一致；JSON 已解析验证，93 条结构化源码引用的文件和行号范围已核对。未修改原有源码。
