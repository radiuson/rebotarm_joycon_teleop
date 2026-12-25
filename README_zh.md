# rebotarm_joycon_teleop

用一只任天堂 Joy-Con 遥操作 Seeed **reBot Arm B601-RS**：

- 摇杆移动夹爪头，手柄的 IMU 控制夹爪头指向；
- 按键负责开合夹爪、急停，以及沿避碰路径回到初始位姿。

[English](README.md)

这是社区项目，与 Seeed Studio、任天堂没有关系。

**已在真机上验证**（2026 年 12 月）。ROS 2 节点在一台 reBot Arm B601-RS 上运行，环境是：

- Ubuntu 24.04（内核 6.17）、ROS 2 Jazzy；
- reBotArmController_ROS2 的 `main`，合并了它的 PR #7，并打上 `driver_patch/` 里的补丁；
- PEAK PCAN-USB 适配器，1 Mbit/s；
- 左手 Joy-Con。

在真机上确认过：摇杆和上下移动的方向，用 Minus 回零（夹爪全程保持水平），以及 Ctrl+C 退出（回零、失能、停驱动）。还没在真机上试过的：右手 Joy-Con 配合 ROS 节点，以及本仓库里的 LeRobot 插件。同一套控制逻辑的早期版本，曾经通过 LeRobot 在真机上使用过。

仓库包括三部分：

| 目录 | 内容 |
|---|---|
| [`rebotarm_joycon_teleop/`](rebotarm_joycon_teleop) | ROS 2（Jazzy）包，通过 Seeed 的 ROS 2 驱动（[reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2)）控制机械臂。包里的控制核心不依赖 ROS。 |
| [`driver_patch/`](driver_patch) | Seeed 驱动的一个小补丁，增加一个流式关节目标话题。ROS 节点要用到它。 |
| [`lerobot_plugin/`](lerobot_plugin) | 可选。LeRobot 插件，用 `--teleop.type=rebot_joycon` 提供同样的遥操作；另带一个 MuJoCo 数字孪生，不接硬件也能录数据集。 |

## 工作方式

1. 节点通过 Linux 内核自带的 `hid_nintendo` 驱动（evdev）读取 Joy-Con，不需要 DKMS 驱动或 `joycond`。
2. 节点把摇杆、按键和 IMU 换算成夹爪头的目标位姿，再用机械臂的 MuJoCo 模型求逆运动学。
3. 每一步都要先检查会不会碰到桌面、会不会自碰撞，检查不过的那一步直接丢弃。
4. 节点以 30 Hz 把六个关节和夹爪的目标发到 `/<ns>/joint_position_target`。打过补丁的驱动用自己的位置环和重力补偿跟踪这些目标。

节点从不使能或失能电机。注意，Seeed 的驱动一启动就会使能全部电机（见下文）。

## 环境要求

- Ubuntu 24.04、ROS 2 Jazzy，内核要带 `hid_nintendo`（5.16 及以上）。
- 编译好的 [reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2) 工作空间，并打上 `driver_patch/` 里的补丁。机械臂模型取自其中的 `rebotarm_mujoco_rs` 和 `rebotarm_bringup` 包。
- 一只 Joy-Con（左右都行），已经通过蓝牙配对。当前用户要能读 `/dev/input/event*`：执行 `sudo usermod -aG input $USER`，然后重新登录。
- ROS 用的是系统 Python，需要给它装这些包：
  ```bash
  sudo apt install python3-evdev python3-numpy
  python3 -m pip install --user --break-system-packages --no-deps mujoco==3.3.7
  ```
  `--no-deps` 是为了保留 apt 装的 numpy。节点只用 MuJoCo 做计算，用不到它的显示窗口。

## 安装

```bash
# 1. 给 Seeed 驱动打补丁并重新编译
cd ~/rebot_ros2_ws                        # 你的 reBotArmController_ROS2 工作空间
git apply /path/to/rebotarm_joycon_teleop/driver_patch/0001-*.patch
colcon build --symlink-install --packages-select rebotarmcontroller

# 2. 在单独的工作空间里编译本包，叠加在驱动工作空间之上
mkdir -p ~/joycon_ws/src && cd ~/joycon_ws/src
git clone https://github.com/radiuson/rebotarm_joycon_teleop.git
cd ~/joycon_ws
source /opt/ros/jazzy/setup.bash && source ~/rebot_ros2_ws/install/setup.bash
colcon build --symlink-install --packages-select rebotarm_joycon_teleop
source install/setup.bash
```

补丁改了什么，见 [`driver_patch/README.md`](driver_patch/README.md)。

第一次使用前，先检查手柄：

```bash
ros2 run rebotarm_joycon_teleop joycon_probe 30     # 按键和摇杆方向（左手柄加 --left）
ros2 run rebotarm_joycon_teleop imu_check           # 陀螺仪三个轴的符号，应输出 best: (1, 1, 1)
```

## 不接机械臂试用

Seeed 的模拟驱动也支持这个话题。它启动时所有关节都恰好是 0。真机不会报这种读数，所以节点会把它当成没有反馈，一直等待。这时要显式给出起始位姿：

```bash
ros2 launch rebotarm_bringup fake_rs_bringup.launch.py use_rviz:=true
ros2 run rebotarm_joycon_teleop joycon_teleop --ros-args \
  -p arm_namespace:=rebotarm_rs -p side:=right -p "expected_start_deg:=[0.0,0.0,0.0,0.0,0.0,0.0]"
```

## 在真机上运行

> **启动 Seeed 驱动就会使能全部电机。** `bringup.launch.py` 一连上电机，就会使能所有电机并保持当前姿态，不需要再调用 enable 服务。启动驱动之前，先确认机械臂周围没有人和障碍物。

```bash
# 终端 1：遥操作（会等待驱动启动）
ros2 launch rebotarm_joycon_teleop joycon_teleop.launch.py side:=right
# 终端 2：驱动，启动即上电（CAN 的配置见 Seeed 的 README）
ros2 launch rebotarm_bringup bringup.launch.py model:=rs channel:=can0
```

- 节点会等到拿到有效的关节读数，再把实测姿态作为起始目标，所以机械臂不会跳。
- 如果驱动没停、电机被失能了，可以用 `ros2 service call /rebotarm/enable std_srvs/srv/Trigger` 重新使能。
- 电源开关要放在手边。HOME 只是遥操作程序里的软件急停。

### 退出：先停遥操作，再停驱动

1. 在**遥操作**终端按 Ctrl+C。机械臂沿避碰路径回到初始位姿，再按一次 Ctrl+C 就停在原地。回零后电机仍然使能，机械臂停在收拢的零位。
2. 失能电机：`ros2 service call /rebotarm/disable std_srvs/srv/Trigger`。只在零位做这一步：失能后电机不出力，机械臂会因自重落下。
3. 停驱动（在驱动终端按 Ctrl+C）。

**不要先停驱动，也不要两个一起停。** Seeed 驱动退出时，会从当前姿态执行它自带的 `safe_home`，这条路径不做碰撞检查：手腕转着的时候折叠，腕部下方可能撞到大臂。做完第 2 步再停驱动，驱动看到电机已失能，就会跳过 `safe_home`。

## 操作方式

站在机器人后面，竖着拿手柄：摇杆朝上，按键朝向自己。用左手柄时，括号里的键代替右手柄上对应的键。

| 输入 | 动作 |
|---|---|
| 摇杆 | 夹爪头沿底座坐标轴前后、左右水平移动 |
| X / B（↑ / ↓） | 上升 / 下降 |
| 按住 R（L） | 夹爪头的指向跟随手柄从按下那一刻起的转动：手柄顶端前倾，夹爪头低头；左右扭，夹爪头左右转。松开后姿态保持 |
| Y / A（← / →） | 夹爪头绕自身轴旋转 |
| ZR（ZL） | 夹爪开 / 合切换 |
| HOME（截图键） | **急停**：停在实测位置，之后忽略所有输入；按住 2 秒解除。手柄断线也会触发急停 |
| PLUS（Minus） | 沿避碰路径回到初始位姿；再按一次取消 |

摇杆移动的是夹爪头根部，也就是夹爪头和腕部的连接处，同时保持夹爪头朝向不变。所以无论手腕转到什么角度，整个夹爪头都是刚性平移。保持当前高度够不到时，夹爪头会稍微升降，保证移动是水平的。只转动、不推摇杆时，只有腕部三个关节动。

## 安全检查

每一步发出之前，节点会检查：

- **桌面**：所有连杆和夹爪的最低点要比 `table_z` 高出 `table_margin`（默认 5 mm）。底座直接放在桌面上时用 `table_z: 0.0`。桌面比底座高或低时，按底座坐标系填实际高度，单位是米。
- **自碰撞**：腕部和夹爪与大臂、底座之间至少保持 `self_margin`（5 mm）。
- **关节限位和速度**：每个控制周期的关节变化不超过 `max_joint_step_deg`（30 Hz 下为 2°）。驱动端还会拒绝离实测位置超过 `joint_target_max_jump`（0.35 rad）的目标。
- **工作空间**：夹爪尖端限制在一个较大的盒子里，实际上起限制作用的是臂展。

检查不过的那一步直接丢弃，节点会在日志里说明原因（有限频）。

## 参数

全部参数见 [`config/joycon_teleop.yaml`](rebotarm_joycon_teleop/config/joycon_teleop.yaml)，说明写在 [`controller.py`](rebotarm_joycon_teleop/rebotarm_joycon_teleop/controller.py) 里。常用的有：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `arm_namespace` | `rebotarm` | 驱动的命名空间（模拟驱动是 `rebotarm_rs`） |
| `side` | `right` | 用哪只手柄 |
| `lin_speed_mps`、`z_speed_mps` | 0.06、0.04 | 夹爪头移动速度 |
| `rot_speed_dps` | 40 | Y / A 的旋转速度 |
| `table_z`、`table_margin` | 0.0、0.005 | 桌面高度和余量（m） |
| `imu`、`imu_gain` | true、1.0 | 按住 R/L 时用 IMU 控制指向；转角比例 |
| `roll_sign` | -1 | Y / A 方向反了就改成 1 |
| `home_on_exit` | true | Ctrl+C 时先回零 |
| `expected_start_deg` | （不设） | 启动前单独读到的姿态（度）；第一帧读数与它的偏差必须在 3° 以内 |

## 不用 ROS

`rebotarm_joycon_teleop.controller.JoyConArmController` 只依赖 numpy、evdev 和 mujoco。用法：

1. 用 `observe(q_rad, gripper)` 输入实测关节角；
2. 按控制频率调用 `tick()`；
3. 把返回的 `(q_rad, gripper)` 发给机械臂。

`lerobot_plugin/` 里的 LeRobot 插件就是这样实现的。在 ROS 工作空间之外使用时，要把 `REBOT_DEVARM_DIR` 设为 [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) 仓库的本地路径，程序才能找到机械臂模型。

## 许可证

Apache-2.0。机械臂模型在运行时从 Seeed 的仓库加载，本仓库不包含模型文件。
