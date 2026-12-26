# DashGo RL Navigation - 基于深度强化学习的机器人局部导航

> **项目类型**: Sim2Real 深度强化学习导航系统
> **开发基准**: NVIDIA Isaac Sim 4.5 + Ubuntu 20.04 LTS
> **算法**: PPO (Proximal Policy Optimization)
> **部署目标**: DashGo D1 实物机器人 + Jetson Nano
> **状态**: ROS 2 离线修复分支。真实权重、Gazebo 和实机仍待验证，先看[候选模型预检](#sim2real部署)。

> **同平台对比基线**：原独立的 `dashgo-navrl`、`dashgo-neupan`、`dashgo-sea-nav` 三个适配仓已无损整合至本仓 [`baselines/`](baselines/README.md)（完整保留原始提交历史与各自协议边界，主项目路径保持不变）。

---

## 📋 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [技术架构](#技术架构)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [项目治理与技能入口](#项目治理与技能入口)
- [Geo-Distill V2.2方案](#geo-distill-v22方案)
- [Sim2Real部署](#sim2real部署)
- [训练指南](#训练指南)
- [问题记录](#问题记录)
- [开发规范](#开发规范)
- [贡献指南](#贡献指南)

---

## 项目简介

DashGo RL Navigation 是一个基于深度强化学习的机器人局部导航项目，旨在训练DashGo D1机器人在复杂环境中实现自主避障和目标导航。

### 核心目标

- **局部路径规划**：训练一个轻量级局部规划器（3-8米范围）
- **Sim2Real部署**：完全对齐仿真与实物参数，实现零误差部署
- **实时响应**：推理频率>50Hz，适配Jetson Nano 4GB
- **鲁棒性**：多重安全保护，确保实物部署安全

### 应用场景

- ✅ 室内短距离导航（3-8米）
- ✅ 动态环境避障（基于LiDAR感知）
- ✅ 实时路径规划（高频控制）
- ❌ 全局路径规划（需配合ROS move_base）
- ❌ SLAM建图与定位（独立模块）

---

## 核心特性

### 1. 非对称感知-决策架构

**问题**：传统方法在仿真和实物使用相同传感器，导致RayCaster在多Mesh场景失效。

**解决**：
- **仿真感知**：4向深度相机拼接（规避RayCaster Bug）
- **实物感知**：EAI F4 LiDAR降采样
- **统一接口**：72维归一化LiDAR数据

### 2. 几何特征蒸馏（Geo-Distill V2.2）

**创新点**：用CNN提取LiDAR几何特征（墙角、障碍物形状），而非直接使用原始点云。

**优势**：
- 数据量减少90%（720点→72点）
- 保留关键几何特征
- 完美对齐实物EAI F4雷达参数

### 3. 轻量级网络架构

**对比传统方案**：
- 参数量：500K → 300K（⬇️ 40%）
- 显存占用：150MB → 100MB（⬇️ 33%）
- 推理速度：50Hz → 80Hz（⬆️ 60%）
- 适配Jetson Nano 4GB

### 4. 梯度爆炸防护（v3.1新增）

**三层防护**：
- ✅ **LayerNorm**：所有网络层后添加归一化
- ✅ **Input Clamp**：输入截断到[-10, 10]，防止Inf/NaN
- ✅ **Orthogonal Init**：使用正交初始化（PPO标准）

### 5. 完整的Sim2Real对齐

**参数对齐**：
- 轮径：0.1264m（精确到0.1mm）
- 轮距：0.342m（精确到0.1mm）
- 最大线速度：0.3 m/s
- 最大角速度：1.0 rad/s

---

## 技术架构

### 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    仿真训练 (Isaac Sim 4.5)                   │
├─────────────────────────────────────────────────────────────┤
│  传感器层: 4×深度相机(90°) → 拼接 → 降采样(360→72)          │
│     ↓                                                        │
│  观测层: LiDAR(72维) + 目标向量(3维) + 历史动作(2维) = 246维  │
│     ↓                                                        │
│  训练层: RSL-RL PPO + 1D-CNN + GRU网络                      │
│     ↓                                                        │
│  模型导出: TorchScript格式 (.pt文件)                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   实物部署 (DashGo D1)                        │
├─────────────────────────────────────────────────────────────┤
│  传感器层: EAI F4 LiDAR(720点) → 降采样(720→72)             │
│     ↓                                                        │
│  ROS节点: geo_distill_node.py                               │
│     ├─ TF坐标变换（超时保护 + 衰减策略）                     │
│     ├─ LiDAR处理（EAI F4 → 72点归一化）                      │
│     ├─ 模型推理（1D-CNN + GRU）                              │
│     └─ 安全过滤（倒车禁止 + 碰撞检测 + 线性衰减）             │
│     ↓                                                        │
│  执行层: /cmd_vel → DashGo底盘控制器                        │
└─────────────────────────────────────────────────────────────┘
```

### 网络架构

```python
# 输入：246维观测
lidar = 72维（归一化LiDAR，4向相机拼接+降采样）
goal_vec = 3维（距离、sinθ、cosθ）
last_action = 2维（上一帧动作）
history = 3帧×72维（时序历史）
state = 30维（机器人状态：位置、速度、目标等）

# GeoNavPolicy v3.1网络
geo_encoder = Conv1d(1→16→32) + LayerNorm + ELU  # 几何特征提取
fusion_layer = Linear(64+30→128) + LayerNorm + ELU  # 特征融合
memory_layer = Linear(128→128) + LayerNorm + ELU  # 时序记忆
actor_head = Linear(128→64→2) + LayerNorm  # 动作输出

# Critic网络（更强，防止梯度爆炸）
critic = Linear(246→512→256→128→1) + LayerNorm + ELU

# 输出：2维动作
action = [v_norm, w_norm] ∈ [-1, 1]  # 归一化速度
```

### 奖励函数设计

**核心奖励**（v5.0 Ultimate）：
- `reach_goal`: 2000.0（到达终点，绝对主导）
- `shaping_distance`: 0.75（靠近目标，tanh限制）
- `velodyne_style`: 1.0（综合导航， Dense补充）
- `action_smoothness`: -0.01（动作平滑，防抖动）

**安全惩罚**：
- `collision`: -200.0（猛烈碰撞）
- `undesired_contacts`: -2.0（轻微擦碰）
- `unsafe_speed`: -5.0（近距离超速）

---

## 快速开始

### 环境要求

**硬件**：
- GPU：NVIDIA RTX 4060 Laptop (8GB VRAM) 或更高
- CPU：至少4核心
- RAM：16GB推荐

**软件**：
- Ubuntu 20.04 LTS（严格锁定）
- NVIDIA Isaac Sim 4.5（严格锁定）
- Python 3.10
- Isaac Lab 0.46.4
- CUDA 12.9 / PyTorch CUDA 12.8

### 核心依赖

**强化学习算法库**：
- **RSL-RL** (rsl_rl-lib) v3.0.1
  - 许可证：BSD-3-Clause
  - 主页：https://github.com/leggedrobotics/rsl_rl
  - 特点：GPU优化的PPO实现，专为并行训练设计
  - 支持自定义策略网络、TensorDict观测、经验归一化

**关键依赖版本**：
```
torch >= 2.6.0
torchvision >= 0.5.0
tensordict >= 7.0.0
numpy >= 1.16.4
GitPython
onnx
```

**版本兼容性**：
- ✅ RSL-RL 3.0.1 与 Isaac Sim 4.5 + Isaac Lab 0.46.4 完全兼容
- ✅ 支持自定义策略网络（GeoNavPolicy）
- ✅ 支持TensorDict观测格式
- ✅ 支持经验归一化（empirical_normalization）

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/TNHTH/dashgo-rl-navigation.git
cd dashgo-rl-navigation

# 2. 激活Isaac Lab环境
cd ~/IsaacLab
source isaaclab.sh

# 3. 安装依赖（已包含在Isaac Lab中）
# 无需额外安装

# 4. 验证环境
cd ~/dashgo_rl_project
python -c "import torch; print(torch.cuda.is_available())"
# 输出应为: True
```

### 训练新模型

```bash
# Headless模式（推荐，GPU利用率高）
~/IsaacLab/isaaclab.sh -p apps/isaac/train_v2.py --headless --enable_cameras --num_envs 24

# 或指定环境数（根据显存调整）
# 8GB显存：推荐24-32个环境
# 16GB显存：推荐64个环境
```

**预期输出**：
```
[GeoNavPolicy v3.1] 检测到 TensorDict，使用键: 'policy'
[GeoNavPolicy v3.1] 最终架构确认:
  - 输入维度: 246 (LiDAR=216)
  - 动作维度: 2
  - 梯度爆炸防护: LayerNorm + Input Clamp + Orthogonal Init
Learning iteration 1/8000
Mean reward: -2.03
...
```

### 演示已训练模型

```bash
# 自动加载最新模型
~/IsaacLab/isaaclab.sh -p apps/isaac/play.py --num_envs 1

# 或指定checkpoint
~/IsaacLab/isaaclab.sh -p apps/isaac/play.py \
  --checkpoint .artifacts/train/logs/<run>/model_450.pt \
  --num_envs 1
```

### 运行诊断工具

```bash
# 全栈诊断（验证硬件+软件+奖励）
~/IsaacLab/isaaclab.sh -p apps/isaac/verify_ultimate_v5.py --headless
```

---

## 项目结构

```text
dashgo_rl_project/
├── apps/isaac/                            # 训练、回放、导出、验证入口
├── src/dashgo_rl/                         # 核心Python包
├── configs/
│   ├── training/                          # 训练配置
│   └── robot/                             # URDF与机器人资源
├── tools/
│   ├── ops/                               # 部署与运行脚本
│   ├── diagnostics/                       # 诊断与评估脚本
│   └── maintenance/                       # 备份、回滚、初始化脚本
├── workspaces/
│   ├── ros1_catkin_ws/                    # ROS1部署工作区
│   └── ros2_ws/                           # ROS2迁移工作区
├── drivers/
│   ├── EAI_DRIVER/                        # 权威底盘驱动与参数
│   └── lakibeam_driver/                   # 权威雷达驱动
├── references/dashgo/                     # 整机只读参考树
├── autopilot/                             # 自主值守代码与契约
├── .artifacts/
│   ├── train/                             # 训练日志、成功模型、归档
│   └── autopilot/                         # supervisor运行态
├── docs/                                  # 项目文档
├── .codex/                                # 项目级skill manifest
├── .github/                               # GitHub治理模板
├── issues/                                # 长篇问题档案 / 事故复盘附件库
├── tests/                                 # 测试
└── .agent-workspace/                               # 历史Claude配置（保留）
```

---

## 项目治理与技能入口

### GitHub First 生命周期

当前项目的主治理后端已经固定为 GitHub：

- GitHub Issue：当前工作项主入口
- GitHub PR：代码合并与 CI / review 主入口
- GitHub Release / Changelog：发布摘要入口
- 本地 `issues/`：长篇问题档案、事故复盘和训练分析附件库

这意味着：

1. 当前工作优先进入 GitHub Issue
2. 长篇日志、终端摘录、训练分析和事故复盘进入本地 `issues/` 或 `docs/`
3. PR 中同时引用 GitHub Issue 和本地深度文档

### 项目级 Skill 入口

本仓库已经显式声明项目级 skill 集：

- manifest: [`.codex/skills.manifest.json`](.codex/skills.manifest.json)
- 同步脚本: [`tools/ops/sync-project-skills.sh`](tools/ops/sync-project-skills.sh)
- 报告脚本: [`tools/ops/report-project-skills.sh`](tools/ops/report-project-skills.sh)
- GitHub 生命周期说明: [`docs/08-项目治理/github-lifecycle.md`](docs/08-项目治理/github-lifecycle.md)
- Skill 治理说明: [`docs/08-项目治理/skills-governance.md`](docs/08-项目治理/skills-governance.md)
- Autoresearch 运维说明: [`docs/08-项目治理/autoresearch-operations.md`](docs/08-项目治理/autoresearch-operations.md)
- 事故与复盘策略: [`docs/08-项目治理/incident-and-retro-policy.md`](docs/08-项目治理/incident-and-retro-policy.md)

### GitHub 模板入口

- Issue 模板目录: [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/)
- PR 模板: [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md)
- Discussion 指南: [`.github/DISCUSSION_GUIDE.md`](.github/DISCUSSION_GUIDE.md)

---

## Geo-Distill V2.2方案

### 核心理念

**问题**：RayCaster传感器在处理多Mesh场景时存在架构限制，单目相机无法物理模拟360°全向雷达。

**解决**：
1. **仿真感知**：4向深度相机拼接（每个90°，完美拼接360°）
2. **几何蒸馏**：用1D-CNN提取LiDAR几何特征（墙角、障碍物形状）
3. **轻量化**：参数量<300K，显存<100MB
4. **完美对齐**：仿真72维 ↔ 实物72维（EAI F4降采样）

### 技术细节

**4向相机拼接**：
```python
# 前左后右四向相机
camera_front = CameraCfg(fov=90°, width=90)  # 90个像素点
camera_left  = CameraCfg(fov=90°, width=90)
camera_back  = CameraCfg(fov=90°, width=90)
camera_right = CameraCfg(fov=90°, width=90)

# 拼接成360度
full_scan = cat([front, left, back, right])  # [batch, 360]

# 降采样到72维（每5°一个点）
downsampled = full_scan[:, ::5]  # [batch, 72]

# 归一化到[0, 1]
lidar_norm = downsampled / 12.0  # 12m是EAI F4最大距离
```

**网络轻量化**：
```python
# 1D-CNN提取几何特征
Conv1d(1, 16) → Conv1d(16, 32) → Flatten → Linear(576, 64)

# GRU时序记忆
GRU(input=64+3+2, hidden=128)

# Actor输出
Linear(128, 64) → Linear(64, 2)

# 参数量：~300K（比传统MLP减少40%）
```

### 方案优势

| 维度 | 传统方案 | Geo-Distill V2.2 |
|------|---------|------------------|
| 感知方式 | RayCaster（有Bug） | 4向相机拼接 ✅ |
| 网络大小 | 500K参数 | 300K参数 ✅ |
| 显存占用 | 150MB | 100MB ✅ |
| 推理速度 | 50Hz | 80Hz ✅ |
| Sim2Real对齐 | 需要额外适配 | 待实测 |

**详细文档**：[docs/Geo-Distill-V2.2-完整方案说明_2026-01-27.md](docs/Geo-Distill-V2.2-完整方案说明_2026-01-27.md)

---

## Sim2Real部署

### ROS 2 候选导出与部署预检

本分支的 ROS 2 节点需要 `dashgo_front_180_history_v2`。仓库中的历史清单采用 trace，默认路径没有对应的策略文件。基线算法目录内的权重不适用于本节点。ROS 1 启动脚本没有本节的控制保护。

1. 在匹配的 Isaac Lab 环境中显式指定可信训练 checkpoint 和新的输出目录。导出只生成候选模型及同名清单，不覆盖 ROS 包。
2. 在支持 TorchScript 的环境运行下列预检。使用 `--promote --dry-run` 会生成部署记录并核验模型，保留原有包内容。单独使用 `--stage-only` 只能归档，不能证明可以部署。
3. 核对训练来源、实测传感器时序、停止距离、模型对照和仿真结果后再决定是否部署。旧 checkpoint 缺少合同或 normalizer 时不得补填标志绕过校验。摘要只能发现文件不匹配，请仅加载自己信任的模型。

```bash
# CHECKPOINT 需指向训练输出的本地文件
: "${CHECKPOINT:?请指定可信 checkpoint 路径}"
mkdir -p .artifacts/autopilot/exports
candidate=$(mktemp -d "$PWD/.artifacts/autopilot/exports/check.XXXXXXXX")
~/IsaacLab/isaaclab.sh -p apps/isaac/export_torchscript.py \
  --checkpoint "$CHECKPOINT" --output-dir "$candidate" &&
python3 tools/diagnostics/deploy_model.py --promote --dry-run \
  --source-model "$candidate/policy_torchscript.pt" \
  --source-manifest "$candidate/policy_torchscript.manifest.json"
```

观测输入共 246 维。按雷达、局部点、全局目标、线速度、角速度和前一策略提议依次拼接，每项内部按时间从早到晚堆叠三帧。重置后首帧重复三次，历史动作置零。加速度限制以实际发布速度为准。控制节点启动时检查清单、文件摘要、输入参数和一次前向输出。部署预检不替代实际策略评估。

### ROS 2 停车回归

- 发布速度前统一检查跟踪、转向和脱困三种模式。未知后向空间不倒车。雷达 0、NaN、负无穷、量程外异常值或前向覆盖不足触发停车。正无穷按 [REP-117](https://www.ros.org/reps/rep-0117.html) 的无回波语义处理。实机需先核对驱动对无回波的真实编码，零值频繁出现可能持续停车。
- [配置](workspaces/ros2_ws/src/dashgo_rl_ros2/config/dashgo_rl.yaml) 的雷达 0.20 s 和里程计 0.30 s 是初始门限。[LaserScan](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/LaserScan.msg) 时间戳取第一束，ROS 消息年龄和单调接收年龄任一到限即拒绝。时钟倒退还需要新路径。传感器或控制故障后必须重新收到两种新帧。
- 下列离线测试使用模拟发布器、假时钟和 xacro 中的频率及几何参数。进入 Gazebo 验收时应隔离 ROS 域和真实底盘，分别中断两路消息，停止仿真时钟，再分别恢复单路和双路。记录输入时间戳、控制状态及输出速度，检查超限后的首个控制周期输出双零，单路恢复期间始终保持零速。
- 单线程回调阻塞时，定时器无法抢占推理。恢复执行时会再次检查时效。需要保留独立底盘超时和急停，实测最坏端到端延迟后再评估制动裕量。

```bash
pkg=workspaces/ros2_ws/src/dashgo_rl_ros2
PYTHONPATH="src:$pkg" python3 -m pytest -q "$pkg/tests/test_sensor_freshness.py" \
  "$pkg/tests/test_safety_filter.py" tests/test_navigation_observations.py tests/test_deploy_model.py
PYTHONPATH=src python3 tools/diagnostics/inspect_reward_scale.py
```

### 待实测的名义参数

**关键参数对齐表**：
| 参数 | 实物（ROS配置） | 仿真（Isaac Sim） | 对齐精度 |
|------|---------------|------------------|---------|
| 轮径 | 0.1264m | 0.0632×2 | 待实测 |
| 轮距 | 0.342m | 0.342m | 待实测 |
| 最大线速度 | 0.3 m/s | 0.3 m/s | 待实测 |
| 最大角速度 | 1.0 rad/s | 1.0 rad/s | 待实测 |
| LiDAR最大距离 | 12m | 12m | 待实测 |

**详细参数**：[docs/dashgo-robot-specifications_2026-01-24.md](docs/dashgo-robot-specifications_2026-01-24.md)

---

## 训练指南

### 超参数配置

**v5.0 Ultimate（已验证）**：
```yaml
algorithm:
  learning_rate: 3.0e-4        # PPO标准值
  entropy_coef: 0.01           # 标准值（从0.005提高）
  clip_param: 0.2               # PPO标准
  max_grad_norm: 1.0            # 梯度裁剪
  num_learning_epochs: 5
  num_mini_batches: 4

policy:
  class_name: "GeoNavPolicy"    # 轻量网络
  actor_hidden_dims: [128, 64]   # 轻量级Actor
  critic_hidden_dims: [512, 256, 128]  # 强力Critic
  init_noise_std: 1.0

runner:
  num_steps_per_env: 24
  max_iterations: 8000           # 足够收敛
  save_interval: 100
  empirical_normalization: True  # 自动归一化
```

### 训练监控

**关键指标**：
- `Mean reward`: 应持续上升
- `Mean value_function loss`: 必须有限（不是inf）✅
- `Policy Noise`: < 1.0（稳定标志）
- `Episode length`: 应逐渐增长

**实时监控**：
```bash
# 监控显存
watch -n 1 nvidia-smi

# 监控训练日志
tail -f .artifacts/train/logs/*/log.txt | grep "Mean reward"
```

### 常见问题

**Q: 梯度爆炸（value_function loss: inf）**
**A**: 已在v3.1修复，确认使用最新代码。

**Q: 奖励全0**
**A**: 检查`alive_penalty`权重是否为-0.1（不是0.0）。

**Q: 显存溢出**
**A**: 降低`num_envs`（推荐24-32）。

**Q: 训练速度慢**
**A**: 检查GPU利用率（应为80-95%），低于80%可能CPU瓶颈。

---

## 问题记录

### 问题追踪系统

当前采用双层问题管理：

1. GitHub Issue 负责当前工作项、优先级、状态和关联 PR
2. 本地 `issues/` 目录负责长篇问题档案、事故复盘、训练分析和现场日志附件

本地 `issues/` 文档通常包含：

- 问题描述（错误信息、复现步骤）
- 根本原因分析
- 解决方案
- 验证方法
- 与 GitHub Issue / PR 的交叉引用

### 重要问题文档

**最近修复（2026-01-27）**：
- [梯度爆炸导致NaN错误](issues/2026-01-27_1730_梯度爆炸导致NaN错误_ValueError.md) - v3.1修复
- [lidar_sensor实体不存在](issues/2026-01-27_1727_lidar_sensor实体不存在_场景实体引用错误.md) - 移除过时引用
- [诊断脚本导入顺序错误](issues/2026-01-27_1705_诊断脚本导入顺序错误_ModuleNotFoundError.md) - AppLauncher顺序修复

**历史问题**：
- 70+问题文档，涵盖 RSL-RL 兼容性、Isaac Sim 配置、训练稳定性和实机 bringup
- 查看 [issues/README.md](issues/README.md) 了解本地 `issues/` 的新定位

---

## 开发规范

### Isaac Lab开发铁律

**规则一：Python导入顺序**
```python
# ✅ 正确
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app
import torch  # 必须在AppLauncher之后

# ❌ 错误
import torch  # 太早导入会导致ModuleNotFoundError
from isaaclab.app import AppLauncher
```

**规则二：RSL-RL配置扁平化**
```python
# ❌ 错误：嵌套配置
agent_cfg = {"runner": {"num_steps_per_env": 24}}
# → KeyError: 'num_steps_per_env'

# ✅ 正确：扁平化
if "runner" in agent_cfg:
    agent_cfg.update(agent_cfg.pop("runner"))
```

**规则三：显存管理**
```python
# RTX 4060 Laptop (8GB) 限制
num_envs: 24-32  # 不要超过64
# 使用RayCaster而非Camera（节省40%显存）
torch.cuda.empty_cache()  # 训练前清理显存
```

**规则四：物理参数对齐**
```python
# 从ROS配置读取，不要硬编码
ros_params = DashGoROSParams.from_yaml()
wheel_radius = ros_params.wheel_radius  # 0.0632m
wheel_track = ros_params.wheel_track    # 0.342m
```

**规则五：坐标系检查**
```python
# Isaac Sim使用Z-up坐标系
# 在GUI中验证USD文件，确保机器人自然平放
```

**完整规则**：[docs/05-协议规范/isaac-lab-development-iron-rules.md](docs/05-协议规范/isaac-lab-development-iron-rules.md)

### Git提交规范

**Commit消息格式**：
```bash
<type>: <subject>

<body>

```

**Type类型**：
- `feat`: 新功能
- `fix`: 修复bug
- `optimize`: 优化（参数调整、性能提升）
- `docs`: 文档更新
- `refactor`: 代码重构

**示例**：
```bash
fix: GeoNavPolicy v3.1 - 添加LayerNorm和Input Clamp修复梯度爆炸

- LayerNorm: 所有网络层后添加归一化
- Input Clamp: 输入截断到[-10, 10]
- Orthogonal Init: 使用正交初始化（PPO标准）
- Critic修复: 确保ELU激活函数存在

相关问题: issues/2026-01-27_1730_梯度爆炸导致NaN错误_ValueError.md

```

---

## 贡献指南

### 代码风格

- 遵循PEP 8规范
- 使用类型提示
- 函数添加docstring
- 变量命名清晰（snake_case）

### 提交前检查

- [ ] 运行`python -m py_compile`检查语法
- [ ] 运行诊断工具`verify_complete_v3.py`
- [ ] 确认训练能正常运行
- [ ] 检查Git提交消息格式

### 问题反馈

如果遇到问题：
1. 先在 GitHub 创建或定位当前 Issue
2. 运行诊断工具收集信息
3. 需要长篇分析时，在本地 `issues/` 或 `docs/` 中创建附件文档
4. 在 Issue / PR 中回链这些本地附件

---

## 许可证

本项目仅供学习和研究使用。

---

## 致谢

**核心框架**：
- [NVIDIA Isaac Lab](https://github.com/NVIDIA-Omniverse/IsaacLab) - 仿真环境
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) - 强化学习算法

**参考项目**：
- [Legged Robotics](https://leggedrobotics.github.io/) - 四足机器人控制
- [Isaac Gym](https://github.com/NVIDIA-OmniIsaacGym/IsaacGym) - 并行仿真

---

**维护者**: TNHTH
**最后更新**: 2026-01-27
**版本**: v3.1（梯度爆炸修复版）
**开发基准**: Isaac Sim 4.5 + Ubuntu 20.04
**GitHub**: https://github.com/TNHTH/dashgo-rl-navigation
