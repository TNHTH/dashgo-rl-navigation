from __future__ import annotations

import os
import time
import traceback
from collections import deque
from typing import Optional

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformException, TransformListener

from .controller_core import (
    ObservationBuffer,
    compute_velocity_scaled_lookahead,
    encode_goal_vector,
    process_lidar_ranges,
    scale_linear_speed_by_heading,
    select_progressive_waypoint_index,
    should_enter_turn_in_place,
    should_hold_for_plan,
    should_trigger_recovery,
)
from .model_contract import load_verified_policy
from .safety_filter import DynamicsSafetyFilter, checked_scan, sector_min
from .sensor_watchdog import SensorWatchdog

try:
    import torch
except ImportError:  # pragma: no cover - 运行期依赖，单元测试可跳过
    torch = None


class GeoNavNode(Node):
    """DashGo TorchScript 模型控制节点。"""

    def __init__(self) -> None:
        super().__init__("geo_nav_node")

        package_share = get_package_share_directory("dashgo_rl_ros2")
        default_model_path = os.path.join(package_share, "models", "policy_torchscript.pt")

        self.declare_parameters(
            namespace="",
            parameters=[
                ("model_path", default_model_path),
                ("control_rate", 20.0),
                ("scan_timeout_sec", 0.20),
                ("odom_timeout_sec", 0.30),
                ("max_lin_vel", 0.3),
                ("max_ang_vel", 1.0),
                ("max_lin_acc", 1.0),
                ("max_ang_acc", 0.6),
                ("max_reverse_speed", 0.15),
                ("max_lidar_range", 12.0),
                ("lidar_dim", 72),
                ("single_obs_dim", 82),
                ("history_len", 3),
                ("waypoint_dist", 1.0),
                ("forward_lookahead_min", 0.6),
                ("forward_lookahead_gain", 3.0),
                ("forward_lookahead_max", 1.2),
                ("reverse_lookahead_min", 0.45),
                ("reverse_lookahead_gain", 2.0),
                ("reverse_lookahead_max", 0.8),
                ("goal_reached_dist", 0.25),
                ("near_goal_dist", 0.35),
                ("goal_reached_speed", 0.08),
                ("near_goal_speed", 0.05),
                ("goal_obs_max_dist", 8.0),
                ("waypoint_obs_max_dist", 1.0),
                ("heading_guard_enabled", True),
                ("heading_guard_slowdown_angle_deg", 45.0),
                ("heading_guard_turn_in_place_angle_deg", 95.0),
                ("turn_in_place_min_ang_vel", 0.35),
                ("strict_mode", True),
                ("plan_required", True),
                ("goal_frame", "map"),
                ("plan_stale_timeout_sec", 0.5),
                ("status_topic", "/dashgo/controller_status"),
                ("plan_status_topic", "/dashgo/plan_status"),
                ("recovery_enabled", True),
                ("recovery_front_blocked_dist", 0.28),
                ("recovery_rear_safe_dist", 0.30),
                ("recovery_goal_min_dist", 0.40),
                ("recovery_reverse_speed", 0.08),
                ("recovery_turn_speed", 0.80),
                ("recovery_cooldown_sec", 2.0),
                ("recovery_commit_sec", 1.5),
                ("recovery_side_sector_deg", 70.0),
                ("recovery_progress_window_sec", 1.0),
                ("recovery_min_progress", 0.05),
                ("recovery_min_forward_intent", 0.10),
                ("safety_filter_enabled", True),
                ("goal_topic", "/goal_pose"),
                ("legacy_goal_topic", "/move_base_simple/goal"),
                ("plan_topic", "/dashgo/global_plan"),
                ("cmd_vel_topic", "/cmd_vel"),
                ("scan_topic", "/scan"),
                ("odom_topic", "/odom"),
                ("base_frame", "base_link"),
            ],
        )

        self.model_path = str(self.get_parameter("model_path").value) or default_model_path
        self.watchdog = SensorWatchdog(
            float(self.get_parameter("scan_timeout_sec").value),
            float(self.get_parameter("odom_timeout_sec").value),
        )
        self._scan_geometry = None
        self._policy_scan = None
        self.control_rate = float(self.get_parameter("control_rate").value)
        self.dt = 1.0 / self.control_rate
        self.max_v = float(self.get_parameter("max_lin_vel").value)
        self.max_w = float(self.get_parameter("max_ang_vel").value)
        self.max_acc_lin = float(self.get_parameter("max_lin_acc").value)
        self.max_acc_ang = float(self.get_parameter("max_ang_acc").value)
        self.max_reverse_speed = float(self.get_parameter("max_reverse_speed").value)
        self.max_lidar_range = float(self.get_parameter("max_lidar_range").value)
        self.lidar_dim = int(self.get_parameter("lidar_dim").value)
        self.single_obs_dim = int(self.get_parameter("single_obs_dim").value)
        self.history_len = int(self.get_parameter("history_len").value)
        self.total_input_dim = self.single_obs_dim * self.history_len
        self.waypoint_dist = float(self.get_parameter("waypoint_dist").value)
        self.forward_lookahead_min = float(self.get_parameter("forward_lookahead_min").value)
        self.forward_lookahead_gain = float(self.get_parameter("forward_lookahead_gain").value)
        self.forward_lookahead_max = float(self.get_parameter("forward_lookahead_max").value)
        self.reverse_lookahead_min = float(self.get_parameter("reverse_lookahead_min").value)
        self.reverse_lookahead_gain = float(self.get_parameter("reverse_lookahead_gain").value)
        self.reverse_lookahead_max = float(self.get_parameter("reverse_lookahead_max").value)
        self.goal_reached_dist = float(self.get_parameter("goal_reached_dist").value)
        self.near_goal_dist = float(self.get_parameter("near_goal_dist").value)
        self.goal_reached_speed = float(self.get_parameter("goal_reached_speed").value)
        self.near_goal_speed = float(self.get_parameter("near_goal_speed").value)
        self.goal_obs_max_dist = float(self.get_parameter("goal_obs_max_dist").value)
        self.waypoint_obs_max_dist = float(self.get_parameter("waypoint_obs_max_dist").value)
        self.heading_guard_enabled = bool(self.get_parameter("heading_guard_enabled").value)
        self.heading_guard_slowdown_angle = np.deg2rad(
            float(self.get_parameter("heading_guard_slowdown_angle_deg").value)
        )
        self.heading_guard_turn_in_place_angle = np.deg2rad(
            float(self.get_parameter("heading_guard_turn_in_place_angle_deg").value)
        )
        self.turn_in_place_min_ang_vel = float(self.get_parameter("turn_in_place_min_ang_vel").value)
        self.strict_mode = bool(self.get_parameter("strict_mode").value)
        self.plan_required = bool(self.get_parameter("plan_required").value)
        self.goal_frame = str(self.get_parameter("goal_frame").value)
        self.plan_stale_timeout_sec = float(self.get_parameter("plan_stale_timeout_sec").value)
        self.status_topic = str(self.get_parameter("status_topic").value)
        self.plan_status_topic = str(self.get_parameter("plan_status_topic").value)
        self.recovery_enabled = bool(self.get_parameter("recovery_enabled").value)
        self.recovery_front_blocked_dist = float(self.get_parameter("recovery_front_blocked_dist").value)
        self.recovery_rear_safe_dist = float(self.get_parameter("recovery_rear_safe_dist").value)
        self.recovery_goal_min_dist = float(self.get_parameter("recovery_goal_min_dist").value)
        self.recovery_reverse_speed = float(self.get_parameter("recovery_reverse_speed").value)
        self.recovery_turn_speed = float(self.get_parameter("recovery_turn_speed").value)
        self.recovery_cooldown_sec = float(self.get_parameter("recovery_cooldown_sec").value)
        self.recovery_commit_sec = float(self.get_parameter("recovery_commit_sec").value)
        self.recovery_side_sector = np.deg2rad(
            float(self.get_parameter("recovery_side_sector_deg").value) / 2.0
        )
        self.recovery_progress_window_sec = float(self.get_parameter("recovery_progress_window_sec").value)
        self.recovery_min_progress = float(self.get_parameter("recovery_min_progress").value)
        self.recovery_min_forward_intent = float(self.get_parameter("recovery_min_forward_intent").value)
        self.safety_filter_enabled = bool(self.get_parameter("safety_filter_enabled").value)
        self.goal_topic = str(self.get_parameter("goal_topic").value)
        self.legacy_goal_topic = str(self.get_parameter("legacy_goal_topic").value)
        self.plan_topic = str(self.get_parameter("plan_topic").value)
        self.cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        self.scan_topic = str(self.get_parameter("scan_topic").value)
        self.odom_topic = str(self.get_parameter("odom_topic").value)
        self.base_frame = str(self.get_parameter("base_frame").value)

        self.obs_term_slices = (
            slice(0, 72),
            slice(72, 75),
            slice(75, 78),
            slice(78, 79),
            slice(79, 80),
            slice(80, 82),
        )
        self.obs_buffer = ObservationBuffer(
            self.history_len, self.single_obs_dim, term_slices=self.obs_term_slices, repeat_first=True
        )
        # 策略看上一步提议。加速度限制仍以实际发布的速度为准。
        self.previous_policy_action = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.current_vel = np.zeros(6, dtype=np.float32)
        self.goal_vector = np.zeros(3, dtype=np.float32)
        self.waypoint_vector = np.zeros(3, dtype=np.float32)
        self.goal_heading = 0.0
        self.waypoint_heading = 0.0
        self.goal_distance = np.inf
        self.waypoint_distance = np.inf
        self.latest_scan: Optional[LaserScan] = None
        self.requested_goal_pose: Optional[PoseStamped] = None
        self.goal_pose: Optional[PoseStamped] = None
        self.latest_plan: Optional[Path] = None
        self.latest_plan_received_sec: float | None = None
        self.current_waypoint_index = -1
        self.recovery_active_until = 0.0
        self.recovery_cooldown_until = 0.0
        self.recovery_turn_dir = 1.0
        self.mode = "HOLD"
        self.bridge_planner_ready = False
        self.bridge_plan_valid = False
        self.bridge_last_error_code = "INIT"
        self.bridge_last_error_msg = "尚未收到桥接状态"
        self.last_status_reason = "IDLE"
        self.last_tf_ok = True
        self.last_raw_action_clipped = False
        self.last_front_clearance = float(self.max_lidar_range)
        self.progress_history: deque[tuple[float, float]] = deque()
        self.command_history: deque[tuple[float, float]] = deque()
        self._throttle_state: dict[str, float] = {}
        if not self.safety_filter_enabled:
            raise ValueError("控制节点必须启用制动过滤器")
        self.safety_filter = DynamicsSafetyFilter(
            robot_radius=0.20, max_accel=self.max_acc_lin, max_ang_accel=self.max_acc_ang
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.status_pub = self.create_publisher(DiagnosticArray, self.status_topic, 10)
        self.create_subscription(LaserScan, self.scan_topic, self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, self.goal_topic, self.goal_cb, 10)
        self.create_subscription(PoseStamped, self.legacy_goal_topic, self.goal_cb, 10)
        self.create_subscription(Path, self.plan_topic, self.plan_cb, 10)
        self.create_subscription(DiagnosticArray, self.plan_status_topic, self.plan_status_cb, 10)

        self.device = None
        self.model = None
        self.load_model()

        self.create_timer(self.dt, self.control_loop)
        # 仿真时间暂停时，ROS 定时器也会停止。额外使用单调时钟检查断流。
        self.create_timer(self.dt, self._watchdog_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self.get_logger().info(
            f"GeoNav ROS2 节点已启动: model={self.model_path}, input_dim={self.total_input_dim}, "
            f"cmd_vel={self.cmd_vel_topic}, plan={self.plan_topic}, strict_mode={self.strict_mode}"
        )

    def load_model(self) -> None:
        if torch is None:
            raise RuntimeError(
                "未检测到 torch。请使用 `/usr/bin/python3.10` 运行，并为该解释器安装 torch。"
            )

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_verified_policy(
            self.model_path, device=self.device, obs_dim=self.total_input_dim, history_len=self.history_len,
            lidar_dim=self.lidar_dim, max_range=self.max_lidar_range,
            goal_obs_max_dist=self.goal_obs_max_dist, waypoint_obs_max_dist=self.waypoint_obs_max_dist,
        )
        self.get_logger().info(f"模型校验和加载成功: device={self.device}")

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def throttle_log(self, key: str, level: str, message: str, interval_sec: float = 2.0) -> None:
        now_sec = self.now_sec()
        last_sec = self._throttle_state.get(key, 0.0)
        if now_sec - last_sec < interval_sec:
            return

        self._throttle_state[key] = now_sec
        logger = self.get_logger()
        normalized_level = level.lower()
        if normalized_level in {"warn", "warning"}:
            logger.warning(message)
        elif normalized_level == "error":
            logger.error(message)
        elif normalized_level == "debug":
            logger.debug(message)
        else:
            logger.info(message)

    def publish_status(self) -> None:
        diag = DiagnosticStatus()
        diag.name = "geo_nav_node"
        diag.hardware_id = self.get_name()
        if self.last_status_reason in {"GOAL_REACHED", "IDLE"}:
            diag.level = DiagnosticStatus.OK
        elif self.mode == "HOLD":
            diag.level = DiagnosticStatus.WARN
        else:
            diag.level = DiagnosticStatus.OK
        diag.message = self.last_status_reason
        plan_age = self.plan_age_sec()
        progress_delta = self.compute_progress_delta(self.now_sec())
        diag.values = [
            KeyValue(key="mode", value=self.mode),
            KeyValue(key="planner_ready", value=str(self.bridge_planner_ready).lower()),
            KeyValue(key="plan_valid", value=str(self.is_plan_current()).lower()),
            KeyValue(key="plan_age_sec", value="" if plan_age is None else f"{plan_age:.3f}"),
            KeyValue(key="goal_frame", value=self.goal_frame),
            KeyValue(key="tf_ok", value=str(self.last_tf_ok).lower()),
            KeyValue(key="front_clearance", value=f"{self.last_front_clearance:.3f}"),
            KeyValue(key="raw_action_clipped", value=str(self.last_raw_action_clipped).lower()),
            KeyValue(key="recovery_active", value=str(self.now_sec() < self.recovery_active_until).lower()),
            KeyValue(key="last_error_code", value=self.bridge_last_error_code),
            KeyValue(key="last_error_msg", value=self.bridge_last_error_msg),
            KeyValue(key="progress_delta", value=f"{progress_delta:.3f}"),
            KeyValue(key="goal_distance", value=f"{self.goal_distance:.3f}"),
            KeyValue(key="waypoint_heading_deg", value=f"{np.rad2deg(self.waypoint_heading):.2f}"),
        ]
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.status = [diag]
        self.status_pub.publish(msg)

    @staticmethod
    def _diagnostic_values_to_dict(status: DiagnosticStatus) -> dict[str, str]:
        return {item.key: item.value for item in status.values}

    def plan_status_cb(self, msg: DiagnosticArray) -> None:
        for status in msg.status:
            if status.name != "goal_plan_bridge":
                continue
            payload = self._diagnostic_values_to_dict(status)
            self.bridge_planner_ready = payload.get("planner_ready", "false").lower() == "true"
            self.bridge_plan_valid = payload.get("plan_valid", "false").lower() == "true"
            self.bridge_last_error_code = payload.get("last_error_code", "")
            self.bridge_last_error_msg = payload.get("last_error_msg", "")

    def _accept_stamp(self, name: str, msg) -> bool:
        stamp = msg.header.stamp
        if not 0 <= stamp.nanosec < 1_000_000_000:
            self._fault_stop(f"INVALID_{name}_STAMP")
            return False
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        reason = self.watchdog.observe(name, ns, self.get_clock().now().nanoseconds, time.monotonic_ns())
        if reason:
            self._fault_stop(reason)
            return False
        return True

    def scan_cb(self, msg: LaserScan) -> None:
        try:
            scan, angles = checked_scan(
                msg.ranges, msg.angle_min, msg.angle_increment, self.max_lidar_range,
                range_min=msg.range_min, range_max=msg.range_max,
            )
            if not np.isfinite(msg.range_max) or not np.isclose(angles[-1], msg.angle_max, atol=1e-5):
                raise ValueError("雷达量程或角度元数据无效")
            # 制动保留全部视场。策略只接受按角度递增的正前方 180°。
            if not sector_min(scan, angles, 0.0, np.pi / 2):
                raise ValueError("雷达前向视场不足")
            offsets = (angles + np.pi) % (2 * np.pi) - np.pi
            front = np.flatnonzero(np.abs(offsets) <= np.pi / 2 + 1e-6)
            if len(front) < self.lidar_dim:
                raise ValueError("雷达前向采样不足")
            policy_scan = scan[front[np.argsort(offsets[front])]]
        except (ValueError, TypeError, OverflowError):
            self._fault_stop("INVALID_SCAN")
            return
        if self._accept_stamp("SCAN", msg):
            self.latest_scan = msg
            self._scan_geometry = scan, angles
            self._policy_scan = policy_scan

    def odom_cb(self, msg: Odometry) -> None:
        linear, angular = msg.twist.twist.linear, msg.twist.twist.angular
        vel = np.array([linear.x, linear.y, linear.z, angular.x, angular.y, angular.z], dtype=np.float32)
        if not np.isfinite(vel).all():
            self._fault_stop("INVALID_ODOM")
            return
        if self._accept_stamp("ODOM", msg):
            self.current_vel[:] = vel

    def _sensor_block(self) -> str | None:
        return self.watchdog.blocked(self.get_clock().now().nanoseconds, time.monotonic_ns())

    def _watchdog_tick(self) -> None:
        if self.mode != "HOLD":
            reason = self._sensor_block()
            if reason:
                self._fault_stop(reason)

    def _fault_stop(self, reason: str) -> None:
        self.watchdog.invalidate()
        self.latest_scan = self._scan_geometry = self._policy_scan = None
        self.last_front_clearance = 0.0
        if reason == "CLOCK_ROLLBACK":
            self.latest_plan = self.latest_plan_received_sec = None
            self.bridge_plan_valid = False
        self.hold_position(reason)

    def goal_cb(self, msg: PoseStamped) -> None:
        self.requested_goal_pose = msg
        self.goal_pose = None
        self.latest_plan = None
        self.latest_plan_received_sec = None
        self.bridge_plan_valid = False
        self.obs_buffer.reset()
        self.last_action[:] = 0.0
        self.previous_policy_action[:] = 0.0
        self.current_waypoint_index = -1
        self.progress_history.clear()
        self.command_history.clear()
        self.hold_position("WAITING_PLAN")
        self.get_logger().info(
            f"收到目标点请求: frame={msg.header.frame_id}, xy=({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})"
        )

    def plan_cb(self, msg: Path) -> None:
        if not msg.poses:
            self.latest_plan = None
            self.goal_pose = None
            self.latest_plan_received_sec = None
            self.bridge_plan_valid = False
            self.current_waypoint_index = -1
            self.hold_position("EMPTY_PLAN")
            self.throttle_log("empty_plan", "warn", "收到空全局路径，正式模式下将保持停车。", 2.0)
            return

        self.latest_plan = msg
        self.latest_plan_received_sec = self.now_sec()
        self.bridge_plan_valid = True
        self.current_waypoint_index = -1
        self.goal_pose = PoseStamped()
        self.goal_pose.header = msg.poses[-1].header
        if not self.goal_pose.header.frame_id:
            self.goal_pose.header.frame_id = msg.header.frame_id or self.goal_frame
        self.goal_pose.pose = msg.poses[-1].pose
        self.throttle_log(
            "plan_update",
            "info",
            f"收到全局路径: frame={msg.header.frame_id}, poses={len(msg.poses)}",
            2.0,
        )
        self.publish_status()

    def clear_goal_state(self) -> None:
        self.requested_goal_pose = None
        self.goal_pose = None
        self.latest_plan = None
        self.latest_plan_received_sec = None
        self.current_waypoint_index = -1
        self.last_action[:] = 0.0
        self.previous_policy_action[:] = 0.0
        self.goal_vector[:] = 0.0
        self.waypoint_vector[:] = 0.0
        self.goal_distance = np.inf
        self.waypoint_distance = np.inf
        self.goal_heading = 0.0
        self.waypoint_heading = 0.0
        self.recovery_active_until = 0.0
        self.recovery_cooldown_until = 0.0
        self.bridge_plan_valid = False
        self.progress_history.clear()
        self.command_history.clear()
        self.obs_buffer.reset()
        self.mode = "HOLD"

    def transform_pose_to_base(self, pose: PoseStamped) -> Optional[PoseStamped]:
        frame_id = pose.header.frame_id or self.goal_frame
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                frame_id,
                Time(),
                timeout=Duration(seconds=0.1),
            )
            self.last_tf_ok = True
            return do_transform_pose_stamped(pose, transform)
        except TransformException as exc:
            self.last_tf_ok = False
            self.throttle_log("tf_transform", "warn", f"TF 变换失败: {exc}")
            return None

    def plan_age_sec(self) -> float | None:
        if self.latest_plan_received_sec is None:
            return None
        return max(0.0, self.now_sec() - self.latest_plan_received_sec)

    def is_plan_current(self) -> bool:
        plan_age = self.plan_age_sec()
        return bool(self.latest_plan is not None and self.bridge_plan_valid and plan_age is not None and plan_age <= self.plan_stale_timeout_sec)

    def select_target_from_plan(self) -> Optional[PoseStamped]:
        if self.latest_plan is None or not self.latest_plan.poses:
            return None

        plan_frame = self.latest_plan.header.frame_id or self.goal_frame
        normalized_poses = []
        path_points_in_base = []

        for pose in self.latest_plan.poses:
            candidate = PoseStamped()
            candidate.header = pose.header
            if not candidate.header.frame_id:
                candidate.header.frame_id = plan_frame
            candidate.pose = pose.pose
            normalized_poses.append(candidate)

            pose_in_base = self.transform_pose_to_base(candidate)
            if pose_in_base is None:
                return None

            path_points_in_base.append(
                [
                    float(pose_in_base.pose.position.x),
                    float(pose_in_base.pose.position.y),
                ]
            )

        lookahead_distance = self.compute_waypoint_lookahead()
        self.current_waypoint_index = select_progressive_waypoint_index(
            np.asarray(path_points_in_base, dtype=np.float32),
            lookahead_dist=lookahead_distance,
        )
        return normalized_poses[self.current_waypoint_index]

    def scale_linear_action(self, action_v: float) -> float:
        return float(action_v * self.max_v if action_v >= 0.0 else action_v * self.max_reverse_speed)

    def compute_waypoint_lookahead(self) -> float:
        lookahead_distance = compute_velocity_scaled_lookahead(
            self.current_vel[0],
            forward_min=self.forward_lookahead_min,
            forward_gain=self.forward_lookahead_gain,
            forward_max=self.forward_lookahead_max,
            reverse_min=self.reverse_lookahead_min,
            reverse_gain=self.reverse_lookahead_gain,
            reverse_max=self.reverse_lookahead_max,
        )
        return float(max(lookahead_distance, 0.0))

    def update_last_action_from_cmd(self, cmd_v: float, cmd_w: float) -> None:
        if cmd_v >= 0.0:
            norm_v = cmd_v / max(self.max_v, 1.0e-6)
        else:
            norm_v = cmd_v / max(self.max_reverse_speed, 1.0e-6)
        norm_w = cmd_w / max(self.max_w, 1.0e-6)
        self.last_action = np.array(
            [
                float(np.clip(norm_v, -1.0, 1.0)),
                float(np.clip(norm_w, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def record_goal_progress(self, now_sec: float) -> None:
        if not np.isfinite(self.goal_distance):
            return
        self.progress_history.append((now_sec, float(self.goal_distance)))
        while self.progress_history and now_sec - self.progress_history[0][0] > self.recovery_progress_window_sec:
            self.progress_history.popleft()

    def compute_progress_delta(self, now_sec: float) -> float:
        while self.progress_history and now_sec - self.progress_history[0][0] > self.recovery_progress_window_sec:
            self.progress_history.popleft()
        if len(self.progress_history) < 2:
            return 0.0
        oldest_dist = self.progress_history[0][1]
        newest_dist = self.progress_history[-1][1]
        return float(oldest_dist - newest_dist)

    def record_command(self, now_sec: float, cmd_v: float) -> None:
        self.command_history.append((now_sec, float(cmd_v)))
        while self.command_history and now_sec - self.command_history[0][0] > self.recovery_progress_window_sec:
            self.command_history.popleft()

    def average_forward_command(self, now_sec: float, candidate_cmd_v: float | None = None) -> float:
        while self.command_history and now_sec - self.command_history[0][0] > self.recovery_progress_window_sec:
            self.command_history.popleft()
        values = [max(0.0, item[1]) for item in self.command_history]
        if candidate_cmd_v is not None:
            values.append(max(0.0, float(candidate_cmd_v)))
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def compute_recovery_clearances(self) -> tuple[float, float, float, float]:
        if self._scan_geometry is None:
            return 0.0, 0.0, 0.0, 0.0
        scan, angles = self._scan_geometry
        front = sector_min(scan, angles, 0.0, self.recovery_side_sector)
        rear = sector_min(scan, angles, np.pi, self.recovery_side_sector)
        left = sector_min(scan, angles, np.pi / 2, self.recovery_side_sector, full=False)
        right = sector_min(scan, angles, -np.pi / 2, self.recovery_side_sector, full=False)
        self.last_front_clearance = front
        return front, rear, left, right

    def activate_recovery(self, now_sec: float, left_clearance: float, right_clearance: float) -> None:
        self.recovery_turn_dir = 1.0 if left_clearance >= right_clearance else -1.0
        self.recovery_active_until = now_sec + self.recovery_commit_sec
        self.recovery_cooldown_until = self.recovery_active_until + self.recovery_cooldown_sec
        self.mode = "RECOVERY"
        self.last_status_reason = "RECOVERY_ACTIVE"
        self.throttle_log(
            "recovery_trigger",
            "warn",
            "触发倒车脱困: "
            f"left={left_clearance:.2f}, right={right_clearance:.2f}, "
            f"turn_dir={'left' if self.recovery_turn_dir > 0 else 'right'}",
            0.5,
        )

    def update_target_vectors(self) -> bool:
        if self.goal_pose is None:
            return False

        goal_in_base = self.transform_pose_to_base(self.goal_pose)
        if goal_in_base is None:
            return False
        goal_dx = goal_in_base.pose.position.x
        goal_dy = goal_in_base.pose.position.y
        self.goal_distance = float(np.hypot(goal_dx, goal_dy))
        goal_angle = float(np.arctan2(goal_dy, goal_dx))
        self.goal_heading = goal_angle
        self.goal_vector = encode_goal_vector(self.goal_distance, goal_angle, self.goal_obs_max_dist)

        target_pose = self.select_target_from_plan()
        if target_pose is None:
            return False
        target_in_base = self.transform_pose_to_base(target_pose)
        if target_in_base is None:
            return False

        dx = target_in_base.pose.position.x
        dy = target_in_base.pose.position.y
        self.waypoint_distance = float(np.hypot(dx, dy))
        waypoint_angle = float(np.arctan2(dy, dx))
        self.waypoint_heading = waypoint_angle
        self.waypoint_vector = encode_goal_vector(
            self.waypoint_distance,
            waypoint_angle,
            self.waypoint_obs_max_dist,
        )
        return True

    def should_stop(self) -> bool:
        if self.goal_pose is None:
            return False

        goal_in_base = self.transform_pose_to_base(self.goal_pose)
        if goal_in_base is None:
            return False

        dist = float(np.hypot(goal_in_base.pose.position.x, goal_in_base.pose.position.y))
        speed = float(abs(self.current_vel[0]))
        yaw_rate = float(abs(self.current_vel[5]))

        if dist < self.goal_reached_dist and speed < self.goal_reached_speed and yaw_rate < 0.2:
            return True
        if dist < self.near_goal_dist and speed < self.near_goal_speed and yaw_rate < 0.15:
            return True
        return False

    def publish_command(
        self, cmd_v: float, cmd_w: float, mode: str, reason: str, *, policy_action=None,
    ) -> None:
        if mode == "HOLD":
            cmd_v = cmd_w = 0.0
            self.recovery_active_until = self.recovery_cooldown_until = 0.0
            self.progress_history.clear()
            self.command_history.clear()
        else:
            try:
                if not np.isfinite([cmd_v, cmd_w]).all():
                    raise ValueError("无效速度指令")
                cmd_v, cmd_w = self.safety_filter.filter(
                    cmd_v, cmd_w, self._scan_geometry[0],
                    angle_min=self.latest_scan.angle_min, angle_increment=self.latest_scan.angle_increment,
                    max_range=self.max_lidar_range, preserve_turn_in_place=mode == "TURN_IN_PLACE",
                    min_turn_in_place_w=self.turn_in_place_min_ang_vel,
                )
                if not (-self.max_reverse_speed <= cmd_v <= self.max_v and abs(cmd_w) <= self.max_w):
                    raise ValueError("制动过滤结果无效或超限")
            except Exception as exc:
                self._fault_stop("SAFETY_FILTER_ERROR")
                self.throttle_log("safety_filter", "error", f"制动过滤失败，已停车: {exc}")
                return
            # TF、推理或过滤本身可能消耗掉剩余时效。发出任何运动命令前再次检查。
            blocked = self._sensor_block()
            if blocked:
                self._fault_stop(blocked)
                return
            if self.strict_mode and self.plan_required and not self.is_plan_current():
                self.hold_position("WAITING_PLAN")
                return

        twist = Twist()
        twist.linear.x = float(cmd_v)
        twist.angular.z = float(cmd_w)
        self.cmd_pub.publish(twist)
        self.mode = mode
        self.last_status_reason = reason
        self.update_last_action_from_cmd(cmd_v, cmd_w)
        if mode == "TRACK" and policy_action is not None:
            self.previous_policy_action[:] = policy_action
        else:
            self.previous_policy_action.fill(0)
            self.obs_buffer.reset()
        if mode != "HOLD":
            self.record_command(self.now_sec(), cmd_v)
        self.publish_status()

    def hold_position(self, reason: str) -> None:
        self.publish_command(0.0, 0.0, mode="HOLD", reason=reason)

    def control_loop(self) -> None:
        reason = self._sensor_block()
        if reason:
            if reason.startswith("WAITING_"):
                self.hold_position(reason)
            else:
                self._fault_stop(reason)
            return
        try:
            self._control_step()
        except Exception as exc:
            self._fault_stop("CONTROL_ERROR")
            self.throttle_log("control", "error", f"控制计算失败，已停车: {exc}")

    def _control_step(self) -> None:
        if self.model is None:
            self._fault_stop("MODEL_UNAVAILABLE")
            return
        goal_active = self.requested_goal_pose is not None or self.goal_pose is not None
        if should_hold_for_plan(
            strict_mode=self.strict_mode,
            goal_active=goal_active,
            plan_required=self.plan_required,
            plan_valid=self.is_plan_current(),
            plan_age_sec=self.plan_age_sec(),
            plan_timeout_sec=self.plan_stale_timeout_sec,
            tf_ok=True,
        ):
            self.hold_position("WAITING_PLAN")
            return

        if not self.update_target_vectors():
            self.hold_position("TF_ERROR_OR_TARGET_INVALID")
            return

        now_sec = self.now_sec()
        self.record_goal_progress(now_sec)

        if self.should_stop():
            self.publish_command(0.0, 0.0, mode="HOLD", reason="GOAL_REACHED")
            self.get_logger().info("已接近终点，发送停车指令并清理目标状态。")
            self.clear_goal_state()
            self.publish_status()
            return

        front_clearance, rear_clearance, left_clearance, right_clearance = self.compute_recovery_clearances()

        if now_sec < self.recovery_active_until:
            reverse_cmd = -self.recovery_reverse_speed if rear_clearance >= self.recovery_rear_safe_dist else 0.0
            self.publish_command(reverse_cmd, self.recovery_turn_dir * self.recovery_turn_speed,
                                 mode="RECOVERY", reason="RECOVERY_ACTIVE")
            return

        if should_enter_turn_in_place(
            self.waypoint_heading,
            self.heading_guard_turn_in_place_angle,
            front_clearance,
            self.recovery_front_blocked_dist,
        ):
            cmd_w = float(np.sign(self.waypoint_heading) * max(self.turn_in_place_min_ang_vel, min(self.max_w, abs(self.waypoint_heading))))
            self.publish_command(0.0, cmd_w, mode="TURN_IN_PLACE", reason="LARGE_HEADING_ERROR")
            return

        lidar_data = process_lidar_ranges(
            self._policy_scan,
            lidar_dim=self.lidar_dim,
            max_range=self.max_lidar_range,
            front_index=len(self._policy_scan) // 2,
            normalize=True,
        )

        current_obs_vec = np.concatenate(
            [
                lidar_data,
                self.waypoint_vector,
                self.goal_vector,
                np.array([self.current_vel[0]], dtype=np.float32),
                np.array([self.current_vel[5]], dtype=np.float32),
                self.previous_policy_action,
            ]
        ).astype(np.float32)

        if not np.isfinite(current_obs_vec).all():
            self._fault_stop("INVALID_OBSERVATION")
            return
        self.obs_buffer.update(current_obs_vec)
        stacked_obs = self.obs_buffer.stacked()
        input_tensor = torch.from_numpy(stacked_obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            model_output = self.model(input_tensor)
        if (not isinstance(model_output, torch.Tensor) or tuple(model_output.shape) != (1, 2)
                or not model_output.is_floating_point()):
            self._fault_stop("INVALID_ACTION")
            return
        raw_action = model_output.detach().cpu().numpy()[0].astype(np.float32)
        if not np.isfinite(raw_action).all():
            self._fault_stop("INVALID_ACTION")
            return
        self.last_raw_action_clipped = bool(np.max(np.abs(raw_action)) > 1.0 + 1.0e-4)
        if self.last_raw_action_clipped:
            self.throttle_log(
                "action_saturation",
                "warn",
                f"模型输出超出动作范围，已裁剪到[-1,1]: raw={raw_action}",
                2.0,
            )
        action = np.clip(raw_action, -1.0, 1.0)

        cmd_v = self.scale_linear_action(float(action[0]))
        cmd_w = float(action[1]) * self.max_w

        last_cmd_v = self.scale_linear_action(float(self.last_action[0]))
        last_cmd_w = float(self.last_action[1]) * self.max_w
        acc_lin_per_tick = self.max_acc_lin * self.dt
        acc_ang_per_tick = self.max_acc_ang * self.dt

        cmd_v = float(np.clip(cmd_v, last_cmd_v - acc_lin_per_tick, last_cmd_v + acc_lin_per_tick))
        cmd_w = float(np.clip(cmd_w, last_cmd_w - acc_ang_per_tick, last_cmd_w + acc_ang_per_tick))
        cmd_v = float(np.clip(cmd_v, -self.max_reverse_speed, self.max_v))
        cmd_w = float(np.clip(cmd_w, -self.max_w, self.max_w))

        if self.heading_guard_enabled:
            guarded_cmd_v = scale_linear_speed_by_heading(
                cmd_v,
                self.waypoint_heading,
                slowdown_angle=self.heading_guard_slowdown_angle,
                turn_in_place_angle=self.heading_guard_turn_in_place_angle,
            )
            if abs(guarded_cmd_v - cmd_v) > 1.0e-5:
                self.throttle_log(
                    "heading_guard",
                    "info",
                    "夹角保护生效: "
                    f"heading={np.rad2deg(self.waypoint_heading):.1f}deg, "
                    f"v={cmd_v:.3f}->{guarded_cmd_v:.3f}",
                    1.0,
                )
            cmd_v = guarded_cmd_v

        progress_delta = self.compute_progress_delta(now_sec)
        avg_forward_cmd = self.average_forward_command(now_sec, candidate_cmd_v=cmd_v)
        if (
            self.recovery_enabled
            and now_sec >= self.recovery_cooldown_until
            and self.goal_distance > self.recovery_goal_min_dist
            and should_trigger_recovery(
                avg_forward_cmd=avg_forward_cmd,
                progress_delta=progress_delta,
                front_clearance=front_clearance,
                rear_clearance=rear_clearance,
                min_forward_intent=self.recovery_min_forward_intent,
                min_progress=self.recovery_min_progress,
                front_blocked_dist=self.recovery_front_blocked_dist,
                rear_safe_dist=self.recovery_rear_safe_dist,
                in_turn_in_place=False,
            )
        ):
            self.activate_recovery(now_sec, left_clearance, right_clearance)
            reverse_cmd = -self.recovery_reverse_speed if rear_clearance >= self.recovery_rear_safe_dist else 0.0
            self.publish_command(reverse_cmd, self.recovery_turn_dir * self.recovery_turn_speed,
                                 mode="RECOVERY", reason="RECOVERY_TRIGGERED")
            return

        self.publish_command(cmd_v, cmd_w, mode="TRACK", reason="TRACKING", policy_action=action)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = GeoNavNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # pragma: no cover - 运行期保护
        print(f"[geo_nav_node] 异常退出: {exc}")
        traceback.print_exc()
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
