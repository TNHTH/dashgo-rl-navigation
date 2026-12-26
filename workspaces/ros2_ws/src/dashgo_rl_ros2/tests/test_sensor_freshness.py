"""Offline callback tests. No ROS graph, hardware or trained model is used."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from dashgo_rl_ros2.sensor_watchdog import SensorWatchdog


SECOND = 1_000_000_000


@pytest.mark.parametrize("source", ["SCAN", "ODOM"])
@pytest.mark.parametrize("clock", ["ros", "steady"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_boundary(source, clock, offset):
    wd = SensorWatchdog(0.2, 0.3)
    elapsed = wd.limits[source] + offset
    ros = SECOND + (elapsed if clock == "ros" else 0)
    steady = 5 * SECOND + (elapsed if clock == "steady" else 0)
    assert wd.observe(source, SECOND, SECOND, 5 * SECOND) is None
    other = "ODOM" if source == "SCAN" else "SCAN"
    assert wd.observe(other, ros, ros, steady) is None
    assert wd.blocked(ros, steady) == (None if offset < 0 else f"STALE_{source}")


@pytest.mark.parametrize("stamp,why", [
    (0, "INVALID"), (SECOND+1, "INVALID"), (SECOND-200_000_000, "STALE"),
])
def test_reject_bad_or_delayed_header(stamp, why):
    wd = SensorWatchdog(.2, .3)
    assert wd.observe("SCAN", stamp, SECOND, 0) == f"{why}_SCAN" + ("_STAMP" if why == "INVALID" else "")


def test_monotone_headers_and_epoch_reset():
    wd = SensorWatchdog(.2, .3)
    for source in ("ODOM", "SCAN"):
        assert wd.observe(source, SECOND, SECOND, 1) is None
    for stamp in (SECOND, SECOND-1):
        assert wd.observe("SCAN", stamp, SECOND+1, 2) == "OUT_OF_ORDER_SCAN"
        assert wd.blocked(SECOND+1, 2) == "WAITING_SCAN"
    assert wd.blocked(SECOND//2, 3) == "CLOCK_ROLLBACK"
    assert wd.observe("SCAN", SECOND//2, SECOND//2, 4) is None
    assert wd.blocked(SECOND//2, 4) == "WAITING_ODOM"
    assert wd.observe("ODOM", SECOND//2, SECOND//2, 5) is None
    assert wd.blocked(SECOND//2, 5) is None


def twist():
    def vec():
        return NS(x=0., y=0., z=0.)
    return NS(linear=vec(), angular=vec())


@pytest.fixture
def node(monkeypatch):
    # Only replace ROS transports, clock, TF and the policy. Load the actual
    # node, parameter defaults, observation builder, filter and control logic.
    class OfflineNode:
        def __init__(self, name):
            self.ros = self.steady = 10 * SECOND
            self.timer_calls = []
            self.log = Mock()

        def declare_parameters(self, namespace, parameters):
            self.defaults = dict(parameters)

        def get_parameter(self, name):
            return NS(value=self.defaults[name])

        def create_publisher(self, *args):
            return Mock()

        def create_subscription(self, *args):
            pass

        def create_timer(self, dt, callback, **kwargs):
            self.timer_calls.append((dt, callback, kwargs))

        def get_clock(self):
            return NS(now=lambda: NS(nanoseconds=self.ros, to_msg=lambda: None))

        def get_logger(self):
            return self.log

        def get_name(self):
            return "offline"

    def diagnostic():
        return NS(header=NS())

    modules = {
        "rclpy": NS(), "rclpy.clock": NS(Clock=NS, ClockType=NS(STEADY_TIME=1)),
        "rclpy.node": NS(Node=OfflineNode), "rclpy.time": NS(Time=NS),
        "rclpy.duration": NS(Duration=NS), "rclpy.qos": NS(qos_profile_sensor_data=object()),
        "ament_index_python.packages": NS(get_package_share_directory=lambda name: "/unused"),
        "diagnostic_msgs.msg": NS(DiagnosticArray=diagnostic, DiagnosticStatus=type(
            "DiagnosticStatus", (), {"OK": 0, "WARN": 1}), KeyValue=NS),
        "geometry_msgs.msg": NS(PoseStamped=NS, Twist=twist),
        "nav_msgs.msg": NS(Odometry=NS, Path=NS), "sensor_msgs.msg": NS(LaserScan=NS),
        "tf2_geometry_msgs": NS(do_transform_pose_stamped=None),
        "tf2_ros": NS(Buffer=NS, TransformException=Exception, TransformListener=lambda *args: None),
    }
    for name, api in modules.items():
        monkeypatch.setitem(sys.modules, name, api)
    path = Path(__file__).resolve().parents[1] / "dashgo_rl_ros2" / "geo_nav_node.py"
    spec = importlib.util.spec_from_file_location("dashgo_rl_ros2._offline_node", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.GeoNavNode.load_model = lambda self: None
    robot = module.GeoNavNode()
    module.time = NS(monotonic_ns=lambda: robot.steady)
    robot.model = Mock(return_value=torch.tensor([[1., 0.]]))
    robot.latest_plan = robot.goal_pose = object()
    robot.latest_plan_received_sec = robot.now_sec()
    robot.bridge_plan_valid = True
    robot.update_target_vectors = lambda: True
    robot.should_stop = lambda: False
    robot.goal_distance = 5.
    return robot


def header(node):
    sec, nanosec = divmod(node.ros, SECOND)
    return NS(stamp=NS(sec=sec, nanosec=nanosec))


def scan(node, *, half=90, center=3.0):
    ranges = np.full(2 * half + 1, 3.)
    ranges[half] = center
    return NS(header=header(node), ranges=ranges, angle_min=np.deg2rad(-half),
              angle_max=np.deg2rad(half), angle_increment=np.pi/180, range_min=0., range_max=100.)


def odom(node):
    return NS(header=header(node), twist=NS(twist=twist()))


def last(node):
    msg = node.cmd_pub.publish.call_args.args[0]
    return msg.linear.x, msg.angular.z


def assert_stop(node, reason):
    assert last(node) == (0., 0.)
    assert node.mode == "HOLD"
    assert node.status_pub.publish.call_args.args[0].status[0].message == reason
    assert node.recovery_active_until == 0
    assert not node.previous_policy_action.any()


@pytest.mark.parametrize("path", ["track", "turn", "recovery_active", "recovery_triggered"])
def test_filter_exception_stops_every_path_and_requires_fresh_pair(node, path):
    node.scan_cb(scan(node, half=180, center=.26 if path == "recovery_triggered" else 3.))
    node.odom_cb(odom(node))
    if path == "turn":
        node.waypoint_heading = np.pi
    elif path == "recovery_active":
        node.recovery_active_until = node.now_sec() + 1
    elif path == "recovery_triggered":
        node.record_command(node.now_sec(), .3)
    filt = node.safety_filter
    node.safety_filter = Mock()
    node.safety_filter.filter.side_effect = RuntimeError("fault")
    node.control_loop()
    assert node.cmd_pub.publish.call_count == 1
    assert_stop(node, "SAFETY_FILTER_ERROR")
    call = node.safety_filter.filter.call_args
    assert call.kwargs["preserve_turn_in_place"] == (path == "turn")
    assert np.sign(call.args[0]) == (0 if path == "turn" else 1 if path == "track" else -1)
    node.safety_filter = filt
    node.waypoint_heading = 0
    node.ros += 1
    node.scan_cb(scan(node))
    node.control_loop()
    assert_stop(node, "WAITING_ODOM")
    node.odom_cb(odom(node))
    node.control_loop()
    assert last(node)[0] > 0


@pytest.mark.parametrize("bad", [0, .04, .05, np.nan, -np.inf])
def test_close_or_broken_measurements_never_allow_forward(node, bad):
    node.scan_cb(scan(node, center=bad))
    node.odom_cb(odom(node))
    node.control_loop()
    assert last(node) == (0., 0.)
    assert node.compute_recovery_clearances()[1] == 0


def test_paused_simulation_and_frozen_odom(node):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.control_loop()
    assert last(node)[0] > 0
    node.steady += 200_000_000
    _, callback, kwargs = node.timer_calls[1]
    assert kwargs["clock"].clock_type == 1
    callback()
    assert_stop(node, "STALE_SCAN")
    node.ros += 1
    node.scan_cb(scan(node))
    node.control_loop()
    assert_stop(node, "WAITING_ODOM")
    node.odom_cb(odom(node))
    node.ros += 300_000_000
    node.scan_cb(scan(node))
    node.control_loop()
    assert_stop(node, "STALE_ODOM")


def test_bad_callbacks_and_rollback_immediately_stop(node):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.control_loop()
    node.scan_cb(scan(node))
    assert_stop(node, "OUT_OF_ORDER_SCAN")
    malformed = scan(node)
    malformed.header.stamp.nanosec = SECOND
    node.scan_cb(malformed)
    assert_stop(node, "INVALID_SCAN_STAMP")
    node.scan_cb(scan(node, half=45))
    assert_stop(node, "INVALID_SCAN")
    msg = odom(node)
    msg.twist.twist.linear.x = np.inf
    node.odom_cb(msg)
    assert_stop(node, "INVALID_ODOM")
    node.ros -= 1
    node.control_loop()
    assert_stop(node, "CLOCK_ROLLBACK")
    assert not node.is_plan_current()


def test_inference_overruns_scan_lifetime(node):
    def slow(obs):
        node.steady += 200_000_000
        return torch.tensor([[1., 0.]])
    node.model = slow
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.control_loop()
    assert_stop(node, "STALE_SCAN")


@pytest.mark.parametrize("output", [[[float("nan"), 1.]], [[1., float("inf")]], [[1.]], [[1, 1]]])
def test_invalid_prediction_stops_both_axes(node, output):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.model.return_value = torch.tensor(output)
    node.control_loop()
    assert_stop(node, "INVALID_ACTION")


def test_history_is_term_major_and_uses_proposal_before_rate_limit(node):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.control_loop()
    first = node.model.call_args.args[0].numpy()[0]
    assert first.shape == (246,)
    np.testing.assert_array_equal(first[:216], np.full(216, .25))
    assert not first[-6:].any()
    assert np.isclose(last(node)[0], .05)
    node.control_loop()
    second = node.model.call_args.args[0].numpy()[0]
    np.testing.assert_array_equal(second[-6:], [0., 0., 0., 0., 1., 0.])
    assert np.isclose(last(node)[0], .1)
    node.hold_position("WAITING_PLAN")
    node.control_loop()
    np.testing.assert_array_equal(node.model.call_args.args[0].numpy()[0], first)


@pytest.mark.parametrize("drop", ["SCAN", "ODOM"])
def test_gazebo_profile_stream_loss(node, drop):
    """取真实 xacro 的传感器规格构造同步序列，不启动 Gazebo 或连接 ROS。"""
    import xml.etree.ElementTree as ET

    xacro = Path(__file__).resolve().parents[1] / "urdf/dashgo_d1_sim.urdf.xacro"
    tree = ET.parse(xacro)
    sensor = tree.find(".//sensor[@name='laser_sensor']")
    drive = tree.find(".//plugin[@name='differential_drive_controller']")
    scan_period = SECOND // int(sensor.findtext("update_rate"))
    odom_period = SECOND // int(drive.findtext("update_rate"))
    sector = sensor.find("ray/scan/horizontal")
    n = int(sector.findtext("samples"))
    angles = np.linspace(float(sector.findtext("min_angle")), float(sector.findtext("max_angle")), n)
    ranges = np.linspace(1., 5., n)
    frame = NS(
        angle_min=float(np.float32(angles[0])), angle_max=float(np.float32(angles[-1])),
        angle_increment=float(np.float32(angles[1] - angles[0])),
        range_min=float(sensor.findtext("ray/range/min")), range_max=float(sensor.findtext("ray/range/max")),
        ranges=ranges,
    )
    tick = round(node.dt * SECOND)
    limit = node.watchdog.limits[drop]
    for t in range(0, limit + tick + 1, 10_000_000):
        node.ros = node.steady = 10 * SECOND + t
        if t == 0 or (drop != "SCAN" and t % scan_period == 0):
            frame.header = header(node)
            node.scan_cb(frame)
        if t == 0 or (drop != "ODOM" and t % odom_period == 0):
            node.odom_cb(odom(node))
        if t % tick:
            continue
        node.control_loop()
        if t < limit:
            assert last(node)[0] > 0
            inputs = node.model.call_args.args[0].numpy()[0]
            expected = np.roll(ranges, -(n // 2)).reshape(72, -1).min(axis=1) / 12
            np.testing.assert_allclose(inputs[:72], expected, rtol=0, atol=1e-6)
        elif t == limit:
            assert_stop(node, "STALE_" + drop)
        else:
            assert last(node) == (0., 0.)


@pytest.mark.parametrize("wrong", [None, (0.2, np.nan), (0.5, 0.0)])
def test_broken_filter_result_stops_both_axes(node, wrong):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.safety_filter = Mock()
    node.safety_filter.filter.return_value = wrong
    node.control_loop()
    assert_stop(node, "SAFETY_FILTER_ERROR")


def test_failed_inference_and_invalid_plan_stop_motion(node):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.control_loop()
    assert last(node)[0] > 0
    node.model.side_effect = RuntimeError("model")
    node.control_loop()
    assert_stop(node, "CONTROL_ERROR")
    node.plan_cb(NS(poses=[]))
    assert_stop(node, "EMPTY_PLAN")


def test_proposal_history_with_reverse_blocked_by_blind_rear(node):
    node.scan_cb(scan(node))
    node.odom_cb(odom(node))
    node.model.return_value = torch.tensor([[-1., 0.]])
    node.control_loop()
    assert last(node) == (0., 0.)
    node.control_loop()
    np.testing.assert_array_equal(node.model.call_args.args[0].numpy()[0][-2:], [-1., 0.])
    assert not node.last_action.any()
