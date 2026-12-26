"""供 ROS 2 安装包和训练工作区独立使用的制动过滤器。两份源码由回归测试校验。"""

from __future__ import annotations

import numpy as np


def checked_scan(ranges, angle_min: float, angle_increment: float, max_range: float,
                 *, range_min: float = 0.0, range_max: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """保留所有近距值。仅 +Inf 表示无回波，错误值不能替换成可行驶距离。"""
    scan = np.asarray(ranges, dtype=np.float64)
    if (scan.ndim != 1 or scan.size < 2 or not np.isfinite([angle_min, angle_increment, max_range]).all()
            or angle_increment == 0 or not np.isfinite(range_min) or not 0 <= range_min < range_max
            or min(max_range, range_max) <= range_min
            or abs(angle_increment) * (scan.size - 1) > 2*np.pi + 1e-5):
        raise ValueError("无效的雷达范围或角度")
    if (np.any(np.isnan(scan)) or np.any(scan <= 0) or np.any(scan < range_min)
            or np.any(np.isfinite(scan) & (scan > range_max))):
        raise ValueError("雷达包含无效或低于测量下限的读数")
    angles = angle_min + np.arange(scan.size) * angle_increment
    return np.minimum(scan, min(max_range, range_max)), angles


def sector_min(scan: np.ndarray, angles: np.ndarray, center: float, half_width: float,
               *, full: bool = True) -> float:
    """前后制动要求扇区两端均可见。180° 雷达侧向只使用实际覆盖的半侧。"""
    offsets = (angles - center + np.pi) % (2*np.pi) - np.pi
    inside = np.abs(offsets) <= half_width + 1e-6
    if not inside.any():
        return 0.0
    seen = offsets[inside]
    step = abs(angles[1] - angles[0])
    if step > half_width:
        return 0.0
    if full and (seen.min() > -half_width + step + 1e-6 or seen.max() < half_width - step - 1e-6):
        return 0.0
    # 只核对扇区两端会漏掉跨越扫描起止点的内部盲区。
    if full and np.any(np.diff(np.sort(seen)) > step + 1e-6):
        return 0.0
    if not full and np.min(np.abs(seen)) > step + 1e-6:
        return 0.0
    return float(scan[inside].min())


class DynamicsSafetyFilter:
    def __init__(
        self,
        robot_radius: float = 0.20,
        max_accel: float = 1.0,
        max_ang_accel: float = 0.6,
        safety_margin: float = 0.10,
        front_sector_deg: float = 70.0,
        rear_sector_deg: float = 70.0,
        side_sector_deg: float = 50.0,
    ) -> None:
        values = (robot_radius, max_accel, max_ang_accel, front_sector_deg, rear_sector_deg, side_sector_deg)
        if (not np.isfinite((*values, safety_margin)).all() or min(values) <= 0 or safety_margin < 0):
            raise ValueError("非法制动参数")
        self.radius = robot_radius
        self.max_accel = max_accel
        self.max_ang_accel = max_ang_accel
        self.margin = safety_margin
        self.front_sector = np.deg2rad(front_sector_deg / 2.0)
        self.rear_sector = np.deg2rad(rear_sector_deg / 2.0)
        self.side_sector = np.deg2rad(side_sector_deg / 2.0)

    def _limit_linear_speed(self, cmd_v: float, clearance: float) -> float:
        available = max(clearance - self.radius - self.margin, 0.0)
        return float(np.sign(cmd_v) * min(abs(cmd_v), np.sqrt(2.0 * self.max_accel * available)))

    def filter(
        self,
        cmd_v: float,
        cmd_w: float,
        scan_ranges: np.ndarray,
        angle_min: float = -np.pi,
        angle_increment: float | None = None,
        max_range: float = 12.0,
        preserve_turn_in_place: bool = False,
        min_turn_in_place_w: float = 0.0,
    ) -> tuple[float, float]:
        if not np.isfinite([cmd_v, cmd_w, min_turn_in_place_w]).all():
            return 0.0, 0.0
        if angle_increment is None:
            angle_increment = 2.0 * np.pi / max(np.size(scan_ranges), 1)
        try:
            scan, angles = checked_scan(scan_ranges, angle_min, angle_increment, max_range)
        except (TypeError, ValueError, OverflowError):
            return 0.0, 0.0

        if scan.min() <= self.radius:
            return 0.0, 0.0
        if cmd_v > 0.0:
            cmd_v = self._limit_linear_speed(cmd_v, sector_min(scan, angles, 0.0, self.front_sector))
        elif cmd_v < 0.0:
            cmd_v = self._limit_linear_speed(cmd_v, sector_min(scan, angles, np.pi, self.rear_sector))

        if cmd_w != 0.0:
            sides = [sector_min(scan, angles, a, self.side_sector, full=False)
                     for a in (-np.pi/2, np.pi/2)]
            if min(sides) <= self.radius + self.margin:
                return 0.0, 0.0
            if cmd_v == 0.0 and scan.min() <= self.radius + self.margin:
                return 0.0, 0.0
            if preserve_turn_in_place and cmd_v == 0.0 and abs(cmd_w) > 1e-6:
                cmd_w = float(np.sign(cmd_w) * max(abs(cmd_w), min_turn_in_place_w))
        return float(cmd_v), float(cmd_w)
