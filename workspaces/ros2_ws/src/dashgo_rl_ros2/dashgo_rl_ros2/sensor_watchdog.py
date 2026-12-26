"""检测传感器断流和旧消息。ROS 时间与进程单调时钟分别比较，不混算。"""

from __future__ import annotations

import math


class SensorWatchdog:
    def __init__(self, scan_timeout_sec: float, odom_timeout_sec: float) -> None:
        self.limits = {}
        for name, limit in (("SCAN", scan_timeout_sec), ("ODOM", odom_timeout_sec)):
            if not math.isfinite(limit) or limit < 1e-9:
                raise ValueError(f"{name} 时效阈值必须是正的有限秒数")
            self.limits[name] = int(limit * 1_000_000_000)
        self.stamps: dict[str, int] = {}
        self.received: dict[str, int] = {}
        self.last_ros_ns: int | None = None

    def invalidate(self) -> None:
        # 保留时间戳水位，重复帧不能解除故障。
        self.received.clear()

    def _clock_changed(self, ros_ns: int) -> bool:
        backwards = self.last_ros_ns is not None and ros_ns < self.last_ros_ns
        self.last_ros_ns = ros_ns
        if backwards:
            self.stamps.clear()
            self.invalidate()
        return backwards

    def observe(self, name: str, stamp_ns: int, ros_ns: int, steady_ns: int) -> str | None:
        if self._clock_changed(ros_ns):
            return "CLOCK_ROLLBACK"
        if stamp_ns <= 0 or stamp_ns > ros_ns:
            reason = f"INVALID_{name}_STAMP"
        elif stamp_ns <= self.stamps.get(name, 0):
            reason = f"OUT_OF_ORDER_{name}"
        elif ros_ns - stamp_ns >= self.limits[name]:
            reason = f"STALE_{name}"
        else:
            self.stamps[name] = stamp_ns
            self.received[name] = steady_ns
            return None
        self.invalidate()
        return reason

    def blocked(self, ros_ns: int, steady_ns: int) -> str | None:
        if self._clock_changed(ros_ns):
            return "CLOCK_ROLLBACK"
        for name, limit in self.limits.items():
            if name not in self.received:
                return f"WAITING_{name}"
            if (not 0 <= ros_ns - self.stamps[name] < limit
                    or not 0 <= steady_ns - self.received[name] < limit):
                self.invalidate()
                return f"STALE_{name}"
        return None
