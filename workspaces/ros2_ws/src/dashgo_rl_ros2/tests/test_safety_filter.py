import numpy as np

from dashgo_rl_ros2.safety_filter import DynamicsSafetyFilter


def test_safety_filter_preserves_safe_forward_motion():
    filt = DynamicsSafetyFilter(robot_radius=0.2, max_accel=1.0)
    scan = np.full(360, 5.0, dtype=np.float32)

    safe_v, safe_w = filt.filter(0.2, 0.3, scan)

    assert np.isclose(safe_v, 0.2)
    assert np.isclose(safe_w, 0.3)


def test_safety_filter_limits_forward_speed_when_front_blocked():
    filt = DynamicsSafetyFilter(robot_radius=0.2, max_accel=1.0, safety_margin=0.1)
    scan = np.full(360, 5.0, dtype=np.float32)
    scan[170:190] = 0.28

    safe_v, _ = filt.filter(0.3, 0.0, scan)

    assert safe_v < 0.3
    assert safe_v >= 0.0


def test_safety_filter_allows_but_limits_reverse_motion():
    filt = DynamicsSafetyFilter(robot_radius=0.2, max_accel=1.0, safety_margin=0.1)
    scan = np.full(360, 5.0, dtype=np.float32)
    scan[:15] = 0.25
    scan[-15:] = 0.25

    safe_v, _ = filt.filter(-0.2, 0.0, scan)

    assert safe_v <= 0.0
    assert abs(safe_v) < 0.2


def test_safety_filter_preserves_turn_in_place_speed_when_side_clearance_sufficient():
    filt = DynamicsSafetyFilter(robot_radius=0.2, max_accel=1.0, safety_margin=0.05)
    scan = np.full(360, 5.0, dtype=np.float32)

    safe_v, safe_w = filt.filter(
        0.0,
        0.1,
        scan,
        preserve_turn_in_place=True,
        min_turn_in_place_w=0.35,
    )

    assert np.isclose(safe_v, 0.0)
    assert np.isclose(safe_w, 0.35)


def test_safety_filter_blocks_blind_reverse_when_rear_sector_is_unobserved():
    filt = DynamicsSafetyFilter(robot_radius=0.2, max_accel=1.0, safety_margin=0.05)
    scan = np.full(180, 5.0, dtype=np.float32)

    safe_v, safe_w = filt.filter(
        -0.2,
        0.0,
        scan,
        angle_min=-np.pi / 2.0,
        angle_increment=np.pi / 179.0,
    )

    assert np.isclose(safe_v, 0.0)
    assert np.isclose(safe_w, 0.0)


def test_too_close_is_not_removed_as_an_outlier():
    filt = DynamicsSafetyFilter()
    for distance in (0.0, 0.04, 0.05, 0.051, 0.1, -np.inf, np.nan):
        scan = np.full(181, 2.0)
        scan[90] = distance
        assert filt.filter(0.3, 0.0, scan, -np.pi/2, np.pi/180) == (0.0, 0.0)
    scan[90] = np.inf  # REP-117，超量程的无回波
    assert filt.filter(0.3, 0.0, scan, -np.pi/2, np.pi/180) == (0.3, 0.0)


def test_no_motion_with_unusable_measurements_or_missing_coverage():
    filt = DynamicsSafetyFilter()
    for scan in ([], [5.0], [np.nan]*360, [0.0]*360, [-np.inf]*360):
        assert filt.filter(0.3, 0.4, scan) == (0.0, 0.0)
    for inc in (0.0, np.nan, np.inf):
        assert filt.filter(0.3, 0.4, np.ones(360), angle_increment=inc) == (0.0, 0.0)
    for v, w in ((np.nan, 0), (0.2, np.inf)):
        assert filt.filter(v, w, np.ones(360)) == (0.0, 0.0)
    assert filt.filter(0.3, 0.0, np.ones(10), -0.1, 0.02) == (0.0, 0.0)


def test_rotation_guard_cannot_restore_speed_next_to_obstacle():
    filt = DynamicsSafetyFilter()
    scan = np.full(360, 2.0)
    scan[90] = 0.04
    assert filt.filter(0.0, 0.1, scan, preserve_turn_in_place=True, min_turn_in_place_w=0.35) == (0.0, 0.0)
    assert filt.filter(0.2, 0.1, scan) == (0.0, 0.0)


def test_both_deployable_safety_filters_stay_in_sync():
    from pathlib import Path
    root = Path(__file__).resolve().parents[5]
    ros = Path(__file__).resolve().parents[1] / "dashgo_rl_ros2" / "safety_filter.py"
    core = root / "src" / "dashgo_rl" / "safety_filter.py"
    assert core.read_text(encoding="utf-8") == ros.read_text(encoding="utf-8")


def test_internal_gap_in_rear_sector_prevents_reverse():
    # -150..150° sees both edges of a ±35° rear sector, but misses its center.
    filt = DynamicsSafetyFilter()
    assert filt.filter(-0.15, 0.0, np.ones(301), np.deg2rad(-150), np.deg2rad(1)) == (0.0, 0.0)
    assert filt.filter(-0.15, 0.0, np.ones(360)) == (-0.15, 0.0)
