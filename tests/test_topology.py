import threading
import time
import gudhi as gd
import numpy as np
import pytest

import TopologyModule as tpm

MIN15 = 15 * 60 * 1000
HOUR = 60 * 60 * 1000
DAY = 24 * HOUR
WEEK = 7 * DAY
MONDAY = 1767571200000  # 2026-01-05 00:00 UTC


def circle(count=60, radius=1.0):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def sphere(count=150):
    # Fibonacci lattice: evenly spread and deterministic
    index = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * index / count)
    azimuth = np.pi * (1 + 5 ** 0.5) * index
    return np.column_stack([np.cos(azimuth) * np.sin(polar),
                            np.sin(azimuth) * np.sin(polar), np.cos(polar)])


def torus(side=13):
    # Flat torus in R^4: both loops have the same size
    angles = np.linspace(0, 2 * np.pi, side, endpoint=False)
    a, b = (grid.ravel() for grid in np.meshgrid(angles, angles))
    return np.column_stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)])


def lifetimes(diagram):
    return np.sort(diagram[:, 1] - diagram[:, 0])[::-1]


@pytest.mark.parametrize("shape, loops", [(circle, 1), (sphere, 0), (torus, 2)])
def test_known_shapes_have_expected_loops(shape, loops):
    cloud = shape()
    h0, h1 = tpm.computePersistence(cloud)
    assert np.sum(lifetimes(h1) > 0.5) == loops
    assert len(h0) == len(cloud) - 1  # the component that never dies is dropped
    assert np.all(h0[:, 1] < 0.6)     # one connected piece


def test_two_clusters_leave_one_long_gap_in_h0():
    cloud = np.vstack([circle(20, 0.1), circle(20, 0.1) + 10])
    h0, _ = tpm.computePersistence(cloud)
    assert np.sum(lifetimes(h0) > 5) == 1


def test_default_threshold_matches_full_complex():
    cloud = np.random.default_rng(0).normal(size=(40, 3))
    for auto, full in zip(tpm.computePersistence(cloud), tpm.computePersistence(cloud, 100.0)):
        assert np.sort(auto, axis=0) == pytest.approx(np.sort(full, axis=0))


@pytest.mark.parametrize("cloud", [np.random.default_rng(1).normal(size=(40, 8)),               # like the indicators of a period
                                   np.random.default_rng(2).integers(0, 4, (40, 2)).astype(float)])  # repeated points and equal distances
def test_diagrams_are_the_ones_of_the_complete_complex(cloud):
    tree = gd.RipsComplex(points=cloud).create_simplex_tree(max_dimension=2)  # every edge and triangle, one by one
    tree.compute_persistence(persistence_dim_max=True)
    for dimension, diagram in enumerate(tpm.computePersistence(cloud)):
        expected = tree.persistence_intervals_in_dimension(dimension)
        expected = expected[np.isfinite(expected[:, 1]) & (expected[:, 1] > expected[:, 0])]  # born and dead at once: no information
        diagram = diagram[diagram[:, 1] > diagram[:, 0]]
        assert len(expected) > 0
        assert np.array(sorted(diagram.tolist())) == pytest.approx(np.array(sorted(expected.tolist())))


def test_deaths_beyond_epsilon_are_capped():
    h0, h1 = tpm.computePersistence(circle(), 0.5)
    assert h1[:, 1].tolist() == [0.5]
    two_pieces, _ = tpm.computePersistence(np.array([[0.0], [0.1], [10.0]]), 1.0)
    assert sorted(two_pieces[:, 1]) == pytest.approx([0.1, 1.0])


def test_distance_between_known_diagrams():
    a, b = np.array([[0.0, 4.0]]), np.array([[0.0, 5.0]])
    w1, w2, bottleneck = tpm.computePersistenceDistance(a, b)
    assert (w1, w2, bottleneck) == pytest.approx((1, 1, 1))
    assert tpm.computePersistenceDistance(a, a) == pytest.approx((0, 0, 0))


def test_each_distance_joins_the_moves_in_its_own_way():
    a, b = np.array([[0.0, 4.0], [10.0, 14.0]]), np.array([[0.0, 5.0], [10.0, 15.0]])  # two points, each one moves by 1
    assert tpm.computePersistenceDistance(a, b) == pytest.approx((2, 2 ** 0.5, 1))     # sum, root of the sum of squares, largest


def test_distance_to_empty_diagram_is_finite():
    w1, w2, bottleneck = tpm.computePersistenceDistance(np.array([[0.0, 2.0]]), np.empty((0, 2)))
    assert bottleneck == pytest.approx(1)
    assert (w1, w2) == pytest.approx((2 ** 0.5, 2 ** 0.5))


def indicators(count, seed=0):
    return np.random.default_rng(seed).normal(100, 1, size=(count, 4))


def test_row_has_the_distances_in_the_order_of_the_table():
    clouds = indicators(96), indicators(96, 1)
    diagrams = [tpm.computePersistence(cloud / np.vstack(clouds).std(axis=0)) for cloud in clouds]
    (w1_h0, w2_h0, b_h0), (w1_h1, w2_h1, b_h1) = [tpm.computePersistenceDistance(*pair) for pair in zip(*diagrams)]
    assert tpm.computeCloudDistances(*clouds) == pytest.approx([b_h0, w1_h0, w2_h0, b_h1, w1_h1, w2_h1])


def test_indicator_that_never_changes_does_not_count():
    day, next_day, constant = indicators(96), indicators(96, 1), np.full((96, 1), 100.0)
    row = tpm.computeCloudDistances(np.hstack([day, constant]), np.hstack([next_day, constant]))
    assert row == pytest.approx(tpm.computeCloudDistances(day, next_day))


def test_day_rows_carry_period_times():
    times = MONDAY + MIN15 * np.arange(96 * 3)
    rows = tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY)
    assert [row[:2] for row in rows] == [[MONDAY + DAY, MONDAY + 2 * DAY],
                                         [MONDAY + 2 * DAY, MONDAY + 3 * DAY]]
    assert np.all(np.isfinite(rows)) and np.all(np.array(rows)[:, 2:5] > 0)


def test_weeks_start_on_monday():
    times = MONDAY - 30 * HOUR + HOUR * np.arange(30 + 168 * 2)
    rows = tpm.computePeriodDistances(times, indicators(len(times)), HOUR, WEEK)
    assert [row[:2] for row in rows] == [[MONDAY + WEEK, MONDAY + 2 * WEEK]]


def test_unfinished_period_is_skipped():
    times = MONDAY + MIN15 * np.arange(96 * 2 - 1)
    assert tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY) == []


def test_missing_candle_removes_rows_that_need_that_period():
    times = np.delete(MONDAY + MIN15 * np.arange(96 * 4), 96 + 10)
    rows = tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY)
    assert [row[0] for row in rows] == [MONDAY + 3 * DAY]


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_invalid_indicator_removes_rows_that_need_that_period(bad):
    times = MONDAY + MIN15 * np.arange(96 * 4)
    data = indicators(len(times))
    data[96 + 10, 2] = bad
    rows = tpm.computePeriodDistances(times, data, MIN15, DAY)
    assert [row[0] for row in rows] == [MONDAY + 3 * DAY]


def test_later_candles_do_not_change_earlier_rows():
    times = MONDAY + MIN15 * np.arange(96 * 4)
    data = indicators(len(times))
    data[96 * 3:] *= 50
    short = tpm.computePeriodDistances(times[:96 * 3], data[:96 * 3], MIN15, DAY)
    assert tpm.computePeriodDistances(times, data, MIN15, DAY)[:2] == short


def test_indicator_units_do_not_change_distances():
    times = MONDAY + MIN15 * np.arange(96 * 2)
    data = indicators(len(times))
    base = tpm.computePeriodDistances(times, data, MIN15, DAY)
    scaled = tpm.computePeriodDistances(times, data * [1, 1, 1, 1e6], MIN15, DAY)
    assert scaled[0] == pytest.approx(base[0])


def test_distance_is_zero_only_if_the_period_repeats():
    times = MONDAY + MIN15 * np.arange(96 * 3)
    day = indicators(96)
    wilder = 100 + 3 * (day - 100)
    same, larger = tpm.computePeriodDistances(times, np.vstack([day, day, wilder]), MIN15, DAY)
    assert same[2:] == pytest.approx([0] * 6)
    assert min(larger[2:]) > 0.05


def test_periods_are_computed_at_the_same_time(monkeypatch):
    # The distances are most of the time of "Clear and Process Raw Data"
    both = threading.Barrier(2, timeout=60)  # breaks if one day has to wait for the other to end
    distance = tpm.computePersistenceDistance

    def wait_for_the_other_day(*diagrams):
        both.wait()
        return distance(*diagrams)

    times = np.arange(3 * 96) * MIN15
    expected = tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY)
    monkeypatch.setattr(tpm, "THREADS", 2)
    monkeypatch.setattr(tpm, "computePersistenceDistance", wait_for_the_other_day)
    assert tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY) == expected
    assert len(expected) == 2


def test_error_in_one_period_reaches_the_caller(monkeypatch):
    # Without it, the rows of that period would be missing with no warning
    def fail(*clouds):
        raise ArithmeticError("no diagram")

    monkeypatch.setattr(tpm, "computeCloudDistances", fail)
    times = np.arange(3 * 96) * MIN15
    with pytest.raises(ArithmeticError):
        tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY)


def test_progress_is_reported_for_every_period():
    times = np.arange(4 * 96) * MIN15
    seen = []
    tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY, lambda *progress: seen.append(progress))
    assert [progress for progress in dict.fromkeys(seen) if progress != (0, 3)] == [(1, 3), (2, 3), (3, 3)]


def test_progress_is_also_reported_during_a_slow_period(monkeypatch):
    # The window answers there, and the first ones end at the same time
    reported = threading.Event()

    def slow(*clouds):
        assert reported.wait(60), "nothing was reported before the period ended"
        return [0.0] * 6

    monkeypatch.setattr(tpm, "computeCloudDistances", slow)
    times = np.arange(3 * 96) * MIN15
    seen = []
    tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY, lambda *progress: seen.append(progress) or reported.set())
    assert seen[0] == (0, 2) and seen[-1] == (2, 2)


def test_periods_start_after_the_last_one_is_submitted(monkeypatch):
    # Before that they take the interpreter from the main thread, and the window does not answer
    submitted, before = [], []
    submit = tpm.ThreadPoolExecutor.submit

    def slow_submit(pool, *args):
        time.sleep(.05)
        submitted.append(1)
        return submit(pool, *args)

    monkeypatch.setattr(tpm.ThreadPoolExecutor, "submit", slow_submit)
    monkeypatch.setattr(tpm, "computeCloudDistances", lambda *clouds: before.append(len(submitted)) or [0.0] * 6)
    times = np.arange(5 * 96) * MIN15
    tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY)
    assert before == [4] * 4


def test_stopping_at_a_period_does_not_compute_the_rest(monkeypatch):
    computed = []
    monkeypatch.setattr(tpm, "THREADS", 1)
    monkeypatch.setattr(tpm, "computeCloudDistances", lambda *clouds: computed.append(1) or time.sleep(.02) or [0.0] * 6)

    def stop(*progress):
        raise SystemExit

    times = np.arange(60 * 96) * MIN15
    with pytest.raises(SystemExit):
        tpm.computePeriodDistances(times, indicators(len(times)), MIN15, DAY, stop)
    assert len(computed) < 10  # of 59


def test_example_points_are_on_the_sphere_and_on_the_torus():
    ball = tpm.generateDataManifold_Sphere(50, 3, 2.0)
    assert ball.shape == (50, 3) and np.linalg.norm(ball, axis=1) == pytest.approx(np.full(50, 2.0))
    ring = tpm.generateDataManifold_Torus(50, 2)  # one circle of radius 1 for each dimension
    assert ring.shape == (50, 4) and np.hypot(ring[:, ::2], ring[:, 1::2]) == pytest.approx(np.ones((50, 2)))
