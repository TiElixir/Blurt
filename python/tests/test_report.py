from phase0.report import paired


def test_paired_interval():
    a, b = [1] * 60 + [0] * 40, [1] * 50 + [0] * 50
    d, lo, hi = paired(a, b)
    assert abs(d - 10) < 1e-9 and 3 < lo < 6 and 14 < hi < 18


def test_identical_runs_have_zero_width():
    assert paired([1, 0, 1], [1, 0, 1]) == (0, 0, 0)
