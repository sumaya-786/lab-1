import math

import pytest

from voiceguard.stats import binom_cdf, clopper_pearson, percentile


def test_cp_zero_successes_closed_form():
    # with k = 0 the upper bound is 1 - (alpha/2)^(1/n)
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-6)


def test_cp_all_successes_closed_form():
    lo, hi = clopper_pearson(20, 20)
    assert hi == 1.0
    assert lo == pytest.approx(0.025 ** (1 / 20), abs=1e-6)


def test_cp_reference_value():
    # 5/10, reference from R: binom.test(5, 10)$conf.int
    lo, hi = clopper_pearson(5, 10)
    assert lo == pytest.approx(0.187086, abs=1e-5)
    assert hi == pytest.approx(0.812914, abs=1e-5)


def test_cp_contains_point_estimate_and_narrows():
    w = []
    for n in (20, 200, 2000):
        k = int(0.9 * n)
        lo, hi = clopper_pearson(k, n)
        assert lo < k / n < hi
        w.append(hi - lo)
    assert w[0] > w[1] > w[2]


def test_binom_cdf_sums_to_one():
    assert binom_cdf(10, 10, 0.3) == 1.0
    assert math.isclose(binom_cdf(0, 3, 0.5), 0.125)


def test_percentile_nearest_rank():
    v = list(range(1, 101))
    assert percentile(v, 50) == 50
    assert percentile(v, 99) == 99
    assert percentile(v, 100) == 100
