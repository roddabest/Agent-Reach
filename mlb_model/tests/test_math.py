import pytest

from mlb_model import odds
from mlb_model.features import blend, elo_update, elo_win_prob, fip, ip_to_outs


def test_implied_prob():
    assert odds.implied_prob(-150) == pytest.approx(0.6)
    assert odds.implied_prob(100) == pytest.approx(0.5)
    assert odds.implied_prob(300) == pytest.approx(0.25)


def test_no_vig_sums_to_one():
    a, h = odds.no_vig(-171, 145)
    assert a + h == pytest.approx(1.0)
    assert a > h


def test_expected_value_and_kelly():
    assert odds.expected_value(0.5, 100) == pytest.approx(0.0)
    assert odds.expected_value(0.6, 100) == pytest.approx(0.2)
    assert odds.kelly(0.6, 100, fraction=1.0) == pytest.approx(0.2)
    assert odds.kelly(0.4, 100) == 0.0


def test_ip_to_outs():
    assert ip_to_outs("5.2") == 17
    assert ip_to_outs("0.1") == 1
    assert ip_to_outs("9.0") == 27


def test_fip_league_average_line():
    # 1 HR, 3 BB, 0 HBP, 8 K in 6 IP -> (13 + 9 - 16)/6 + const
    assert fip(1, 3, 0, 8, 18) == pytest.approx(1.0 + 3.15)


def test_blend():
    assert blend(5.0, 0, 4.0, 10) == 4.0
    assert blend(5.0, 10, 3.0, 10) == 4.0


def test_elo_is_zero_sum_and_rewards_winner():
    h, a = elo_update(1500, 1500, 5, 2)
    assert h > 1500 > a
    assert h + a == pytest.approx(3000)
    assert elo_win_prob(1500, 1500) > 0.5  # home field
