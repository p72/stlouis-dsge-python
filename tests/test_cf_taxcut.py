"""消費税減税シナリオ（jp/cf_taxcut_jp.py）の基本的な性質"""
import numpy as np
import pytest

import cf_taxcut_jp as C


def test_direct_effect():
    assert C.direct_effect(10, 10, 8, 8) == 0
    # 食料品0%: 軽減税率の品目の割合 × (1/1.08 − 1)
    assert C.direct_effect(10, 10, 8, 0) == pytest.approx(100 * C.SH_FOOD * (1 / 1.08 - 1))
    # 増税と減税は符号が逆
    assert C.direct_effect(8, 10, 8, 8) > 0 > C.direct_effect(10, 8, 8, 8)


def test_impulses_temporary_cancel_and_scale():
    fp = np.array([[1.0, 2.0], [3.0, -1.0]]); cols = [0, 2]
    imp = C.scenario_impulses(fp, cols, 4, 3, -1.5, 8)
    tot = sum(imp.values())
    np.testing.assert_allclose(tot, 0)                       # 時限なら減税と戻し増税で打ち消し合う
    np.testing.assert_allclose(imp[3][[0, 2]], -1.5 * fp[1])  # 当期は −大きさ × 指紋
    imp = C.scenario_impulses(fp, cols, 4, 3, -1.5, None)
    assert set(imp) == {2, 3}


def test_zero_cut_equals_baseline():
    m, src, dates, k, out = C.run()
    base = out[('基準経路', '-')]
    assert len(dates) == C.H and dates[k - 1] == C.START
    # 減税シナリオは開始の前々期までは基準経路と同じ
    for (s, _), f in out.items():
        np.testing.assert_allclose(f['ffr'].iloc[:k - 2], base['ffr'].iloc[:k - 2])
