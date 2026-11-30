"""米国版の政府消費と給付金のシナリオ（cf_fiscal_us.py）の基本的な性質"""
import numpy as np

import cf_fiscal_jp as J
import cf_fiscal_us as U


def test_us_scenarios():
    res = U.run()
    assert J.PEG == 8                       # 日本版の既定を書き換えたままにしない
    for (hn, pn, mn), f in res.items():
        np.testing.assert_allclose(f['spend'].iloc[:J.DUR], 1.0, atol=1e-8)
        np.testing.assert_allclose(f['spend'].iloc[J.DUR:], 0.0, atol=1e-8)
        if mn == '据え置き':
            np.testing.assert_allclose(f['ffr'].iloc[:U.PEG], 0.0, atol=1e-8)
    b = U.BASE_HTM
    m = lambda p, mn: res[(b, p, mn)].loc[4, 'mult']
    for p in U.POL:
        assert m(p, '据え置き') > m(p, 'ルール')
    # 給付は HtM 向けの方が一律より効き、政府消費が一番効く（ルールのとき）
    pol = list(U.POL)
    assert m(pol[0], 'ルール') > m(pol[2], 'ルール') > m(pol[1], 'ルール')
