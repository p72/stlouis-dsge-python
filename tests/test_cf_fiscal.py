"""政府消費と給付金のシナリオ（jp/cf_fiscal_jp.py）と、HtM 家計の拡張（Model(htm=True)）の基本的な性質"""
import numpy as np
import pytest

import cf_fiscal_jp as F
from stlouis_dsge import Model


def test_htm_extension_keeps_default_model():
    m0 = Model().solve(verbose=False)
    m1 = Model({'htm_share': 0.0}, htm=True).solve(verbose=False)
    # HtM 0% の拡張モデルは、原典のモデルと同じ応答を返す
    for s in ['g', 't', 'mp']:
        a, b = m0.irf(s, 12), m1.irf(s, 12)
        for v in ['gdp', 'c', 'ffr', 'core_yoy']:
            np.testing.assert_allclose(a[:, m0.idx[v]], b[:, m1.idx[v]], atol=1e-10)


@pytest.mark.parametrize('h', [0.13, 0.3])
def test_htm_steady_state_and_budget(h):
    m = Model({'htm_share': h}, htm=True)
    assert m.check_steady_state()[0] < 1e-9
    assert abs(m.p['walras_check']) < 1e-10


def test_scenarios():
    src, res, cal, th = F.run()
    # 日本設定: 一律給付の1年の限界消費性向が目標どおり
    assert F.transfer_mpc(F.make_model(th, 0.13, cal)) == pytest.approx(F.MPC_TARGET, abs=0.01)
    for (hn, pn, mn), f in res.items():
        # 政府の支出は4四半期だけ、四半期GDPの1%
        np.testing.assert_allclose(f['spend'].iloc[:F.DUR], 1.0, atol=1e-8)
        np.testing.assert_allclose(f['spend'].iloc[F.DUR:], 0.0, atol=1e-8)
        if mn == '据え置き':
            np.testing.assert_allclose(f['ffr'].iloc[:F.PEG], 0.0, atol=1e-8)
    # 低所得向けは HtM 0% では作らない
    assert not any(k[0] == 'HtM 0%（原典の2種類だけ）' and k[1].startswith('③') for k in res)
    b = F.BASE_HTM
    m = lambda p, mn: res[(b, p, mn)].loc[4, 'mult']
    # 金利据え置きの方が効く。給付は低所得向けの方が一律より効く
    for p in F.POL:
        assert m(p, '据え置き') > m(p, 'ルール')
    assert m('③ 低所得向け給付（HtM家計だけ）', 'ルール') > m('② 一律給付（全家計）', 'ルール')
