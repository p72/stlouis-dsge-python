"""
シナリオ: 政府消費を増やすのと、給付金（移転支出）を配るのとでは、GDP・消費・物価・政策金利への効き方がどう違うか

使い方:  python jp/cf_fiscal_jp.py [mean|mode]   （既定は mean。事後平均の探し方は hd_jp_est.posterior_theta と同じ）

考え方
  このモデルには、もともと財政のブロックがある（政府消費 g、移転支出 t、国債、国債残高に反応する労働所得税・資本所得税）。
  家計は2種類で、労働者（人口の61%、国債の持ち高を変えるとコストがかかる）と資本家（39%、資本と国債を自由に持つ）。
  ここに「手元資金に余裕がない家計」（hand-to-mouth, HtM）を加えた（stlouis_dsge.Model(htm=True)）。
  HtM 家計は労働者の一部で、労働所得と給付をその期に全部使う（貯金も借金もしない）。人口シェアは日本の家計データの推計
  （Hara, Unayama and Weidner 2016: 約13%）を基準にし、0%（原典の2種類だけ）と30%（他の先進国並み）でも計算する。

  政策はどれも「GDPの1%（年額）を1年間（4四半期）に均等に配る/使う」。財源は国債で、あとから税率がルールどおり上がる。
  政策は開始の期に1年分まとめて発表され、家計・企業は先を読んで動く（完全予見の線形シミュレーション）。
    ① 政府消費: g を4四半期、四半期GDPの1%ずつ増やす
    ② 一律給付: すべての家計に同じ額（移転 t）を配る。資本家（お金持ち）にも配る
    ③ 低所得向け給付: HtM 家計だけに配る
  金融政策は2通り。
    ルール: 日銀はモデルのテイラー則どおりに動く（需要・物価が上がれば利上げ）
    据え置き: 開始から8四半期は政策金利を変えない（そのことを最初に約束し、家計・企業も知っている）。
              テイラー則に先読みされた金融政策ショックを足して、金利の変化をゼロに保つ。

出力:
  figures/cf_fiscal_jp.png          3つの政策×4変数（HtM 13%, ルールと据え置き）
  figures/cf_fiscal_jp_cons.png     家計の種類ごとの消費（なぜ効き方が違うか）
  figures/cf_fiscal_jp_mult.png     累積乗数（HtM 0・13・30%, ルールと据え置き）
  data/cf_fiscal_jp.csv             すべての経路（定常状態からの差）
  data/cf_fiscal_jp_summary.csv     4・8・12期目の効果と累積乗数
"""
import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import estimate_jp as E                                         # noqa: E402
from hd_jp_est import posterior_theta                           # noqa: E402
from stlouis_dsge import Model                                  # noqa: E402

SIZE = 0.01           # 四半期GDPの1%を4四半期 = 年間GDPの1%
DUR = 4               # 政策の期間（四半期）
PEG = 8               # 金利据え置きの期間（四半期）
H = 40                # シミュレーションの長さ（この先は解いた政策関数でつなぐ）
HTM = {'HtM 13%（基準, 日本の推計）': 0.13, 'HtM 0%（原典の2種類だけ）': 0.0, 'HtM 30%（他の先進国並み）': 0.30}
BASE_HTM = list(HTM)[0]
POL = {'① 政府消費': 'g', '② 一律給付（全家計）': 't', '③ 低所得向け給付（HtM家計だけ）': 'th'}
MON = {'ルール': False, '据え置き': True}


def make_model(theta, htm_share):
    prm = {k: v for k, v in zip(E.NAMES, theta) if not k.startswith('me_')}
    m = Model({**prm, 'htm_share': htm_share}, htm=True)
    m.solve(verbose=False)
    return m


class PerfectForesight:
    """線形化した A y(t+1) + B y(t) + C y(t-1) + D e(t) = 0 を、t=1..T のショック列を最初から知っている前提で解く。
    y(0)=0、y(T+1)=P y(T)（T の先はショックなし）。LU 分解は1回だけ。"""

    def __init__(self, m, T=H):
        self.m, self.T, n = m, T, m.n
        A, B, C = m.Am, m.Bm, m.Cm
        blocks = [[None] * T for _ in range(T)]
        for t in range(T):
            blocks[t][t] = sp.csr_matrix(B + (A @ m.P if t == T - 1 else 0))
            if t > 0:
                blocks[t][t - 1] = sp.csr_matrix(C)
            if t < T - 1:
                blocks[t][t + 1] = sp.csr_matrix(A)
        self.lu = splu(sp.bmat(blocks, format='csc'))

    def run(self, eps):
        """eps: (T, ne) のショック列 → (T, n) の経路（定常状態からの差）"""
        rhs = -(eps @ self.m.Dm.T).reshape(-1)
        return self.lu.solve(rhs).reshape(self.T, self.m.n)


def policy_shocks(m, kind):
    """政策の4四半期分のショック列（標準化された撹乱項）と、その期の支出額（四半期GDP比）"""
    p, ss, ne = m.p, m.ss, m.ne
    eps = np.zeros((H, ne))
    dG = SIZE * ss['gdp']
    if kind == 'th':
        mu = p['htm_share']
        if mu == 0:
            return None
        lvl = np.r_[np.full(DUR, dG / mu), np.zeros(H - DUR)]          # HtM 1人あたりの水準
        eps[:, m.sidx['th']] = lvl                                       # rho_th=0, 撹乱項 = 水準
        return eps
    bar, rho, sig = {'g': (ss['g'], p['rho_g'], p['sig_g']), 't': (ss['t'], p['rho_t'], p['sig_t'])}[kind]
    x = np.r_[np.full(DUR, dG / bar), np.zeros(H - DUR)]                # 対数の乖離（線形モデルなので水準の差 = dG）を4期だけ
    xl = np.r_[0, x[:-1]]
    eps[:, m.sidx[kind]] = (x - rho * xl) / sig
    return eps


def simulate(m, pf, kind, peg):
    eps = policy_shocks(m, kind)
    if eps is None:
        return None
    y = pf.run(eps)
    if peg:
        # 1..PEG 期の政策金利の変化をゼロにする、先読みされた金融政策ショック
        j = m.idx['ffr']
        M = np.zeros((PEG, PEG))
        for k in range(PEG):
            e = np.zeros((H, m.ne)); e[k, m.sidx['mp']] = 1.0
            M[:, k] = pf.run(e)[:PEG, j]
        a = np.linalg.solve(M, -y[:PEG, j])
        e = np.zeros((H, m.ne)); e[:PEG, m.sidx['mp']] = a
        y = y + pf.run(e)
    return y


def to_frame(m, y):
    j, ss = m.idx, m.ss
    pct = lambda v: 100 * y[:, j[v]] / ss[v]
    mu, lamS, lam = m.p['htm_share'], m.p['lam'] - m.p['htm_share'], m.p['lam']
    spend = y[:, j['g']] + y[:, j['tt']] + mu * y[:, j['th']]          # 政府の支出の増加（水準）
    c_type = lambda nn, no: y[:, j[nn]] + ss['pO'] * y[:, j[no]]       # 種類別の消費（水準）
    out = pd.DataFrame({
        'gdp': pct('gdp'), 'c': pct('c'), 'i': pct('i'),
        'core_yoy': y[:, j['core_yoy']], 'ffr': y[:, j['ffr']], 'gap': y[:, j['gap']],
        'debt': 100 * ((ss['bg'] + y[:, j['bg']]) / (ss['gdp'] + y[:, j['gdp']]) - ss['bg'] / ss['gdp']) / 4,
        'taul': 100 * y[:, j['taul']],
        'spend': 100 * spend / ss['gdp'],
        # 消費の増加への寄与（%、全体の消費 c に対して）
        'c_htm': 100 * mu * c_type('cNh', 'cOh') / ss['c'],
        'c_w': 100 * lamS * c_type('cNw', 'cOw') / ss['c'],
        'c_s': 100 * (1 - lam) * c_type('cNs', 'cOs') / ss['c'],
    }, index=pd.RangeIndex(1, H + 1, name='開始からの四半期'))
    out['mult'] = out['gdp'].cumsum() / out['spend'].cumsum()        # 累積乗数 ΣΔGDP / Σ支出
    return out


def run(which='mean'):
    th, src = posterior_theta(which, return_source=True)
    res = {}
    for hname, h in HTM.items():
        m = make_model(th, h)
        pf = PerfectForesight(m)
        for pname, kind in POL.items():
            for mname, peg in MON.items():
                y = simulate(m, pf, kind, peg)
                if y is not None:
                    res[(hname, pname, mname)] = to_frame(m, y)
    return src, res


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')
    plt.rcParams['font.family'] = 'IPAGothic'
    plt.rcParams['axes.unicode_minus'] = False
    which = sys.argv[1] if len(sys.argv) > 1 else 'mean'
    src, res = run(which)
    print('使用パラメータ:', src)

    pd.concat({' | '.join(k): v for k, v in res.items()}, axis=1).to_csv(
        os.path.join(HERE, 'data', 'cf_fiscal_jp.csv'), float_format='%.5f')
    rows = []
    for (hname, pname, mname), f in res.items():
        for k in [1, 4, 8, 12]:
            r = f.loc[k]
            rows.append({'HtMシェア': hname, '政策': pname, '金融政策': mname, '何期目': k,
                         '実質GDP(%)': r['gdp'], '実質消費(%)': r['c'], '設備投資など(%)': r['i'],
                         'コアCPI前年比(%pt)': r['core_yoy'], '政策金利(%pt)': r['ffr'],
                         '政府債務/年間GDP(%pt)': r['debt'], '累積乗数': r['mult']})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(HERE, 'data', 'cf_fiscal_jp_summary.csv'), index=False, float_format='%.3f')
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 300):
        print(summ[summ['何期目'].isin([1, 4, 8])].round(2).to_string(index=False))

    q = np.arange(1, 21)
    C_RULE, C_PEG = '#1f6fb5', '#d62728'
    PROG = dict(color='#2ca02c', alpha=0.08)

    # 図1: 3政策 × 4変数（基準: HtM 13%）
    panels = [('gdp', '実質GDP（定常状態との差, %）'), ('c', '実質消費（%）'),
              ('core_yoy', 'コアCPI前年比（%pt）'), ('ffr', '政策金利（%pt）')]
    fig, axes = plt.subplots(len(panels), len(POL), figsize=(17, 15), sharey='row')
    for c_i, pname in enumerate(POL):
        for r_i, (v, ttl) in enumerate(panels):
            ax = axes[r_i, c_i]
            for mname, col, ls in [('ルール', C_RULE, '-'), ('据え置き', C_PEG, '--')]:
                f = res[(BASE_HTM, pname, mname)]
                lab = '日銀がルールどおり利上げ' if mname == 'ルール' else f'金利を{PEG}四半期据え置き'
                ax.plot(q, f.loc[q, v], color=col, lw=2.2, ls=ls, label=lab)
            if v == 'gdp':
                f0 = res[(list(HTM)[1], pname, 'ルール')] if (list(HTM)[1], pname, 'ルール') in res else None
                if f0 is not None:
                    ax.plot(q, f0.loc[q, v], color='#7f7f7f', lw=1.3, ls=':', label='参考: HtM 0%・ルール（原典の家計）')
                ax.plot(q, res[(BASE_HTM, pname, 'ルール')].loc[q, 'spend'], color='#2ca02c', lw=1, ls='-.',
                        label='政府が使う/配る額（GDP比%）')
            ax.axvspan(0.5, DUR + 0.5, **PROG, label='政策の期間（1年）')
            ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='best'); ax.set_xticks([1, 4, 8, 12, 16, 20])
            if r_i == 0:
                ax.set_title(pname, fontsize=12)
            if c_i == 0:
                ax.set_ylabel(ttl)
            if r_i == len(panels) - 1:
                ax.set_xlabel('開始からの四半期')
    fig.suptitle('GDPの1%を1年間：政府消費と給付金の効き方（HtM家計 13%, 国債で賄い後で増税）【本格版パラメータ】',
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_jp.png'), dpi=130)

    # 図2: 家計の種類ごとの消費の寄与（基準, ルール）
    fig, axes = plt.subplots(1, len(POL), figsize=(17, 5.2), sharey=True)
    for ax, pname in zip(axes, POL):
        f = res[(BASE_HTM, pname, 'ルール')]
        ax.plot(q, f.loc[q, 'c_htm'], color='#d95f02', lw=2.2, label='手元資金に余裕がない家計（13%）')
        ax.plot(q, f.loc[q, 'c_w'], color='#1b9e77', lw=2.2, label='貯金できる労働者（48%）')
        ax.plot(q, f.loc[q, 'c_s'], color='#7570b3', lw=2.2, label='資本家（39%）')
        ax.plot(q, f.loc[q, 'c'], color='k', lw=1.4, ls='--', label='消費全体')
        ax.axvspan(0.5, DUR + 0.5, **PROG, label='政策の期間（1年）')
        ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3); ax.set_title(pname)
        ax.set_xlabel('開始からの四半期'); ax.legend(fontsize=8, loc='best'); ax.set_xticks([1, 4, 8, 12, 16, 20])
    axes[0].set_ylabel('消費全体の変化への寄与（%）')
    fig.suptitle('だれの消費が動くか（HtM 13%, 日銀ルール）', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_jp_cons.png'), dpi=130)

    # 図3: 累積乗数（4期目・8期目）
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    cols = {'HtM 0%（原典の2種類だけ）': '#bdbdbd', 'HtM 13%（基準, 日本の推計）': '#1f6fb5', 'HtM 30%（他の先進国並み）': '#08306b'}
    hord = [list(HTM)[1], list(HTM)[0], list(HTM)[2]]
    for ax, k in zip(axes, [4, 8]):
        xs = np.arange(len(POL) * 2)
        w = 0.26
        for i, hname in enumerate(hord):
            vals = [res[(hname, p_, m_)].loc[k, 'mult'] if (hname, p_, m_) in res else np.nan
                    for p_ in POL for m_ in MON]
            b = ax.bar(xs + (i - 1) * w, vals, w, color=cols[hname], edgecolor='k', lw=0.4, label=hname)
            for xx, vv in zip(xs + (i - 1) * w, vals):
                if np.isfinite(vv):
                    ax.text(xx, vv + (0.02 if vv >= 0 else -0.06), f'{vv:.2f}', ha='center', fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{p_.split("（")[0]}\n{m_}' for p_ in POL for m_ in MON], fontsize=9)
        ax.axhline(0, color='k', lw=0.8); ax.axhline(1, color='k', lw=0.6, ls=':')
        ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=8.5, loc='upper right')
        ax.set_title(f'{k}四半期目までの累積乗数（ΣGDPの増加 ÷ Σ政府が使った額）')
    axes[0].set_ylabel('乗数（1 = 使った額と同じだけGDPが増える）')
    fig.suptitle('累積乗数：HtM家計のシェアと金融政策で比べる（③はHtM 0%だと配る相手がいないので空欄）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_jp_mult.png'), dpi=130)
