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
from stlouis_dsge import Model, default_params                  # noqa: E402

SIZE = 0.01           # 四半期GDPの1%を4四半期 = 年間GDPの1%
DUR = 4               # 政策の期間（四半期）
PEG = 8               # 金利据え置きの期間（四半期）
H = 40                # シミュレーションの長さ（この先は解いた政策関数でつなぐ）
HTM = {'HtM 13%（基準, 日本の推計）': 0.13, 'HtM 0%（原典の2種類だけ）': 0.0, 'HtM 30%（他の先進国並み）': 0.30}
BASE_HTM = list(HTM)[0]
POL = {'① 政府消費': 'g', '② 一律給付（全家計）': 't', '③ 低所得向け給付（HtM家計だけ）': 'th'}
MON = {'ルール': False, '据え置き': True}


# 定常状態・財政・家計の構成を日本向けにした値（推定していない「固定パラメータ」。原典は米国の値）
#   名前: (日本の値, 原典の米国の値の説明, 根拠)
JP_CALIB_SRC = {
    'GZ_bar': (1.0021, '1.0049（年1.9%）', '1人当たり実質GDP成長率 1994〜2026Q3 平均 年0.83%（観測データ）'),
    'GN_bar': (1.0, '0.9998', '労働時間のトレンドは0（成長は GZ にまとめる）'),
    'bg_gdp': (4 * 1.37, '年間GDPの64%', 'IMF F&D (2026) の一般政府純債務（広い定義）約137%。総債務は約233%'),
    'g_gdp': (0.198, '0.202', 'ESRI QE 政府最終消費支出/GDP（名目, 2015〜2026Q3 平均）'),
    'taul_bar': (0.30, '0.186', '社会保険料込みの労働所得税率。郡司・宮﨑の日本向け設定 0.3'),
    'tauk_bar': (0.25, '0.218', '消費税の実効税率（定常状態で予算から決まる）が日本の約8%になるように設定'),
    'lam': (0.70, '0.61', '株式・投資信託を持たない世帯をおよそ7割とみた（各種世帯調査の目安）'),
}
JP_CALIB = {k: v[0] for k, v in JP_CALIB_SRC.items()}
MPC_TARGET = 0.25     # 特別定額給付金（2020年）の1年の限界消費性向の推計 0.2〜0.3 の中ほど


def make_model(theta, htm_share, calib=None):
    """calib=None は原典（米国）の固定パラメータ。dict を渡すとその値で上書きする"""
    prm = {k: v for k, v in zip(E.NAMES, theta) if not k.startswith('me_')}
    m = Model({**prm, **(calib or {}), 'htm_share': htm_share}, htm=True)
    m.solve(verbose=False)
    return m


def transfer_mpc(m):
    """一回きりの一律給付（四半期GDPの1%, 第1四半期だけ, 日銀ルール）に対する、1年間の消費の増加 ÷ 給付額"""
    p, ss = m.p, m.ss
    e = np.zeros((H, m.ne))
    x = 0.01 * ss['gdp'] / ss['t']
    e[0, m.sidx['t']] = x / p['sig_t']
    e[1, m.sidx['t']] = -p['rho_t'] * x / p['sig_t']
    y = PerfectForesight(m).run(e)
    return y[:4, m.idx['c']].sum() / y[:4, m.idx['tt']].sum()


def calibrate_psiw(theta, calib, htm_share=0.13, target=MPC_TARGET):
    """労働者の国債の持ち高を変えるコスト psiw を、一律給付の1年の限界消費性向が target になるように決める（二分法, 対数）"""
    from scipy.optimize import brentq
    f = lambda lp: transfer_mpc(make_model(theta, htm_share, {**calib, 'psiw': np.exp(lp)})) - target
    return float(np.exp(brentq(f, np.log(2e-3), np.log(0.5), xtol=1e-4)))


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


def jp_calib(theta):
    c = dict(JP_CALIB)
    c['psiw'] = calibrate_psiw(theta, c)
    return c


def multipliers(theta, calib, h=0.13, k=4):
    """{(政策, 金融政策): k期目までの累積乗数}"""
    m = make_model(theta, h, calib)
    pf = PerfectForesight(m)
    return {(pn, mn): to_frame(m, simulate(m, pf, kind, peg)).loc[k, 'mult']
            for pn, kind in POL.items() for mn, peg in MON.items()}


def steps(theta, calib):
    """米国の設定から1グループずつ日本の値に置き換えたときの累積乗数（4期目, HtM 13%）"""
    groups = [('原典（米国の設定）', []), ('＋成長率', ['GZ_bar', 'GN_bar']), ('＋政府債務', ['bg_gdp']),
              ('＋税率', ['taul_bar', 'tauk_bar']), ('＋政府消費の比率', ['g_gdp']), ('＋労働者の割合', ['lam']),
              ('＋給付の消費性向（psiw）', ['psiw'])]
    rows, cur = [], {}
    for name, keys in groups:
        cur.update({k: calib[k] for k in keys})
        m = make_model(theta, 0.13, cur)
        mu = multipliers(theta, cur)
        rows.append({'変更': name, '消費税の実効税率(内生)': m.p['tauc'], '実質金利(定常, 年%)': 400 * (m.ss['R'] / m.ss['Pi'] - 1),
                     '一律給付の1年MPC': transfer_mpc(m), **{f'{p_}|{m_}': v for (p_, m_), v in mu.items()}})
    # 感応度: 物価の粘着性を米国並みに（日本の推定値はフィリップス曲線が急）
    c2 = {**calib, 'etap': default_params()['etap']}
    m = make_model(theta, 0.13, c2)
    rows.append({'変更': '（感応度）日本設定＋価格の粘着性を米国並み', '消費税の実効税率(内生)': m.p['tauc'],
                 '実質金利(定常, 年%)': 400 * (m.ss['R'] / m.ss['Pi'] - 1), '一律給付の1年MPC': transfer_mpc(m),
                 **{f'{p_}|{m_}': v for (p_, m_), v in multipliers(theta, c2).items()}})
    return pd.DataFrame(rows)


def run(which='mean', calib='jp'):
    """calib='jp' は日本向けの固定パラメータ（既定）、'us' は原典のまま"""
    th, src = posterior_theta(which, return_source=True)
    cal = jp_calib(th) if calib == 'jp' else None
    res = {}
    for hname, h in HTM.items():
        m = make_model(th, h, cal)
        pf = PerfectForesight(m)
        for pname, kind in POL.items():
            for mname, peg in MON.items():
                y = simulate(m, pf, kind, peg)
                if y is not None:
                    res[(hname, pname, mname)] = to_frame(m, y)
    return src, res, cal, th


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')
    plt.rcParams['font.family'] = 'IPAGothic'
    plt.rcParams['axes.unicode_minus'] = False
    which = sys.argv[1] if len(sys.argv) > 1 else 'mean'
    src, res, cal, th = run(which)
    print('使用パラメータ:', src)
    print('日本向けの固定パラメータ:', {k: round(v, 4) for k, v in cal.items()})
    st = steps(th, cal)
    st.to_csv(os.path.join(HERE, 'data', 'cf_fiscal_jp_calib_steps.csv'), index=False, float_format='%.3f')
    with pd.option_context('display.width', 300, 'display.max_columns', 20):
        print(st.round(2).to_string(index=False))
    pd.DataFrame([{'パラメータ': k, '日本の値': cal[k], '原典（米国）': JP_CALIB_SRC[k][1] if k in JP_CALIB_SRC else '0.2794',
                   '根拠': JP_CALIB_SRC[k][2] if k in JP_CALIB_SRC else f'一律給付の1年の限界消費性向が{MPC_TARGET}になるように逆算'}
                  for k in cal]).to_csv(os.path.join(HERE, 'data', 'cf_fiscal_jp_calib.csv'), index=False, float_format='%.4f')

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
    fig.suptitle('GDPの1%を1年間：政府消費と給付金の効き方（HtM家計 13%, 国債で賄い後で増税）【本格版パラメータ＋日本向けの固定パラメータ】',
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_jp.png'), dpi=130)

    # 図2: 家計の種類ごとの消費の寄与（基準, ルール）
    fig, axes = plt.subplots(1, len(POL), figsize=(17, 5.2), sharey=True)
    for ax, pname in zip(axes, POL):
        f = res[(BASE_HTM, pname, 'ルール')]
        ax.plot(q, f.loc[q, 'c_htm'], color='#d95f02', lw=2.2, label='手元資金に余裕がない家計（13%）')
        ax.plot(q, f.loc[q, 'c_w'], color='#1b9e77', lw=2.2, label='貯金できる労働者（57%）')
        ax.plot(q, f.loc[q, 'c_s'], color='#7570b3', lw=2.2, label='資本家（30%）')
        ax.plot(q, f.loc[q, 'c'], color='k', lw=1.4, ls='--', label='消費全体')
        ax.axvspan(0.5, DUR + 0.5, **PROG, label='政策の期間（1年）')
        ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3); ax.set_title(pname)
        ax.set_xlabel('開始からの四半期'); ax.legend(fontsize=8, loc='best'); ax.set_xticks([1, 4, 8, 12, 16, 20])
    axes[0].set_ylabel('消費全体の変化への寄与（%）')
    fig.suptitle('だれの消費が動くか（HtM 13%, 日銀ルール, 日本向けの固定パラメータ）', fontsize=14)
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
    fig.suptitle('累積乗数：HtM家計のシェアと金融政策で比べる（日本向けの固定パラメータ, ③はHtM 0%だと配る相手がいないので空欄）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_jp_mult.png'), dpi=130)
