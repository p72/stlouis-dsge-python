"""
シナリオ（米国版）: 政府消費を増やすのと、給付金（移転支出）を配るのとでは、GDP・消費・物価・FF金利への効き方がどう違うか

使い方:  python cf_fiscal_us.py

日本版 jp/cf_fiscal_jp.py と同じ設計で、パラメータだけ米国（原典の表1・事後平均, stlouis_dsge.Model の既定値）にした。
  政策はどれも「GDPの1%（年額）を1年間（4四半期）に均等に使う/配る」。財源は国債で、あとから税率がルールどおり上がる。
  開始の期に1年分まとめて発表され、家計・企業は先を読んで動く（完全予見の線形シミュレーション）。
    ① 政府消費: g を4四半期、四半期GDPの1%ずつ増やす
    ② 一律給付: 移転 t を増やす（原典どおり、労働者にも資本家にも1人あたり同じ額）
    ③ 低所得向け給付: 手元資金に余裕がない家計（HtM）だけに配る
  HtM 家計のシェアは米国の推計 Kaplan, Violante and Weidner (2014) の約30%を基準にし、0%（原典の2種類だけ）と
  13%（日本の推計と同じ）でも計算する。
  金融政策は2通り。
    ルール: FRBはモデルのテイラー則どおりに動く
    据え置き: 開始から4四半期（政策の期間）はFF金利を変えない（先読みされた金融政策ショックで金利の変化をゼロに保つ）
  日本版の据え置きは8四半期だが、米国のパラメータでは8四半期の据え置きが「据え置きの長さを1期変えると結果の符号まで
  変わる」点のすぐ近くにあり（9四半期で乗数がマイナスになる）、数字が意味を持たない。Carlstrom, Fuerst and Paustian (2015,
  JME) が示した、金利を一定期間固定するときのニューケインジアンモデルの性質。そこで米国は4四半期を基準にし、日米比較も
  4四半期でそろえる。据え置きの長さを1〜12四半期で変えた結果も図にする。

出力:
  figures/cf_fiscal_us.png          3つの政策×4変数（HtM 30%, ルールと据え置き）
  figures/cf_fiscal_us_cons.png     家計の種類ごとの消費
  figures/cf_fiscal_us_mult.png     累積乗数（HtM 0・13・30%）
  figures/cf_fiscal_us_vs_jp.png    日本版（本格版パラメータ＋日本向けの固定パラメータ, HtM 13%）との比較（据え置きは日米とも4四半期）
  figures/cf_fiscal_us_peg.png      据え置きの長さ（1〜12四半期）と4期目の累積乗数（日米）
  data/cf_fiscal_us.csv             すべての経路（定常状態からの差）
  data/cf_fiscal_us_summary.csv     1・4・8・12期目の効果と累積乗数（日本版の行も付ける）
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'jp'))
import cf_fiscal_jp as J                                       # noqa: E402  （シミュレーションの部品は日本版と共通）
from stlouis_dsge import Model                                 # noqa: E402

HTM = {'HtM 30%（基準, 米国の推計）': 0.30, 'HtM 0%（原典の2種類だけ）': 0.0, 'HtM 13%（日本の推計と同じ）': 0.13}
BASE_HTM = list(HTM)[0]
POL = {'① 政府消費': 'g', '② 一律給付（全家計）': 't', '③ 低所得向け給付（HtM家計だけ）': 'th'}
MON = {'ルール': False, '据え置き': True}
PEG = 4               # 据え置きの期間（四半期）。日本版の既定は8


class peg_length:
    """J.simulate はモジュール変数 J.PEG を使うので、その間だけ据え置きの長さを差し替える"""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.old, J.PEG = J.PEG, self.n

    def __exit__(self, *a):
        J.PEG = self.old


def make_model_us(htm_share):
    m = Model({'htm_share': htm_share}, htm=True)
    m.solve(verbose=False)
    return m


def run(peg=PEG):
    with peg_length(peg):
        return _run()


def _run():
    res = {}
    for hname, h in HTM.items():
        m = make_model_us(h)
        pf = J.PerfectForesight(m)
        for pname, kind in POL.items():
            for mname, peg in MON.items():
                y = J.simulate(m, pf, kind, peg)
                if y is not None:
                    res[(hname, pname, mname)] = J.to_frame(m, y)
    return res


def summary(res, country):
    rows = []
    for (hname, pname, mname), f in res.items():
        for k in [1, 4, 8, 12]:
            r = f.loc[k]
            rows.append({'国': country, 'HtMシェア': hname, '政策': pname, '金融政策': mname, '何期目': k,
                         '実質GDP(%)': r['gdp'], '実質消費(%)': r['c'], '設備投資など(%)': r['i'],
                         'コア物価前年比(%pt)': r['core_yoy'], '政策金利(%pt)': r['ffr'],
                         '政府債務/年間GDP(%pt)': r['debt'], '累積乗数': r['mult']})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')
    plt.rcParams['font.family'] = 'IPAGothic'
    plt.rcParams['axes.unicode_minus'] = False
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)

    res = run()
    with peg_length(PEG):                      # 日本も同じ4四半期据え置きでそろえる
        src_jp, res_jp, cal_jp, th_jp = J.run('mean')   # 日本向けの固定パラメータ（#17）込み
    print('日本版のパラメータ:', src_jp)
    print('日本向けの固定パラメータ:', {k: round(v, 4) for k, v in cal_jp.items()})
    print('一律給付の1年MPC 米国(HtM 30%):', round(J.transfer_mpc(make_model_us(HTM[BASE_HTM])), 3),
          ' 日本:', round(J.transfer_mpc(J.make_model(th_jp, J.HTM[J.BASE_HTM], cal_jp)), 3))
    pd.concat({' | '.join(k): v for k, v in res.items()}, axis=1).to_csv(
        os.path.join(HERE, 'data', 'cf_fiscal_us.csv'), float_format='%.5f')
    summ = pd.concat([summary(res, '米国'), summary(res_jp, '日本')], ignore_index=True)
    summ.to_csv(os.path.join(HERE, 'data', 'cf_fiscal_us_summary.csv'), index=False, float_format='%.3f')
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 300):
        print(summ[(summ['何期目'].isin([1, 4, 8])) & (summ['国'] == '米国')].round(2).to_string(index=False))

    q = np.arange(1, 21)
    C_RULE, C_PEG = '#1f6fb5', '#d62728'
    PROG = dict(color='#2ca02c', alpha=0.08)

    # 図1: 3政策 × 4変数（基準: HtM 30%）
    panels = [('gdp', '実質GDP（定常状態との差, %）'), ('c', '実質消費（%）'),
              ('core_yoy', 'コアPCE前年比（%pt）'), ('ffr', 'FF金利（%pt）')]
    fig, axes = plt.subplots(len(panels), len(POL), figsize=(17, 15), sharey='row')
    for c_i, pname in enumerate(POL):
        for r_i, (v, ttl) in enumerate(panels):
            ax = axes[r_i, c_i]
            for mname, col, ls in [('ルール', C_RULE, '-'), ('据え置き', C_PEG, '--')]:
                f = res[(BASE_HTM, pname, mname)]
                lab = 'FRBがルールどおり利上げ' if mname == 'ルール' else f'FF金利を{PEG}四半期据え置き'
                ax.plot(q, f.loc[q, v], color=col, lw=2.2, ls=ls, label=lab)
            if v == 'gdp':
                k0 = (list(HTM)[1], pname, 'ルール')
                if k0 in res:
                    ax.plot(q, res[k0].loc[q, v], color='#7f7f7f', lw=1.3, ls=':', label='参考: HtM 0%・ルール（原典の家計）')
                ax.plot(q, res[(BASE_HTM, pname, 'ルール')].loc[q, 'spend'], color='#2ca02c', lw=1, ls='-.',
                        label='政府が使う/配る額（GDP比%）')
            ax.axvspan(0.5, J.DUR + 0.5, **PROG, label='政策の期間（1年）')
            ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='best'); ax.set_xticks([1, 4, 8, 12, 16, 20])
            if r_i == 0:
                ax.set_title(pname, fontsize=12)
            if c_i == 0:
                ax.set_ylabel(ttl)
            if r_i == len(panels) - 1:
                ax.set_xlabel('開始からの四半期')
    fig.suptitle('米国：GDPの1%を1年間 政府消費と給付金の効き方（HtM家計 30%, 国債で賄い後で増税）', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_us.png'), dpi=130)

    # 図2: 家計の種類ごとの消費の寄与
    lam = Model().p['lam']
    mu = HTM[BASE_HTM]
    fig, axes = plt.subplots(1, len(POL), figsize=(17, 5.2), sharey=True)
    for ax, pname in zip(axes, POL):
        f = res[(BASE_HTM, pname, 'ルール')]
        ax.plot(q, f.loc[q, 'c_htm'], color='#d95f02', lw=2.2, label=f'手元資金に余裕がない家計（{mu:.0%}）')
        ax.plot(q, f.loc[q, 'c_w'], color='#1b9e77', lw=2.2, label=f'貯金できる労働者（{lam - mu:.0%}）')
        ax.plot(q, f.loc[q, 'c_s'], color='#7570b3', lw=2.2, label=f'資本家（{1 - lam:.0%}）')
        ax.plot(q, f.loc[q, 'c'], color='k', lw=1.4, ls='--', label='消費全体')
        ax.axvspan(0.5, J.DUR + 0.5, **PROG, label='政策の期間（1年）')
        ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3); ax.set_title(pname)
        ax.set_xlabel('開始からの四半期'); ax.legend(fontsize=8, loc='best'); ax.set_xticks([1, 4, 8, 12, 16, 20])
    axes[0].set_ylabel('消費全体の変化への寄与（%）')
    fig.suptitle('米国：だれの消費が動くか（HtM 30%, FRBルール）', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_us_cons.png'), dpi=130)

    # 図3: 累積乗数（HtMシェア別）
    def bars(ax, groups, k):
        xs = np.arange(len(POL) * 2)
        w = 0.8 / len(groups)
        for i, (lab, rr, hname, col) in enumerate(groups):
            vals = [rr[(hname, p_, m_)].loc[k, 'mult'] if (hname, p_, m_) in rr else np.nan
                    for p_ in POL for m_ in MON]
            off = (i - (len(groups) - 1) / 2) * w
            ax.bar(xs + off, vals, w, color=col, edgecolor='k', lw=0.4, label=lab)
            for xx, vv in zip(xs + off, vals):
                if np.isfinite(vv):
                    ax.text(xx, vv + (0.02 if vv >= 0 else -0.06), f'{vv:.2f}', ha='center', fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{p_.split("（")[0]}\n{m_}' for p_ in POL for m_ in MON], fontsize=9)
        ax.axhline(0, color='k', lw=0.8); ax.axhline(1, color='k', lw=0.6, ls=':')
        ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=8.5, loc='upper right')
        ax.set_title(f'{k}四半期目までの累積乗数（ΣGDPの増加 ÷ Σ政府が使った額）')

    hcols = {list(HTM)[1]: '#bdbdbd', list(HTM)[2]: '#6baed6', list(HTM)[0]: '#08306b'}
    groups = [(h, res, h, hcols[h]) for h in [list(HTM)[1], list(HTM)[2], list(HTM)[0]]]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    for ax, k in zip(axes, [4, 8]):
        bars(ax, groups, k)
    axes[0].set_ylabel('乗数（1 = 使った額と同じだけGDPが増える）')
    fig.suptitle('米国：累積乗数をHtM家計のシェアと金融政策で比べる（③はHtM 0%だと配る相手がいないので空欄）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_us_mult.png'), dpi=130)

    # 図4: 日米比較（乗数 + GDP の経路）
    jp_base = J.BASE_HTM
    groups = [('日本（本格版＋日本向け固定パラメータ, HtM 13%）', res_jp, jp_base, '#e6550d'),
              ('米国（HtM 13%, 日本と同じ）', res, list(HTM)[2], '#6baed6'),
              ('米国（HtM 30%, 基準）', res, BASE_HTM, '#08306b')]
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(2, 6)
    for i, k in enumerate([4, 8]):
        ax = fig.add_subplot(gs[0, 3 * i:3 * i + 3])
        bars(ax, groups, k)
        if i == 0:
            ax.set_ylabel('累積乗数')
    for c_i, pname in enumerate(POL):
        ax = fig.add_subplot(gs[1, 2 * c_i:2 * c_i + 2])
        for lab, rr, hname, col, mname, ls in [
                ('日本・ルール', res_jp, jp_base, '#e6550d', 'ルール', '-'),
                ('日本・据え置き', res_jp, jp_base, '#e6550d', '据え置き', '--'),
                ('米国・ルール（HtM 30%）', res, BASE_HTM, '#08306b', 'ルール', '-'),
                ('米国・据え置き（HtM 30%）', res, BASE_HTM, '#08306b', '据え置き', '--')]:
            ax.plot(q, rr[(hname, pname, mname)].loc[q, 'gdp'], color=col, ls=ls, lw=2, label=lab)
        ax.axvspan(0.5, J.DUR + 0.5, **PROG, label='政策の期間（1年）')
        ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='best')
        ax.set_title(f'実質GDP（%）: {pname}'); ax.set_xlabel('開始からの四半期'); ax.set_xticks([1, 4, 8, 12, 16, 20])
    fig.suptitle('日米比較：GDPの1%を1年間使う/配るとき（据え置き = 日米とも政策金利を4四半期動かさない）', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_us_vs_jp.png'), dpi=130)

    # 図5: 据え置きの長さと乗数（日米）
    models = {'米国（HtM 30%）': make_model_us(HTM[BASE_HTM]), '日本（HtM 13%）': J.make_model(th_jp, J.HTM[J.BASE_HTM], cal_jp)}
    pfs = {k: J.PerfectForesight(v) for k, v in models.items()}
    pegs = np.arange(0, 13)
    rows = []
    for peg in pegs:
        for cname, mm in models.items():
            for pname, kind in POL.items():
                with peg_length(int(peg)):
                    f = J.to_frame(mm, J.simulate(mm, pfs[cname], kind, peg > 0))
                rows.append({'国': cname, '政策': pname, '据え置き(四半期)': peg,
                             '4期目の累積乗数': f.loc[4, 'mult'], '8期目の累積乗数': f.loc[8, 'mult'],
                             'コア物価前年比の最大(%pt)': f['core_yoy'].max()})
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(HERE, 'data', 'cf_fiscal_us_peg.csv'), index=False, float_format='%.3f')
    fig, axes = plt.subplots(1, len(POL), figsize=(17, 5.4), sharey=True)
    for ax, pname in zip(axes, POL):
        for cname, col in [('米国（HtM 30%）', '#08306b'), ('日本（HtM 13%）', '#e6550d')]:
            d = sens[(sens['国'] == cname) & (sens['政策'] == pname)]
            ax.plot(d['据え置き(四半期)'], d['4期目の累積乗数'], 'o-', color=col, lw=2, label=cname)
        ax.axvline(PEG, color='#2ca02c', lw=1, ls='--', label=f'この図の基準（{PEG}四半期）')
        ax.axvline(8, color='#7f7f7f', lw=1, ls=':', label='日本版の既定（8四半期）')
        ax.axhline(0, color='k', lw=0.6); ax.axhline(1, color='k', lw=0.5, ls=':'); ax.grid(alpha=0.3)
        ax.set_title(pname); ax.set_xlabel('政策金利を据え置く期間（四半期, 0 = ルールどおり）')
        ax.set_xticks(pegs); ax.legend(fontsize=8, loc='best')
    axes[0].set_ylabel('4四半期目までの累積乗数')
    fig.suptitle('据え置きの長さで乗数はどう変わるか：米国は8〜9四半期で発散して符号が反転する', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(os.path.join(HERE, 'figures', 'cf_fiscal_us_peg.png'), dpi=130)
    print(sens[sens['据え置き(四半期)'].isin([0, 4, 8, 9])].round(2).to_string(index=False))
