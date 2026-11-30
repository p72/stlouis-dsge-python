"""
シナリオ: 消費税を「減税」したら、コアCPI・実質消費・産出ギャップ・政策金利はどうなるか（2027年〜の試算）

使い方:  python jp/cf_taxcut_jp.py [mean|mode]   （既定は mean。事後平均の探し方は hd_jp_est.posterior_theta と同じ）

考え方
  モデルに消費税はない。そこで過去3回の増税（cf_tax_jp.HIKES）の前期・当期に平滑化されたショックを
  「増税の指紋」とみなし、物価への直接効果1%ptあたりに直して3回の平均をとる。減税はその符号を逆にしたもの
  （前期は買い控え、当期は需要の跳ね上がり）と仮定し、2026Q3 の平滑化状態から先を予測する。
    基準経路:     x(t+1) = T x(t)                    （新しいショックなし）
    減税シナリオ: x(t+1) = T x(t) + R η_cut(t+1)     （η_cut = −直接効果 × 指紋）
  物価の直接効果（税率の段差）はモデルの外で機械的に計算し、コアCPI前年比に足す。

前提（すべて仮定。README に明記）
  - 開始は 2027年4月（2027Q2）。価格への転嫁は100%、即時。
  - コアCPI（生鮮食品及びエネルギーを除く総合, 2020年基準ウエイト 8,892）の中の課税品目の割合:
      軽減税率8%の食料品（酒類・外食・生鮮食品を除く）: 約1,660 → 18.7%
      標準税率10%の品目: 約4,930 → 55.4%（家賃・医療・授業料などの非課税 約2,300 を除いた残り）
  - 指紋の大きさは、増税の物価への直接効果（同じウエイトで計算）で割って 1%pt あたりにそろえる。

出力:
  figures/cf_taxcut_jp.png          3シナリオ×4変数（基準経路との差・水準）
  data/cf_taxcut_jp.csv             基準経路とシナリオの経路
  data/cf_taxcut_jp_summary.csv     開始から4・8・12期後の効果
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import estimate_jp as E                                         # noqa: E402
import hd                                                       # noqa: E402
from hd_jp_est import posterior_theta, run_est                  # noqa: E402
from cf_tax_jp import HIKES, DEMAND, REAL10                     # noqa: E402

SH_FOOD, SH_STD = 0.187, 0.554           # コアCPIの中の軽減税率（食料品）・標準税率の品目の割合
START = pd.Timestamp('2027-04-01')       # 減税の開始（2027Q2）
H = 24                                   # 予測の長さ（四半期）

# 過去の増税: (旧標準, 新標準, 旧食料, 新食料)
HIKE_RATES = {'1997-04-01': (3, 5, 3, 5), '2014-04-01': (5, 8, 5, 8), '2019-10-01': (8, 10, 8, 8)}
# 減税シナリオ: (新標準, 新食料, 期間[四半期]。None は恒久)
SCEN = {
    '① 食料品0%（2年間の時限）': (10, 0, 8),
    '② 標準税率10→8%（恒久）': (8, 8, None),
    '③ 全品目5%（恒久）': (5, 5, None),
}
NOW = (10, 8)                           # 現在の標準・軽減税率
SETS = {'需要・投資ショック（基準）': DEMAND, '金融以外の10ショック（上限寄り）': REAL10}


def direct_effect(std0, std1, food0, food1):
    """税率変更がコアCPIの水準を何%動かすか（転嫁100%）"""
    return 100 * (SH_STD * ((1 + std1 / 100) / (1 + std0 / 100) - 1) + SH_FOOD * ((1 + food1 / 100) / (1 + food0 / 100) - 1))


def fingerprint(m, eta, index, shocks):
    """増税の前期・当期の平滑化ショックを、直接効果1%ptあたりにして3回平均したもの。形は (2, ショック数)"""
    cols = [m.sidx[s] for s in shocks]
    fp = []
    for h, r in HIKE_RATES.items():
        t0 = index.get_loc(pd.Timestamp(h))
        fp.append(eta[[t0 - 1, t0]][:, cols] / direct_effect(*r))
    return np.mean(fp, axis=0), cols


def forecast(T, R, x0, h, impulses):
    """x0 から h 期先まで。impulses は {期の番号(1始まり): ショックベクトル}"""
    x = np.zeros((h + 1, T.shape[0])); x[0] = x0
    for k in range(1, h + 1):
        x[k] = T @ x[k - 1] + (R @ impulses[k] if k in impulses else 0)
    return x[1:]


def scenario_impulses(fp, cols, ne, k_start, size, dur):
    """減税（と時限なら戻し増税）のショック。fp は1%ptあたり、size は減税の直接効果（マイナス）"""
    imp = {}
    def add(k0, sz):
        for j, k in enumerate([k0 - 1, k0]):
            e = imp.setdefault(k, np.zeros(ne)); e[cols] += sz * fp[j]
    add(k_start, size)
    if dur:
        add(k_start + dur, -size)
    return imp


def to_frame(m, d, x, dates):
    j = m.idx
    return pd.DataFrame({'core_yoy': x[:, j['core_yoy']] + 2.0, 'gap': x[:, j['gap']],
                         'ffr': x[:, j['ffr']] + d[hd.OBS.index('ffr')],
                         'gdp_g': x[:, j['gdp_obs']], 'cons_g': x[:, j['cons_obs']]}, index=dates)


def direct_yoy(dates, k_start, size, dur):
    """直接効果がコアCPI前年比に出る分（段差の4四半期だけ）"""
    y = np.zeros(len(dates))
    y[k_start - 1:k_start + 3] += size
    if dur:
        y[k_start + dur - 1:k_start + dur + 3] -= size
    return y


def run(which='mean'):
    th, src = posterior_theta(which, return_source=True)
    m, T, R, Z, d, xs, eta, ll, init, contrib = run_est(th)
    idx = E.DATA.index
    dates = pd.date_range(idx[-1] + pd.offsets.QuarterBegin(1, startingMonth=1), periods=H, freq='QS')
    k_start = dates.get_loc(START) + 1                      # 1始まりの期番号
    base = to_frame(m, d, forecast(T, R, xs[-1], H, {}), dates)
    out = {('基準経路', '-'): base}
    for sname, (std1, food1, dur) in SCEN.items():
        size = direct_effect(NOW[0], std1, NOW[1], food1)
        dy = direct_yoy(dates, k_start, size, dur)
        for set_name, shocks in SETS.items():
            fp, cols = fingerprint(m, eta, idx, shocks)
            imp = scenario_impulses(fp, cols, R.shape[1], k_start, size, dur)
            f = to_frame(m, d, forecast(T, R, xs[-1], H, imp), dates)
            f['core_yoy_tax'] = f['core_yoy'] + dy               # 税込みのコアCPI前年比
            out[(sname, set_name)] = f
        out[(sname, set_name)].attrs['size'] = size
    base['core_yoy_tax'] = base['core_yoy']
    return m, src, dates, k_start, out


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'IPAGothic'
    plt.rcParams['axes.unicode_minus'] = False
    which = sys.argv[1] if len(sys.argv) > 1 else 'mean'
    m, src, dates, k_start, out = run(which)
    print('使用パラメータ:', src)
    for s, (a, b, dur) in SCEN.items():
        print(s, 'コアCPI水準への直接効果', round(direct_effect(NOW[0], a, NOW[1], b), 2), '%')
    for h, r in HIKE_RATES.items():
        print('過去の増税', h, '直接効果', round(direct_effect(*r), 2), '%')

    base = out[('基準経路', '-')]
    pd.concat({f'{a}|{b}': v for (a, b), v in out.items()}, axis=1).to_csv(
        os.path.join(HERE, 'data', 'cf_taxcut_jp.csv'), float_format='%.4f')

    rows = []
    for (sname, set_name), f in out.items():
        if sname == '基準経路':
            continue
        dc = (f['cons_g'] - base['cons_g']).cumsum() / 4
        dg = (f['gdp_g'] - base['gdp_g']).cumsum() / 4
        for k in [1, 4, 8, 12]:
            t = k_start - 1 + k - 1
            rows.append({'シナリオ': sname, '指紋': set_name, '開始から何期目': k, '時点': dates[t].strftime('%Y-%m'),
                         'コアCPI前年比・税込み(%pt)': f['core_yoy_tax'].iloc[t] - base['core_yoy'].iloc[t],
                         'コアCPI前年比・税抜き(%pt)': f['core_yoy'].iloc[t] - base['core_yoy'].iloc[t],
                         '実質消費水準(%)': dc.iloc[t], '実質GDP水準(%)': dg.iloc[t],
                         '産出ギャップ(%pt)': f['gap'].iloc[t] - base['gap'].iloc[t],
                         '政策金利(%pt)': f['ffr'].iloc[t] - base['ffr'].iloc[t]})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(HERE, 'data', 'cf_taxcut_jp_summary.csv'), index=False, float_format='%.3f')
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(summ.round(2).to_string(index=False))

    # 図: 行=変数, 列=シナリオ
    panels = [('core_yoy_tax', 'コアCPI前年比（%、税込み）', 'lvl'), ('cons', '実質消費水準：基準経路との差（%）', 'cum'),
              ('gap', '産出ギャップ：基準経路との差（%pt）', 'diff'), ('ffr', '政策金利（%）', 'lvl')]
    C_MAIN, C_UP = '#d95f02', '#d62728'
    fig, axes = plt.subplots(len(panels), len(SCEN), figsize=(17, 15), sharey='row')
    lab = [f"{t.year}Q{(t.month - 1) // 3 + 1}" for t in dates]
    x = np.arange(len(dates))
    for c_i, (sname, (std1, food1, dur)) in enumerate(SCEN.items()):
        for r_i, (v, ttl, kind) in enumerate(panels):
            ax = axes[r_i, c_i]
            if kind == 'lvl':
                ax.plot(x, base[v], color='k', lw=2, label='基準経路（減税なし）')
            for (set_name, col, ls) in [(list(SETS)[0], C_MAIN, '-'), (list(SETS)[1], C_UP, '--')]:
                f = out[(sname, set_name)]
                if kind == 'lvl':
                    y = f[v]
                elif kind == 'cum':
                    y = (f['cons_g'] - base['cons_g']).cumsum() / 4
                else:
                    y = f[v] - base[v]
                ax.plot(x, y, color=col, lw=2, ls=ls, label=f'減税：{set_name}')
            if v == 'core_yoy_tax':
                ax.plot(x, out[(sname, list(SETS)[0])]['core_yoy'], color=C_MAIN, lw=1, ls=':', label='同・税抜き（直接効果なし）')
            ax.axvspan(k_start - 1 - 0.5, (k_start - 1 + dur - 0.5) if dur else len(x) - 0.5, color='#2ca02c', alpha=0.07)
            ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)
            ax.set_xticks(x[::4]); ax.set_xticklabels(lab[::4], fontsize=8)
            if r_i == 0:
                ax.set_title(f'{sname}\n（コアCPI水準への直接効果 {direct_effect(NOW[0], std1, NOW[1], food1):+.2f}%）')
            if c_i == 0:
                ax.set_ylabel(ttl)
    axes[0, 0].legend(fontsize=8, loc='lower left')
    axes[1, 0].legend(fontsize=8, loc='upper left')
    fig.suptitle('消費税減税シナリオ（2027年4月開始, 緑の帯=減税期間）【本格版パラメータ, 2026Q3 からの予測】', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(os.path.join(HERE, 'figures', 'cf_taxcut_jp.png'), dpi=130)
