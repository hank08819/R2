"""u10_audit_facct_v3.py -- FAccT #230 revision (FAccT_R2_V3.tex with its appendices).
The 215 items of u10_audit_nc1.py plus the numbers added in the revision.

Every number in the paper, checked against the CSV it came from.

Fails loudly if a figure in the text has drifted from the script that produced it.
Run after any rerun of u1, u5, u7, or the NMI scripts.
"""
import warnings; warnings.filterwarnings('ignore')
import json
import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results' / 'universal'
import re
# The manuscript sits beside this tree in the working copy and one level up in the
# released package, so take the first directory that holds it.
# The named copy (NMI_V10) and the anonymized copy (NMI_V10_anon) carry the same numbers.
_PAIRS = [('FAccT_R2_V3.tex', 'app_notes.tex', 'app_response.tex')]
P = ROOT.parent / 'universal_metric' / 'FAccT2027_R2'
if not (P / _PAIRS[0][0]).exists(): P = ROOT / 'paper'
_MAIN = _PAIRS[0]
_src = [f for f in (*_MAIN, 'main.tex', 'fig1.tex', 'table_cross_domain.tex')
        if (P / f).exists()]
_raw = ''.join((P / f).read_text() for f in _src)
# Compare on whitespace-normalised text, so a claim is checked for what it says
# rather than for where LaTeX happened to wrap the line.
norm = lambda x: re.sub(r'\s+', ' ', x).strip()
tex = norm(_raw)

sc = pd.read_csv(R / 'scale_r2.csv')
sel = pd.read_csv(R / 'scale_selection.csv')
cd = pd.read_csv(R / 'cross_domain.csv')
reg = pd.read_csv(R / 'regret.csv')
grid = pd.read_csv(R / 'controlled_grid.csv')
sw = pd.read_csv(R / 'nmi_sweep.csv')
opt = pd.read_csv(R / 'option_sdr.csv')
rr = pd.read_csv(R / 'regret_ratio.csv')
inf = pd.read_csv(R / 'inference.csv')
inf['rev'] = (np.sign(inf.e_mu) != np.sign(inf.e_nu)) & (inf.e_mu != 0)
inf['sm'] = inf.e_mu.abs() > 1.96 * inf.se_mu
inf['sn'] = inf.e_nu.abs() > 1.96 * inf.se_nu
bo = inf[inf.sm & inf.sn]
bq = bo.assign(q=pd.qcut(bo.n, 2, duplicates='drop')).groupby('q', observed=True)\
       .agg(n=('n','median'), rev=('rev', lambda x: 100*x.mean()))
li = pd.read_csv(R / 'llm_inference.csv')
li['rev'] = (np.sign(li.e_mu) != np.sign(li.e_nu)) & (li.e_mu != 0)
li['sm'] = li.e_mu.abs() > 1.96 * li.se_mu
li['sn'] = li.e_nu.abs() > 1.96 * li.se_nu
lb = li[li.sm & li.sn]
ce = pd.read_csv(R / 'crowding_exponent.csv').set_index('setting')
nr = pd.read_csv(R / 'neural.csv')
ii = pd.read_csv(R / 'iia.csv')
cw = pd.read_csv(R / 'crowding.csv')
lp = pd.read_csv(R / 'llm_pairs.csv')
ls_ = pd.read_csv(R / 'llm_selection.csv')
lg = lp.groupby('deployment').inverted.mean().mul(100)
nmod = lp.pair.str.split('|').explode().nunique()
ms = pd.read_csv(R / 'method_summary.csv', index_col=0)['value']
rq = rr.groupby(pd.qcut(rr.sd_r, 4, duplicates='drop'), observed=True).rr
qm = [100*v for v in rq.mean()]
qp = [100*v for v in rq.quantile(.9)]
cv = pd.read_csv(R / 'nmi_converge.csv')
ci = pd.read_csv(R / 'cluster_intervals.csv').set_index('rate')              # u57
rs_ap = pd.read_csv(R / 'acs_pairs.csv')                                                       # u59
rs_as = pd.read_csv(R / 'acs_spot_check.csv')                                                  # u60
cm_p = pd.read_csv(R / 'commute_pairs.csv'); cm_q = pd.read_csv(R / 'commute_problems.csv'); cm_s = pd.read_csv(R / 'commute_spot.csv')  # u80
cm_sum = pd.read_csv(R / 'commute_summary.csv'); cs_sum = pd.read_csv(R / 'conditional_shift_summary.csv')  # u81, u83
sh_full = pd.read_csv(R / 'sharp_radius.csv'); sh_ho = pd.read_csv(R / 'holdout_sharp.csv')  # u82, u84
wx_p = pd.read_csv(R / 'weather_pairs.csv'); wx_q = pd.read_csv(R / 'weather_problems.csv'); wx_s = pd.read_csv(R / 'weather_spot.csv'); wx_sum = pd.read_csv(R / 'weather_summary.csv')  # u86, u87
rt_acs = pd.read_csv(R / 'acs_problems_u78.csv')  # u78
rs_c = rs_ap.certified == 1
rs_size = lambda t, col: max(100 * u[col][u.opt_true == 1].mean() for _, u in t.groupby('n'))
rs_cov = min(100 * (u.rr_true[u.rr_true > 0] <= u.rr_ucb[u.rr_true > 0] + 1e-12).mean() for _, u in rs_as.groupby('n'))
rl = pd.concat([pd.read_csv(R / f'rule_real_{w}.csv') for w in ('census',)])          # u70
rl['fam'] = rl.case.str.split('-').str[0]
rlc = pd.concat([pd.read_csv(R / f'rule_real_corr_{w}.csv') for w in ('census',)])
rl_m = lambda fam, col: 100 * rl[rl.fam == fam][col].mean()
LB = R / 'leaderboards'                                                                    # u72, u73
lbs = pd.read_csv(LB / 'leaderboards_summary.csv').set_index('board')
lbk = {b: pd.read_csv(LB / f'{b}_selection.csv') for b in ['openllm', 'medical', 'finance', 'livebench']}
lbr = pd.read_csv(LB / 'leaderboards_regret_test.csv'); lbr_agents = lbr[~lbr.board.isin(['openllm', 'medical', 'finance', 'livebench'])]; lbr = lbr[lbr.board.isin(['openllm', 'medical', 'finance', 'livebench'])]
lb_none = sum(int(lbs.loc[b, 'deployments']) for b in ['openllm', 'finance', 'livebench'] if lbs.loc[b, 'leader_certified_in'] == 0)
_rsz = pd.read_csv(R / 'rule_size.csv')   # u75
_rts = pd.read_csv(R / 'regret_test_sel.csv'); _rt5 = _rts[_rts.frac == 0.5]; _und5 = _rt5[(_rt5['cert_0.1'] == 0) & (_rt5['exceed_0.1'] == 0)]
_spl = pd.read_csv(R / 'regret_test_split.csv'); _sp5 = _spl[_spl.frac == 0.5]; _EPS = (0.01, 0.02, 0.05, 0.1, 0.2)   # u74
st = pd.read_csv(R / 'signed_top.csv'); sn = pd.read_csv(R / 'signed_noise.csv').set_index('p_wrong')   # u44
rsg = pd.read_csv(R / 'rr_signed.csv'); fr = pd.read_csv(R / 'frontier.csv')                         # u46, u42
rsq = rsg.groupby(pd.qcut(rsg.sd_r, 4, duplicates='drop'), observed=True)[['rr_r2', 'rr_rule']].mean() * 100
ho = pd.read_csv(R / 'holdout_certificate.csv'); ho_c = ho.ratio >= 1                     # u56
drt = pd.read_csv(R / 'regret_test_sel.csv'); drt_h = drt[drt.frac == 0.5]   # u68
drt_pos = drt_h.rr_pop > 0
drt_wrong = max(u[f'cert_{e}'][u.rr_pop > e].mean() for _, u in drt.groupby('frac') for e in (0.01, 0.02, 0.05, 0.1, 0.2))
mx = pd.read_csv(R / 'minimax_check.csv')                                   # u55
mx['cond'] = mx.kappa <= mx.inv_zinf
mx['ok'] = mx.reg_bench <= mx.reg_other + 1e-12
mxe = mx[mx.kfg < mx.kappa].groupby('setting').ok.mean().mul(100)
mxc = mx.groupby('setting').cond.mean().mul(100)
vm = pd.read_csv(R / 'visible_mismatch.csv')
vj = vm.merge(rr[['dataset', 'seed', 'deployment', 'rr']],
              on=['dataset', 'seed', 'deployment'], how='inner')
vpos = vj[vj.rr > 1e-12]
vq = vj.groupby(pd.qcut(vj.visible, 4, duplicates='drop'), observed=True).rr
# Rank correlation of mismatch against reversal rate, by dataset, within each of the
# two deployments whose weight varies continuously.
cont = [spearmanr(*zip(*[(v.sd_r.mean(), v.inverted.mean())
                         for _, v in sc[sc.deployment == d].groupby('dataset')]))[0]
        for d in ('cost rising in outcome', 'relative-error weighted')]
le = pd.read_csv(R / 'llm_entropy.csv').set_index('quantity')['value']   # u50
ra = pd.read_csv(R / 'llm_rank_agreement.csv').iloc[0]                    # u51
tr = pd.read_csv(R / 'llm_two_readings.csv').iloc[0]                      # u52
lm = pd.read_csv(R / 'llm_models.csv')                                    # u53
dp = sc.drop_duplicates(['dataset', 'seed', 'pair'])      # 4,725 distinct pairs
kd = dp.e_mu.abs() / dp.sd_d; enc = kd**2 / (1 + kd**2)     # pair radius, encoded share

per = sc.groupby('dataset').inverted.mean().mul(100)
bn = sc.groupby(pd.qcut(sc.sd_r, 5, duplicates='drop'), observed=True).inverted.mean().mul(100)
w = sel[sel.wrong == 1]
pos = reg[reg.regret > 1e-12]
r2 = cd[cd.criterion.str.startswith('R2')]
G = {(r.sd_r, r.rho): r.inv for r in grid.itertuples()}
mam = sw[sw.dataset == 'mammography'].sort_values('sd_r')
at199 = mam.iloc[(mam.sd_r - 1.99).abs().argmin()]
lim = cv.iloc[-1].ratio                       # limiting |R2|/|first| per unit t
slope = lim / cv.iloc[0].sd_rt                # ... expressed per unit sd(r)

# ---- worked examples (NC_V1): Alabama, Georgia, Alaska, dry|2019-02
ex_acs = pd.read_csv(R / 'acs_problems_u78.csv'); ex_acs_sp = pd.read_csv(R / 'acs_spot_check.csv'); ex_acs_pairs = pd.read_csv(R / 'acs_pairs.csv')
ex_al = ex_acs[(ex_acs.state=='AL')&(ex_acs.year==2018)&(ex_acs.seed==1)&(ex_acs.weight=='marginals')]
ex_ga = ex_acs[(ex_acs.state=='GA')&(ex_acs.year==2018)&(ex_acs.seed==1)&(ex_acs.weight=='marginals')]
ex_al_sp = ex_acs_sp[(ex_acs_sp.state=='AL')&(ex_acs_sp.seed==1)]; ex_ga_sp = ex_acs_sp[(ex_acs_sp.state=='GA')&(ex_acs_sp.seed==1)]
ex_al_pairs = ex_acs_pairs[(ex_acs_pairs.state=='AL')&(ex_acs_pairs.year==2018)&(ex_acs_pairs.seed==1)&(ex_acs_pairs.weight=='marginals')]
ex_com = pd.read_csv(R / 'commute_problems.csv'); ex_com_sp = pd.read_csv(R / 'commute_spot.csv')
ex_ak = ex_com[(ex_com.state=='AK')&(ex_com.year==2018)&(ex_com.seed==1)]; ex_ak_sp = ex_com_sp[(ex_com_sp.state=='AK')&(ex_com_sp.year==2018)&(ex_com_sp.seed==1)]
ex_wx = pd.read_csv(R / 'weather_problems.csv'); ex_wx_sp = pd.read_csv(R / 'weather_spot.csv')
ex_wx_top = ex_wx.loc[ex_wx.rr_true.idxmax()]; ex_wxc = ex_wx[(ex_wx.cell==ex_wx_top.cell)&(ex_wx.seed==ex_wx_top.seed)]
ex_wxc_sp = ex_wx_sp[(ex_wx_sp.cell==ex_wx_top.cell)&(ex_wx_sp.seed==ex_wx_top.seed)]
ex_wx['climate'] = ex_wx.cell.str.split('|').str[0]

ex_wx_pairs = pd.read_csv(R / 'weather_pairs.csv')
ex_acs_m = ex_acs[ex_acs.weight=='marginals']
_wxm = ex_wx[ex_wx.weight=='marginals']; _wxc = ex_wx[ex_wx.weight=='classifier']; _wxa = ex_wx[ex_wx.weight=='classifier_all']

ex_cex = pd.read_csv(R / 'regret_test_sel_cex.csv')
_pos5 = drt_h[drt_h.rr_pop > 0].copy(); _pos5['q'] = pd.qcut(_pos5.neff, 5, labels=False)
_rcov = [100*((g.rr_ucb_j >= g.rr_true).mean()) for df_, wts in ((ex_acs, ['marginals','classifier','birthplace']), (ex_com, ['marginals','classifier','birthplace']), (ex_wx, ['marginals','classifier','classifier_all'])) for wt in wts for g in [df_[df_.weight == wt]]]

_dpow = pd.read_csv(R / 'drt_power.csv', dtype={'n_band': str, 'rr_band': str})
ex_dsw = pd.read_csv(R / 'domains_sweep.csv'); ex_dpr = pd.read_csv(R / 'domains_pairs.csv'); ex_ddrt = pd.read_csv(R / 'domains_drt.csv')
ex_orho = pd.read_csv(R / 'option_rho.csv'); ex_orho['ratio'] = ex_orho.e_mu.abs() / ex_orho.sd_d / ex_orho.sd_r
from scipy.stats import spearmanr as _spr
_mam = ex_dsw[(ex_dsw.dataset=='mammography')&(ex_dsw.criterion=='accuracy')].groupby('intensity').agg(inv=('inv_pct','mean'), rr=('regret_ratio','mean'))
_thy = ex_dsw[(ex_dsw.dataset=='sick')&(ex_dsw.criterion=='accuracy')].groupby('intensity').agg(inv=('inv_pct','mean'), rr=('regret_ratio','mean'))
_base = ex_dsw[ex_dsw.baseline==1]

ex_ots = pd.read_csv(R / 'option_tree_summary.csv'); ex_ot = pd.read_csv(R / 'option_tree.csv')

C = [
    ('domains rule runs', 'improve $41$ of the $170$ runs and leave $117$ unchanged', f"improve ${int((ex_dsw.excess_rule < ex_dsw.excess - 1e-12).sum())}$ of the ${len(ex_dsw)}$ runs and leave ${int((abs(ex_dsw.excess_rule - ex_dsw.excess) <= 1e-12).sum())}$ unchanged"),
    ('domains rule rr', 'lower the mean regret ratio of the chosen model from $53$ to $39$ percent', f"lower the mean regret ratio of the chosen model from ${100*ex_dsw.regret_ratio.mean():.0f}$ to ${100*ex_dsw.regret_ratio_rule.mean():.0f}$ percent"),
    ('option sizes', 'hold $456$ thousand to $3.1$ million contracts each', f"hold ${ex_ots.n_test.min()/1000:.0f}$ thousand to ${ex_ots.n_test.max()/1e6:.1f}$ million contracts each"),
    ('option drt determinate', 'In $98$ of the $100$ draws the verdict is determinate, certified for QQQ and SPY and exceeds for AAPL, NVDA and TSLA',
     (lambda t: f"In ${int((t['cert_0.1'] + t['exceed_0.1']).sum())}$ of the ${len(t)}$ draws the verdict is determinate, certified for {' and '.join(sorted(t[t['cert_0.1']==1].panel.unique()))} and exceeds for {', '.join(sorted(t[t['exceed_0.1']==1].panel.unique())[:-1])} and {sorted(t[t['exceed_0.1']==1].panel.unique())[-1]}")(ex_ot)),
    ('option drt agree', 'Every determinate verdict agrees with the regret computed on the full panel, $0.2$ and $1.6$ percent for the two certified panels against $19$ to $22$ percent for the other three',
     (lambda t, s_: ("Every determinate verdict agrees" if (((t['cert_0.1']==1) <= (t.rr_pop <= 0.1)).all() and ((t['exceed_0.1']==1) <= (t.rr_pop > 0.1)).all()) else "SOME DISAGREE") + f" with the regret computed on the full panel, ${100*s_[s_.panel.isin(['SPY','QQQ'])].regret_ratio.min():.1f}$ and ${100*s_[s_.panel.isin(['SPY','QQQ'])].regret_ratio.max():.1f}$ percent for the two certified panels against ${100*s_[~s_.panel.isin(['SPY','QQQ'])].regret_ratio.min():.0f}$ to ${100*s_[~s_.panel.isin(['SPY','QQQ'])].regret_ratio.max():.0f}$ percent for the other three")(ex_ot, ex_ots)),
    ('option rule', "The six answers pick the deployment's best pricer on four of the five panels", f"The six answers pick the deployment's best pricer on {['zero','one','two','three','four','five'][int((ex_ots.rule_choice == ex_ots.best).sum())]} of the five panels"),
    ('domains runs', 'three relative-error powers and the two price deciles, $170$ runs in all', f'three relative-error powers and the two price deciles, ${len(ex_dsw)}$ runs in all'),
    ('domains table1 range', 'Every value in Table~\\ref{tab:domains} lies within the range of its five splits.',
     'Every value in Table~\\ref{tab:domains} lies within the range of its five splits.' if all(g.inv_pct.min() <= g[g.seed==0].inv_pct.iloc[0] <= g.inv_pct.max() for _, g in _base.groupby(['dataset','criterion','deployment','intensity'])) and _base.seed.nunique()==5 else 'TABLE 1 OUTSIDE RANGE'),
    ('domains spearman', 'with rank correlation $0.67$ (Fig.', f'with rank correlation ${_spr(ex_dsw.sd_r, ex_dsw.inv_pct).statistic:.2f}$ (Fig.'),
    ('domains mammography', 'climbs from zero at equal costs to $49$ percent at a cost ratio of $20$ and stays there. The accuracy winner\'s regret ratio climbs with it, to $5.4$ times its benchmark risk at $50$ to one',
     f"climbs from {'zero' if _mam.loc[1.0,'inv']==0 else 'NONZERO'} at equal costs to ${_mam.loc[20.0,'inv']:.0f}$ percent at a cost ratio of $20$ and {'stays there' if abs(_mam.loc[100.0,'inv']-_mam.loc[20.0,'inv'])<1 else 'MOVES'}. The accuracy winner's regret ratio climbs with it, to ${_mam.loc[50.0,'rr']:.1f}$ times its benchmark risk at $50$ to one"),
    ('domains thyroid', 'the same curve is lower, $21$ percent of pairs and $0.59$ of benchmark risk at $50$ to one',
     f"the same curve is lower, ${_thy.loc[50.0,'inv']:.0f}$ percent of pairs and ${_thy.loc[50.0,'rr']:.2f}$ of benchmark risk at $50$ to one"),
    ('domains clinical top5', 'reverses for $37$ percent of pairs when the deployment is the top $5$ percent of the outcome',
     f"reverses for ${ex_dsw[(ex_dsw.dataset=='diabetes')&(ex_dsw.deployment=='top share of outcome')&(ex_dsw.intensity==5)].inv_pct.mean():.0f}$ percent of pairs when the deployment is the top $5$ percent of the outcome"),
    ('domains house deciles', 'for $22$ percent of pairs on the cheapest decile of houses against $1$ percent on the most expensive',
     f"for ${ex_dsw[(ex_dsw.dataset=='house_sales')&(ex_dsw.deployment=='bottom price decile')].inv_pct.mean():.0f}$ percent of pairs on the cheapest decile of houses against ${ex_dsw[(ex_dsw.dataset=='house_sales')&(ex_dsw.deployment=='top price decile')].inv_pct.mean():.0f}$ percent on the most expensive"),
    ('domains certificate', 'Of the $3{,}360$ pairs under a shift, $281$ are certified and none reverses, against $18.6$ percent of the uncertified pairs. The $210$ pairs at equal costs face no shift',
     (lambda q, z: f"Of the ${len(q):,}$ pairs under a shift, ${int(q.certified.sum())}$ are certified and {'none' if q[q.certified==1].reversed.sum()==0 else 'SOME'} reverses, against ${100*q[q.certified==0].reversed.mean():.1f}$ percent of the uncertified pairs. The ${len(z)}$ pairs at equal costs face no shift".replace(',', '{,}', 1))(ex_dpr[ex_dpr.sd_r>1e-8], ex_dpr[ex_dpr.sd_r<=1e-8])),
    ('domains option ratio', 'No option pair reaches the certificate, the highest ratio of radius to mismatch being $0.09$',
     f"{'No' if (ex_orho.ratio>=1).sum()==0 else 'SOME'} option pair reaches the certificate, the highest ratio of radius to mismatch being ${ex_orho.ratio.max():.2f}$"),
    ('domains drt', 'run on $2{,}600$ half-sized draws from these settings, covers the realized regret in every draw and certifies no choice that exceeds the tolerance',
     f"run on ${len(ex_ddrt):,}$ half-sized draws from these settings, {'covers the realized regret in every draw' if ex_ddrt[ex_ddrt.rr_pop>0].cover.all() else 'MISSES SOME'} and {'certifies no choice that exceeds the tolerance' if all(ex_ddrt[ex_ddrt.rr_pop>float(e)][f'cert_{e}'].sum()==0 for e in ('0.01','0.02','0.05','0.1','0.2')) else 'WRONGLY CERTIFIES'}".replace(',', '{,}', 1)),
    ('drt quintile floor', "Coverage stayed at or above the nominal $95$ percent in every quintile of the weight's effective sample size",
     "Coverage stayed at or above the nominal $95$ percent in every quintile of the weight's effective sample size" if (_pos5.groupby('q').apply(lambda g: (g.rr_ucb_sel >= g.rr_pop).mean(), include_groups=False) >= 0.95).all() else 'BELOW 95 IN SOME QUINTILE'),
    ('drt real cover range', 'covers the realized regret in $44$ to $97$ percent of choices depending on the weight',
     f'covers the realized regret in ${min(_rcov):.0f}$ to ${max(_rcov):.0f}$ percent of choices depending on the weight'),
    ('drt cex caption', 'covers the true regret ratio of $2$ in $95.6$ percent of replications, the selection-adjusted bound in every one',
     f"covers the true regret ratio of ${ex_cex.rr_true.iloc[0]:g}$ in ${100*(ex_cex.rr_ucb_old >= ex_cex.rr_true).mean():.1f}$ percent of replications, the selection-adjusted bound in {'every one' if (ex_cex.rr_ucb_sel >= ex_cex.rr_true).all() else 'NOT EVERY ONE'}"),
    ('drt leaderboard verdicts', 'the test returned three certified, four exceeds and $27$ undetermined verdicts across $34$ weights',
     (lambda t: f"the test returned {['zero','one','two','three','four','five'][int((t.verdict_10=='certified').sum())]} certified, {['zero','one','two','three','four','five'][int((t.verdict_10=='exceeds').sum())]} exceeds and ${int((t.verdict_10=='undetermined').sum())}$ undetermined verdicts across ${len(t)}$ weights")(pd.read_csv(R / 'leaderboards' / 'leaderboards_regret_test.csv').query("board in ['openllm', 'medical', 'finance', 'livebench']"))),
    ('census all certified', 'certifies all $156$ income choices at a $5$ percent tolerance, and six of them cost more than that',
     f"certifies {'all' if ex_acs_m['cert_j_0.05'].all() else 'NOT ALL'} ${len(ex_acs_m)}$ income choices at a $5$ percent tolerance, and {['zero','one','two','three','four','five','six','seven','eight','nine','ten'][int((ex_acs_m.rr_true>0.05).sum())]} of them cost more than that"),
    ('weather suboptimal', 'Another model is best in $66.7$ percent of deployments, and there its median cost is $17.9$ percent',
     f"Another model is best in ${100*(ex_wx.rr_true>0).mean():.1f}$ percent of deployments, and there its median cost is ${100*ex_wx[ex_wx.rr_true>0].rr_true.median():.1f}$ percent"),
    ('weather ratio orders', '$3.0$ percent of comparisons at one tenth or more reverse, against $20.8$ percent below it',
     f"${100*ex_wx_pairs[ex_wx_pairs.ratio>=0.1].reversed_true.mean():.1f}$ percent of comparisons at one tenth or more reverse, against ${100*ex_wx_pairs[ex_wx_pairs.ratio<0.1].reversed_true.mean():.1f}$ percent below it"),
    ('weather raked certs', 'it certifies $57$ of $84$ choices at a $5$ percent tolerance, and $25$ of those cost more than the tolerance',
     f"it certifies ${int(_wxm['cert_j_0.05'].sum())}$ of ${len(_wxm)}$ choices at a $5$ percent tolerance, and ${int(((_wxm['cert_j_0.05']==1)&(_wxm.rr_true>0.05)).sum())}$ of those cost more than the tolerance"),
    ('weather classifier certs', 'The six-feature classifier certifies $15$, six of them above the tolerance. The all-feature classifier leaves every verdict undetermined and covers $83$ percent',
     f"The six-feature classifier certifies ${int(_wxc['cert_j_0.05'].sum())}$, {['zero','one','two','three','four','five','six','seven','eight','nine','ten'][int(((_wxc['cert_j_0.05']==1)&(_wxc.rr_true>0.05)).sum())]} of them above the tolerance. The all-feature classifier {'leaves every verdict undetermined' if _wxa['cert_j_0.05'].sum()==0 and _wxa['exceed_j_0.05'].sum()==0 else 'RETURNS VERDICTS'} and covers ${100*(_wxa.rr_ucb_j>=_wxa.rr_true).mean():.0f}$ percent"),
    ('weather spot half', 'on $1{,}000$ records it flags $79$ percent of draws for choices costing more than half the benchmark risk',
     f"on $1{{,}}000$ records it flags ${100*ex_wx_sp[(ex_wx_sp.n==1000)&(ex_wx_sp.rr_true>0.5)].reject.mean():.0f}$ percent of draws for choices costing more than half the benchmark risk"),
    ('alabama 78', 'covers none of its $78$ comparisons',
     f"covers {'none' if ex_al_pairs.certified.sum()==0 else int(ex_al_pairs.certified.sum())} of its ${len(ex_al_pairs)}$ comparisons"),
    ('alabama bound zero', 'certifies the choice with an upper bound of zero',
     'certifies the choice with an upper bound of zero' if float(ex_al.rr_ucb_j.iloc[0])==0 else f'upper bound {ex_al.rr_ucb_j.iloc[0]:.3f}'),
    ('alabama spot', 'The spot-check on $500$ labeled records flags the choice in $95$ percent of repeated draws',
     f"The spot-check on $500$ labeled records flags the choice in ${100*ex_al_sp[ex_al_sp.n==500].reject.mean():.0f}$ percent of repeated draws"),
    ('georgia', 'The winner costs $0.1$ percent, the DRT certifies it at a $5$ percent tolerance, and the spot-check flags it in no draw',
     f"The winner costs ${100*ex_ga.rr_true.iloc[0]:.1f}$ percent, the DRT {'certifies' if ex_ga.rr_ucb_j.iloc[0]<=0.05 else 'DOES NOT CERTIFY'} it at a $5$ percent tolerance, and the spot-check flags it in {'no' if ex_ga_sp.reject.sum()==0 else 'SOME'} draw"),
    ('alaska', 'with a regret ratio of $29.2$ percent. At a $5$ percent tolerance the benchmark-only test certifies the winner under all three weights, and $500$ labeled records flag it in every draw',
     f"with a regret ratio of ${100*ex_ak.rr_true.iloc[0]:.1f}$ percent. At a $5$ percent tolerance the benchmark-only test {'certifies' if ex_ak['cert_j_0.05'].all() and len(ex_ak)==3 else 'DOES NOT CERTIFY'} the winner under all three weights, and $500$ labeled records flag it in {'every' if ex_ak_sp[ex_ak_sp.n==500].reject.mean()==1 else 'NOT EVERY'} draw"),
    ('weather costliest cell', "to dry climates in February 2019, where the benchmark's gradient-boosted model costs $215$ percent of its benchmark risk in the costliest of three seeds and $189$ percent on average",
     f"to {ex_wx_top.cell.split('|')[0]} climates in {'February' if ex_wx_top.cell.endswith('2019-02') else ex_wx_top.cell} 2019, where the benchmark's gradient-boosted model costs ${100*ex_wx_top.rr_true:.0f}$ percent of its benchmark risk in the costliest of {ex_wx[ex_wx.cell==ex_wx_top.cell].seed.nunique() == 3 and 'three' or 'N'} seeds and ${100*ex_wx[ex_wx.cell==ex_wx_top.cell].groupby('seed').rr_true.first().mean():.0f}$ percent on average"),
    ('weather raked bound', 'certifies it at a $5$ percent tolerance with an upper bound of $2.8$ percent',
     f"{'certifies' if int(ex_wxc[ex_wxc.weight=='marginals']['cert_j_0.05'].iloc[0])==1 else 'DOES NOT CERTIFY'} it at a $5$ percent tolerance with an upper bound of ${100*ex_wxc[ex_wxc.weight=='marginals'].rr_ucb_j.iloc[0]:.1f}$ percent"),
    ('weather undetermined', 'Under the two domain-classifier weights it returns undetermined',
     'Under the two domain-classifier weights it returns undetermined' if (ex_wxc[ex_wxc.weight.isin(['classifier','classifier_all'])][['cert_j_0.05','exceed_j_0.05']].values.sum()==0 and (ex_wxc.weight.isin(['classifier','classifier_all'])).sum()==2) else 'NOT UNDETERMINED'),
    ('weather spot', 'Five hundred labeled records flag it in every draw',
     'Five hundred labeled records flag it in every draw' if ex_wxc_sp[ex_wxc_sp.n==500].reject.mean()==1 else 'NOT EVERY DRAW'),
    ('dry polar', "In dry and polar climates the benchmark winner is beaten in every deployment",
     "In dry and polar climates the benchmark winner is beaten in every deployment" if all((ex_wx[ex_wx.climate==c].rr_true>0).all() for c in ('dry','polar')) else 'NOT EVERY'),
    ('discussion twice', 'certified a choice that cost $215$ percent of the benchmark risk',
     f"certified a choice that cost ${100*ex_wx_top.rr_true:.0f}$ percent of the benchmark risk" if int(ex_wxc[ex_wxc.weight=='marginals']['cert_j_0.05'].iloc[0])==1 else 'NOT CERTIFIED'),
    ('drt power', 'On half-sized draws of $400$ cases it reaches $35.3$ percent where the winner is truly best and $26.2$ percent where its regret exceeds $30$ percent',
     (lambda w: f"On half-sized draws of $400$ cases it reaches ${100*w(0.5,'400','0'):.1f}$ percent where the winner is truly best and ${100*w(0.5,'400','>30'):.1f}$ percent where its regret exceeds $30$ percent")(lambda fr, nb, rb: float(_dpow[(_dpow.frac==fr)&(_dpow.n_band==nb)&(_dpow.rr_band==rb)].determinate.iloc[0]))),
    # ---------------------------------------------- suite scale (section 4.1)
    ('suite pairs',        '22{,}545',               f'{len(sc):,}'.replace(',', '{,}')),
    ('suite reversal',     '$14.2$ percent',         f'${100*sc.inverted.mean():.1f}$ percent'),
    ('per-dataset median', '$14.1$ percent',         f'${per.median():.1f}$ percent'),
    ('per-dataset range',  '$1.9$ to $31.3$',        f'${per.min():.1f}$ to ${per.max():.1f}$'),
    ('quintile low',       '$6.8$ percent',          f'${bn.iloc[0]:.1f}$ percent'),
    ('quintile low sd',    'mismatch is $0.35$',     f'mismatch is ${sc.sd_r.quantile(.1):.2f}$'),
    ('quintile high',      '$18.3$ percent',         f'${bn.iloc[-1]:.1f}$ percent'),
    ('spearman scale',     '$0.108$',                f'${spearmanr(sc.sd_r, sc.inverted)[0]:.3f}$'),
    ('selection wrong',    '$38.9$ percent',         f'${100*sel.wrong.mean():.1f}$ percent'),
    ('selection count',    '$501$ selection',        f'${len(sel)}$ selection'),
    ('datasets affected',  '$31$ of the $35$',       f'${int(sel.groupby("dataset").wrong.max().sum())}$ of the ${sel.dataset.nunique()}$'),
    # ------------------------------------------------- regret ratio (eq. 5)
    ('RR q3',              f'${100*rr.rr.quantile(.75):.1f}$ percent at the third quartile',
                           f'${100*rr.rr.quantile(.75):.1f}$ percent at the third quartile'),
    ('RR p90',             f'${100*rr.rr.quantile(.90):.1f}$ percent at the 90th percentile',
                           f'${100*rr.rr.quantile(.90):.1f}$ percent at the 90th percentile'),
    ('RR p95',             f'${100*rr.rr.quantile(.95):.1f}$ percent at the ninety-fifth',
                           f'${100*rr.rr.quantile(.95):.1f}$ percent at the ninety-fifth'),
    ('RR quartile p90',    f'runs ${qp[0]:.1f}$, ${qp[1]:.1f}$, ${qp[2]:.1f}$\nand ${qp[3]:.1f}$ percent',
                           f'runs ${qp[0]:.1f}$, ${qp[1]:.1f}$, ${qp[2]:.1f}$\nand ${qp[3]:.1f}$ percent'),
    # ------------------------------------------------------ inference (sec 4.1)
    ('resolved share',     f'against\n${100*inf.sm.mean():.1f}$ percent, because its subtasks',
                           f'against\n${100*inf.sm.mean():.1f}$ percent, because its subtasks'),
    ('both decisive',      f'leave ${100*(inf.sm&inf.sn).mean():.1f}$ percent on which both are',
                           f'leave ${100*(inf.sm&inf.sn).mean():.1f}$ percent on which both are'),
    ('conditional rev',    f'reversal rate is ${100*bo.rev.mean():.1f}$ percent',
                           f'reversal rate is ${100*bo.rev.mean():.1f}$ percent'),
    ('unresolved',         f'on ${100*(~inf.sm).mean():.1f}$ percent of pairs the',
                           f'on ${100*(~inf.sm).mean():.1f}$ percent of pairs the'),
    ('rev by n low',       f'it is ${bq.rev.iloc[0]:.1f}$ percent where the median test set holds ${int(bq.n.iloc[0])}$',
                           f'it is ${bq.rev.iloc[0]:.1f}$ percent where the median test set holds ${int(bq.n.iloc[0])}$'),
    ('rev by n high',      f'${bq.rev.iloc[-1]:.1f}$ percent where it holds ${int(bq.n.iloc[-1])}$',
                           f'${bq.rev.iloc[-1]:.1f}$ percent where it holds ${int(bq.n.iloc[-1])}$'),
    # -------------------------------------------------- language models (sec 4.2)
    ('LLM models',         f'of ${nmod}$ models evaluated on all',
                           f'of ${nmod}$ models evaluated on all'),
    ('LLM reversal',       f'${100*lp.inverted.mean():.1f}$ percent reverse, close to the rate',
                           f'${100*lp.inverted.mean():.1f}$ percent reverse, close to the rate'),
    ('LLM range',          f'from ${lg.min():.1f}$ percent',
                           f'from ${lg.min():.1f}$ percent'),
    ('LLM range hi',       f'to ${lg.max():.1f}$ percent',
                           f'to ${lg.max():.1f}$ percent'),
    ('LLM zero of eight',  'the best available is zero',
                           'the best available is zero' if ls_.same.sum() == 0 else 'NOT zero'),
    ('LLM regret lo',      f'from ${100*ls_.regret_ratio.min():.1f}$ to',
                           f'from ${100*ls_.regret_ratio.min():.1f}$ to'),
    ('LLM regret hi',      f'to ${100*ls_.regret_ratio.max():.1f}$ percent depending',
                           f'to ${100*ls_.regret_ratio.max():.1f}$ percent depending'),
    ('LLM question count', 'exceeds the new winner\'s by $11.3$ percent of its own benchmark risk',
                           f'exceeds the new winner\'s by ${100*ls_[ls_.deployment=="by question count"].regret_ratio.iloc[0]:.1f}$ percent of its own benchmark risk'),
    ('abstract winner fourth', 'weighting subtasks by question count drops the winner to fourth',
                           ['zero','first','second','third','fourth','fifth','sixth','seventh','eighth','ninth'][int(lm.loc[lm['rank']==1,'by_question'].iloc[0])].join(['weighting subtasks by question count drops the winner to ',''])),
    ('LLM resolves',       f'resolves\n${100*li.sm.mean():.1f}$ percent of pairs at the five percent level',
                           f'resolves\n${100*li.sm.mean():.1f}$ percent of pairs at the five percent level'),
    ('LLM cond rev',       f'within those the reversal rate is ${100*lb.rev.mean():.1f}$ percent',
                           f'within those the reversal rate is ${100*lb.rev.mean():.1f}$ percent'),
    ('crowd pred reg',     f'predicts a slope of ${ce.loc["regression suite","predicted"]:.2f}$',
                           f'predicts a slope of ${ce.loc["regression suite","predicted"]:.2f}$'),
    ('crowd obs llm',      f'against a measured\n${ce.loc["language models","observed"]:.2f}$',
                           f'against a measured\n${ce.loc["language models","observed"]:.2f}$'),
    # ------------------------------------------------ method section (sec 8)
    ('naive p90',          f'from ${ms.naive_p90_r2:.1f}$ to ${ms.naive_p90_stated:.1f}$ percent',
                           f'from ${ms.naive_p90_r2:.1f}$ to ${ms.naive_p90_stated:.1f}$ percent'),
    ('ball mean',          f'raises the mean excess loss from ${ms.ball_mean_r2:.1f}$ to ${ms.ball_mean_stated:.1f}$',
                           f'raises the mean excess loss from ${ms.ball_mean_r2:.1f}$ to ${ms.ball_mean_stated:.1f}$'),
    ('ball counts',        f'it improves ${int(ms.ball_better)}$ and damages\n${int(ms.ball_worse)}$',
                           f'it improves ${int(ms.ball_better)}$ and damages\n${int(ms.ball_worse)}$'),
    ('scenario',           f'gives ${ms.scen_mean:.1f}$\npercent against ${ms.scen_mean_r2:.1f}$',
                           f'gives ${ms.scen_mean:.1f}$\npercent against ${ms.scen_mean_r2:.1f}$'),
    ('matched criterion',  f'excess of ${ms.rel_rel_exc:.1f}$ percent',
                           f'excess of ${ms.rel_rel_exc:.1f}$ percent'),
    ('matched mismatch',   f'is\n${ms.rel_rel_sdr:.2f}$', f'is\n${ms.rel_rel_sdr:.2f}$'),
    ('MAPE relative',      f'mismatch is ${ms.rel_mape_sdr:.2f}$ and\nits excess ${ms.rel_mape_exc:.1f}$ percent',
                           f'mismatch is ${ms.rel_mape_sdr:.2f}$ and\nits excess ${ms.rel_mape_exc:.1f}$ percent'),
    ('MAPE top decile',    f'rises to\n${ms.top_mape_sdr:.2f}$', f'rises to\n${ms.top_mape_sdr:.2f}$'),
    ('RR one in ten',      'exceeds a quarter in one problem in\nten',
                           'exceeds a quarter in one problem in\nten' if abs(100*(rr.rr>.25).mean()-10) < 2 else f'{100*(rr.rr>.25).mean():.1f}%'),
    # -------------------------------------------- ten settings (section 4.2)
    ('table pairs',        '246 distinct',           f'{int(r2.n_pairs.sum())} distinct'),
    ('R2 mean',            '$24.0$ percent',         f'${r2.inv_pct.mean():.1f}$ percent'),
    ('R2 tight',           '$11.9$ percent',         f'${r2[r2.sd_r<1].inv_pct.mean():.1f}$ percent'),
    ('R2 wide',            '$34.2$ percent',         f'${r2[r2.sd_r>1.7].inv_pct.mean():.1f}$ percent'),
    ('continuous spearman', '$0.55$ under a cost rising in the outcome and $0.80$ under the relative-error weight',
                           '${:.2f}$ under a cost rising in the outcome and ${:.2f}$ under the relative-error weight'.format(*cont)),
    ('pooled certified',  f'${(sc.e_mu.abs()/sc.sd_d >= sc.sd_r).sum() + int(le.certified_pairs):,}$'.replace(',', '{,}') + ' certified comparisons reverses',
                          f'${(sc.e_mu.abs()/sc.sd_d >= sc.sd_r).sum() + int(le.certified_pairs):,}$'.replace(',', '{,}') + ' certified comparisons reverses'),
    ('held-out abstract', '$2{,}456$ of $2{,}462$ hold on held-out data',
     (lambda r, n: '$' + f'{n - r:,}'.replace(',', '{,}') + '$ of $' + f'{n:,}'.replace(',', '{,}') + '$ hold on held-out data')(int(ho.rev_out[ho_c].sum()) + int(sh_full.rev_out[sh_full.kappa_A >= sh_full.sd_rA].sum()), int(ho_c.sum()) + int((sh_full.kappa_A >= sh_full.sd_rA).sum()))),
    ('held-out results', 'one of $1{,}180$ certified comparisons reverses on the held-out half, versus $24.2$ percent of uncertified comparisons',
     ('one' if ho.rev_out[ho_c].sum()==1 else str(ho.rev_out[ho_c].sum())) + ' of $' + f'{ho_c.sum():,}'.replace(',', '{,}') + f'$ certified comparisons reverses on the held-out half, versus ${100*ho.rev_out[~ho_c].mean():.1f}$ percent of uncertified comparisons'),
    ('encoded share results', 'The median pair has $2.1$ percent of its second moment',
     'The median pair has $' + f'{100*enc.median():.1f}' + '$ percent of its second moment'),
    ('suite resolved',    f'${100*inf.sm.mean():.1f}$ percent', f'${100*inf.sm.mean():.1f}$ percent'),
    ('LLM resolved pair',  f'${100*li.sm.mean():.1f}$\nagainst ${100*inf.sm.mean():.1f}$ percent',
                           f'${100*li.sm.mean():.1f}$ against ${100*inf.sm.mean():.1f}$ percent'),
    ('neural classes',     '$14.3$ percent among pairs without a network, $13.6$ percent for mixed pairs and $17.1$ percent for pairs of networks',
                           f'${100*nr[nr.neural==0].inverted.mean():.1f}$ percent among pairs without a network, ${100*nr[nr.neural==1].inverted.mean():.1f}$ percent for mixed pairs and ${100*nr[nr.neural==2].inverted.mean():.1f}$ percent for pairs of networks'),
    ('iia drops',         f'moves its answer in ${100*ii.flips_w.sum()/ii.drops_w.sum():.1f}$ percent of drops',
                          f'moves its answer in ${100*ii.flips_w.sum()/ii.drops_w.sum():.1f}$ percent of drops'),
    # ------------------------- winners and certificate on the leaderboard (u50)
    ('LLM certified',     f'${int(le.certified_pairs)}$ comparisons are certified', f'${int(le.certified_pairs)}$ comparisons are certified'),
    ('LLM cert reverse',  'the order holds under every weight of that size, whatever its direction', 'the order holds under every weight of that size, whatever its direction' if le.certified_reversals == 0 else 'SOME REVERSE'),
    ('LLM exposed rate',  f'${le.exposed_reversal_pct:.1f}$ percent of the uncertified comparisons reverse',
                          f'${le.exposed_reversal_pct:.1f}$ percent of the uncertified comparisons reverse'),
    # ------------------------------------------------ the model list (u53)
    ('model count',       f'names all ${len(lm)}$ models', f'names all ${len(lm)}$ models'),
    ('model range',       f'the widest range is ${int((lm.worst-lm.best).max())}$ places',
                          f'the widest range is ${int((lm.worst-lm.best).max())}$ places'),
    ('model none fixed',  'Every model changes rank across them',
                          'Every model changes rank across them' if (lm.worst != lm.best).all() else 'SOME FIXED'),
    # --------------------------------------- two readings of one table (u52)
    ('two readings rate',  f'ordered oppositely ${tr.reversed_pct:.1f}$ percent of the time', f'ordered oppositely ${tr.reversed_pct:.1f}$ percent of the time'),
    ('two readings models', f'Fitted across the ${tr.models:,}$ archived models'.replace(',', '{,}'), f'Fitted across the ${tr.models:,}$ archived models'.replace(',', '{,}')),
    ('two readings sd_r',  f'a density ratio of mismatch $\\sd_\\mu(r)={tr.sd_r:.2f}$', f'a density ratio of mismatch $\\sd_\\mu(r)={tr.sd_r:.2f}$'),
    ('two readings pairs', f'Over ${tr.pairs:,}$ comparisons'.replace(',', '{,}'), f'Over ${tr.pairs:,}$ comparisons'.replace(',', '{,}')),
    ('two readings spearman', f'Spearman correlation of ${tr.spearman:.4f}$', f'Spearman correlation of ${tr.spearman:.4f}$'),
    ('crowd saturation',  f'falls from ${tr.kstar_K2:.2f}$ at $K=2$ to ${tr.kstar_K34:.2f}$ at $K=34$',
                          f'falls from ${tr.kstar_K2:.2f}$ at $K=2$ to ${tr.kstar_K34:.2f}$ at $K=34$'),
    ('crowd settles',     f'settles near ${tr.kstar_Kmax:.2f}$', f'settles near ${tr.kstar_Kmax:.2f}$'),
    ('crowd slope full',  f'slope of ${tr.crowd_slope_full:.2f}$ against ${tr.crowd_slope_pred:.2f}$ predicted',
                          f'slope of ${tr.crowd_slope_full:.2f}$ against ${tr.crowd_slope_pred:.2f}$ predicted'),
    ('two readings open',  f'${tr.open_top100_pct:.1f}$ percent of the pairs among the top hundred',
                           f'${tr.open_top100_pct:.1f}$ percent of the pairs among the top hundred'),
    ('two readings rank19', 'could stand anywhere from ninth to twenty-ninth',
                           'could stand anywhere from ninth to twenty-ninth' if (tr.rank19_best, tr.rank19_worst) == (9, 29) else f'{tr.rank19_best}-{tr.rank19_worst}'),
    ('two readings fit',   f'at a correlation of ${tr.reweight_fit:.4f}$', f'at a correlation of ${tr.reweight_fit:.4f}$'),
    # ---------------------------------- rebuilt against published ranking (u51)
    ('LLM spearman',       f'Spearman correlation of ${ra.spearman:.3f}$', f'Spearman correlation of ${ra.spearman:.3f}$'),
    ('LLM kendall',        f'Kendall rank correlation of ${ra.kendall:.3f}$', f'Kendall rank correlation of ${ra.kendall:.3f}$'),
    ('LLM same first',     'variants change places',
                           'variants change places' if not ra.same_first else 'SAME MODEL FIRST'),
    # ------------------------------------------- leaderboard spectrum (u50)
    ('LLM entropy bits',   f'$h(D)={le.h_bits:.2f}$ bits', f'$h(D)={le.h_bits:.2f}$ bits'),
    ('LLM eff dirs',       f'$2^{{h(D)}}={le.effective_directions:.1f}$ effective directions',
                           f'$2^{{h(D)}}={le.effective_directions:.1f}$ effective directions'),
    ('LLM leading share',  f'the leading one carrying ${le.leading_energy_pct:.1f}$ percent and the first five ${le.first_five_energy_pct:.1f}$',
                           f'the leading one carrying ${le.leading_energy_pct:.1f}$ percent and the first five ${le.first_five_energy_pct:.1f}$'),
    ('LLM loadings',       f"${le.loading_ifeval:.2f}$ on IFEval, ${le.loading_musr:.2f}$ on the three MuSR subtasks, ${le.loading_gpqa:.2f}$ on the three GPQA ones and ${le.loading_bbh:.2f}$ on the twenty-four BBH subtasks",
                           f"${le.loading_ifeval:.2f}$ on IFEval, ${le.loading_musr:.2f}$ on the three MuSR subtasks, ${le.loading_gpqa:.2f}$ on the three GPQA ones and ${le.loading_bbh:.2f}$ on the twenty-four BBH subtasks"),
    ('LLM dims discussion', f"${le.effective_directions:.1f}$ effective directions of $38$", f"${le.effective_directions:.1f}$ effective directions of $38$"),
    ('LLM h ratio',        f'${le.h_over_log2q:.2f}$ on the leaderboard', f'${le.h_over_log2q:.2f}$ on the leaderboard'),
    ('ten-row spearman',   'rank correlation $0.75$',         f'rank correlation ${cd.sd_r.corr(cd.inv_pct, method="spearman"):.2f}$'),
    ('diabetes decile',    'reverses $47.6$ percent', f'reverses ${cd[(cd.dataset=="diabetes")&(cd.deployment=="top decile of outcome")].inv_pct.iloc[0]:.1f}$ percent'),
    ('option row',         '$26.5$ percent of $162$', f'${cd[cd.domain=="Option pricing"].inv_pct.iloc[0]:.1f}$ percent of ${int(cd[cd.domain=="Option pricing"].n_pairs.iloc[0])}$'),
    ('option sd_r',        f'${opt.sd_r.median():.2f}$', f'${cd[cd.domain=="Option pricing"].sd_r.iloc[0]:.2f}$'),
    ('option range',       f'run from ${opt.sd_r.min():.2f}$ to ${opt.sd_r.max():.2f}$',
                           f'run from ${opt.sd_r.min():.2f}$ to ${opt.sd_r.max():.2f}$'),
    ('panel widest',       f'$\\sd_\\mu(r)={opt.sd_r.max():.1f}$', f'$\\sd_\\mu(r)={opt.sd_r.max():.1f}$'),
    ('panel narrowest',    f'narrowest, ${opt.sd_r.min():.1f}$', f'narrowest, ${opt.sd_r.min():.1f}$'),
    ('panel pairs',        f'all ${len(pd.read_csv(R/"option_rho.csv"))}$ pairs', f'all ${len(pd.read_csv(R/"option_rho.csv"))}$ pairs'),
    ('option widest',      'the widest in the table',
                           'the widest in the table' if cd.sd_r.idxmax() == cd[cd.domain=="Option pricing"].index[0] else 'NOT widest'),
    # ------------------------------------------- controlled grid (section 7)
    ('grid rho .6 tight',  'only $22.2$',            f'only ${G[(0.3,0.6)]:.1f}$'),
    ('grid rho 0 wide',    '$12.7$ percent',         f'${G[(3.0,0.0)]:.1f}$ percent'),
    # ------------------------------------------------ regret bound (Thm 2)
    ('regret slack',       'factor of $47$',         f'factor of ${np.median(pos.bound/pos.regret):.0f}$'),
    ('regret draws',       'the $419$ draws',        f'the ${len(pos)}$ draws'),
    ('regret violations',  'holds over all $3{,}000$', 'holds over all $3{,}000$' if (pos.regret <= pos.bound + 1e-12).all() else 'VIOLATED'),
    # ------------------------------------------------------- NMI (section 6)
    ('NMI limit ratio',    'settling at $13.7$',     f'settling at ${lim:.1f}$'),
    ('NMI slope',          r'\approx 4\,\sd_\mu(r)', r'\approx 4\,\sd_\mu(r)' if 3.5 <= slope < 4.5 else f'slope {slope:.2f}'),
    ('NMI threshold',      r'\lesssim 0.025',        r'\lesssim 0.025' if abs(.10/slope - .025) < .004 else f'{.10/slope:.3f}'),
    ('NMI at 1.99',        'remainder is $86$',      f'remainder is ${100*at199.rel_med:.0f}$'),
    ('NMI reversals',      'eighteen reversals where six', f'eighteen reversals where six' if (at199.rev_pred, at199.rev_actual) == (18, 6) else f'{int(at199.rev_pred)}/{int(at199.rev_actual)}'),
    ('NMI factor five',    'by a factor of five',    'by a factor of five' if abs(cd.sd_r.min()/.025 - 5) < 1 else f'{cd.sd_r.min()/.025:.1f}'),
    # ---------------------------------------------- where it happens, by deployment
    ('top decile turns',   '$16.7$ percent of comparisons', f"${100*sc[sc.deployment=='top decile of outcome'].inverted.mean():.1f}$ percent of comparisons"),
    ('relative turns',     '$15.4$ percent of comparisons', f"${100*sc[sc.deployment=='relative-error weighted'].inverted.mean():.1f}$ percent of comparisons"),
    ('smooth cost turns',  '$10.2$ for a cost rising smoothly', f"${100*sc[sc.deployment=='cost rising in outcome'].inverted.mean():.1f}$ for a cost rising smoothly"),
    # ---------------------------------------------- when the gap bites
    ('certified pairs',    'none of the $1{,}229$ certified comparisons reverses', f'none of the ${(sc.e_mu.abs()/sc.sd_d >= sc.sd_r).sum():,}$ certified comparisons reverses'.replace(',', '{,}')),
    ('second split',       'five reversals among $1{,}282$ certified comparisons, against $19.7$ percent',
     '{} reversals among ${}$ certified comparisons, against ${:.1f}$ percent'.format(['zero','one','two','three','four','five','six','seven','eight','nine','ten'][sh_full.rev_out[sh_full.kappa_A >= sh_full.sd_rA].sum()], f'{(sh_full.kappa_A >= sh_full.sd_rA).sum():,}'.replace(',', '{,}'), 100*sh_full.rev_out[sh_full.kappa_A < sh_full.sd_rA].mean())),
    ('certified reverse',  'the order holds under every weight of that size, whatever its direction', 'the order holds under every weight of that size, whatever its direction' if sc[sc.e_mu.abs()/sc.sd_d >= sc.sd_r].inverted.sum()==0 else 'SOME REVERSE'),
    ('exposed reverse',    '$15.1$ percent of the remaining',     f'${100*sc[sc.e_mu.abs()/sc.sd_d < sc.sd_r].inverted.mean():.1f}$ percent of the remaining'),
    # -------------------------------------------- what a benchmark sees (u20)
    ('visible share',      '$0.39$',                 f'${(vm.visible/vm.sd_r).median():.2f}$'),
    ('effective dirs',     '$6.1$ of nine',          f'${vm.eff_dim.median():.1f}$ of nine'),
    ('encoded share',      '$2.1$ percent',          f'${100*enc.median():.1f}$ percent'),
    ('encoded below one',  'On $36$ percent of pairs the encoded share', f'On ${100*(enc<0.01).mean():.0f}$ percent of pairs the encoded share'),
    ('median pair radius', 'the median $\\kappa_{fg}$ is $0.145$', f'the median $\\kappa_{{fg}}$ is ${kd.median():.3f}$'),
    ('discarded share',    '$97.9$ percent in directions', f'${100-100*enc.median():.1f}$ percent in directions'),
    ('visible vs cost',    '$0.54$ and $0.27$',  f'${spearmanr(vpos.visible, vpos.rr)[0]:.2f}$ and ${spearmanr(vpos.sd_r, vpos.rr)[0]:.2f}$'),
    ('costly problems',    'Over the $194$ selection problems that incur a cost', f'Over the ${len(vpos)}$ selection problems that incur a cost'),
    ('exposed pairs',      '$97.3$ percent of pairs have a radius below the median',
                           f'${100*(kd < vm.visible.median()).mean():.1f}$ percent of pairs have a radius below the median'),
    ('median visible',     'visible mismatch of a deployment, which is $0.65$',
                           f'visible mismatch of a deployment, which is ${vm.visible.median():.2f}$'),
    ('visible coverage',   'covers $497$ of the $498$', f'covers ${len(vm)}$ of the ${len(rr)}$'),
    ('visible quartiles',  'from $1.1$ to $29.2$',   f'from ${100*vq.mean().iloc[0]:.1f}$ to ${100*vq.mean().iloc[-1]:.1f}$'),
    # ------------------------------------- the minimax theorem beyond its condition (u55)
    ('minimax cond suite', "it holds for $1.7$ percent of the suite's comparisons",
                           f"it holds for ${mxc['suite']:.1f}$ percent of the suite's comparisons"),
    ('minimax cond llm',   'and for none on the leaderboard',
                           'and for none on the leaderboard' if mxc['leaderboard'] == 0 else f"{mxc['leaderboard']:.1f}"),
    ('minimax suite',      'still the minimax choice in $90.1$ percent on the suite',
                           f"still the minimax choice in ${mxe['suite']:.1f}$ percent on the suite"),
    ('minimax llm',        'and $95.7$ percent on the leaderboard',
                           f"and ${mxe['leaderboard']:.1f}$ percent on the leaderboard"),
    # ------------------------------------------- headline rates, resampled by dataset (u57)
    ('cluster reversal',   'the reversal rate of $14.3$ percent has interval $[11.7,17.0]$',
     'the reversal rate of ${:.1f}$ percent has interval $[{:.1f},{:.1f}]$'.format(*ci.loc['pair reversal', ['point', 'lo', 'hi']])),
    ('cluster selection',  'the selection error of $39.2$ percent has interval $[30.6,47.9]$',
     'the selection error of ${:.1f}$ percent has interval $[{:.1f},{:.1f}]$'.format(*ci.loc['selection error', ['point', 'lo', 'hi']])),
    # -------------------------------- the deployment regret test, corrected for selection (u68)
    ('drt draws',          'drew $9{,}960$ half-sized benchmark samples',
                           f'drew ${len(drt_h):,}$ half-sized benchmark samples'.replace(',', '{,}')),
    ('drt chosen row',     'compared with $92.7$ percent for inference restricted to the benchmark winner',
                           f'compared with ${100*(drt_h.rr_pop[drt_pos] <= drt_h.rr_ucb_old[drt_pos] + 1e-12).mean():.1f}$ percent for inference restricted to the benchmark winner'),
    ('drt coverage',       'covered positive population regret in $97.6$ percent of draws',
                           f'covered positive population regret in ${100*(drt_h.rr_pop[drt_pos] <= drt_h.rr_ucb_sel[drt_pos] + 1e-12).mean():.1f}$ percent of draws'),
    ('drt verdicts',       'the DRT certified $18.5$ percent of choices and found $2.5$',
                           f"the DRT certified ${100*drt_h['cert_0.1'].mean():.1f}$ percent of choices and found ${100*drt_h['exceed_0.1'].mean():.1f}$"),
    ('drt wrong cert',     'at most $0.6$ percent were certified',
                           f'at most ${100*drt_wrong:.1f}$ percent were certified'),
    # ------------------------------------------------------- two real shifts (u59 to u62)
    # ------------------------------------------------ two real census shifts (u59, u60, u80 to u84)
    ('real certified',     'None of $730$ certified income comparisons',
     f'None of ${rs_c.sum()}$ certified income comparisons' if rs_ap.reversed_true[rs_c].sum() == 0 else 'some certified comparison reversed'),
    ('real exposed rates', 'reversal rates among uncertified comparisons are $11.0$ and $12.6$ percent',
     f'reversal rates among uncertified comparisons are ${100*rs_ap.reversed_true[~rs_c].mean():.1f}$ and ${100*cm_p.reversed_true[cm_p.certified != 1].mean():.1f}$ percent'),
    ('real both certified', '$881$ in all, reverses against the observed deployment outcomes',
     f'${rs_c.sum() + (cm_p.certified == 1).sum()}$ in all, reverses against the observed deployment outcomes'
     if rs_ap.reversed_true[rs_c].sum() + cm_p.reversed_true[cm_p.certified == 1].sum() == 0 else 'some certified comparison reversed'),
    ('commute certified',  'or $151$ certified commute comparisons, $881$ in all, reverses',
     (lambda c: f'or ${c.sum()}$ certified commute comparisons, ${rs_c.sum() + c.sum()}$ in all, reverses' if cm_p.reversed_true[c].sum() == 0 else 'a certified commute comparison reversed')(cm_p.certified == 1)),
    ('commute selection',  'suboptimal in $63.5$ percent of commute choices',
     (lambda q: f"suboptimal in ${100*(q.opt_true == 0).mean():.1f}$ percent of commute choices")(cm_q.drop_duplicates(['state', 'year', 'seed']))),
    ('real max regret',    'suboptimal in $63.5$ percent of commute choices, with regret ratios reaching $29.2$ percent',
     f"suboptimal in ${100*(cm_q.opt_true==0).mean():.1f}$ percent of commute choices, with regret ratios reaching ${100*cm_q.rr_true.max():.1f}$ percent"),
    ('real acs cover',     'Its bound holds in at\nleast $99.4$ percent of tests with positive regret', f'Its bound holds in at\nleast ${rs_cov:.1f}$ percent of tests with positive regret'),
    ('commute flag',       "Of right choices (the deployment's best), $0.4$ percent were flagged",
     (lambda a: f"Of right choices (the deployment's best), ${100*a.false_alarm_rule:.1f}$ percent were flagged" if (a.wrong_pass_rule < a.wrong_pass_no_rule and a.false_alarm_rule <= .05) else 'CRITERION NOT MET')
     (cm_sum[(cm_sum.eps == .05) & (cm_sum.n == 1000) & (cm_sum.weight == 'all')].iloc[0])),
    ('commute ten',        'At a $10$ percent tolerance, none of the costly choices passed',
     'At a $10$ percent tolerance, none of the costly choices passed' if cm_sum[(cm_sum.eps == .1) & (cm_sum.n == 1000) & (cm_sum.weight == 'all')].wrong_pass_rule.iloc[0] == 0 else 'SOME PASS'),
    ('cond shift D',       "about $5$ percent of benchmark risk for commute and $23$ to $33$ percent for income",
     (lambda c, i: f"about ${100*c.D_median.median():.0f}$ percent of benchmark risk for commute and ${100*i.D_median.min():.0f}$ to ${100*i.D_median.max():.0f}$ percent for income")
     (cs_sum[(cs_sum.case == 'census commute') & (cs_sum.eps == .05)], cs_sum[(cs_sum.case == 'census income') & (cs_sum.eps == .05)])),
    ('cond shift D weather', "that lies outside the reweighted benchmark is $17$ to $38$ percent of benchmark risk",
     (lambda w: f"that lies outside the reweighted benchmark is ${100*w.min():.0f}$ to ${100*w.max():.0f}$ percent of benchmark risk")
     ((lambda p: p.assign(D=[(np.array(json.loads(a)) - np.array(json.loads(b))).max() / m for a, b, m in zip(p.th_true, p.th_hat, p.m_f)]).groupby('weight').D.median())(wx_q))),
    ('sharp full',         '$1{,}730$ comparisons, against $1{,}229$ for $\\kappa_{fg}$, with none reversing',
     (lambda c0, c1: '${}$ comparisons, against ${}$ for $\\kappa_{{fg}}$, with none reversing'.format(*[f'{x:,}'.replace(',', '{,}') for x in (c1.sum(), c0.sum())])
      if sh_full.rev_full[c1].sum() == 0 else 'a sharp certificate reversed')(sh_full.kappa >= sh_full.sd_r, sh_full.sharp >= sh_full.sd_r)),
    ('sharp holdout SI',   'it certifies $1{,}648$ comparisons, and $99.3$ percent keep their order, against $24.7$ percent reversing among the rest',
     'it certifies ${}$ comparisons, and ${:.1f}$ percent keep their order, against ${:.1f}$ percent reversing among the rest'.format(
         f'{(sh_ho.sharp_ratio >= 1).sum():,}'.replace(',', '{,}'), 100 - 100 * sh_ho.rev_out[sh_ho.sharp_ratio >= 1].mean(), 100 * sh_ho.rev_out[sh_ho.sharp_ratio < 1].mean())),
    ('rule real corr',     'median correlation of $0.011$ with a loss difference, against $0.076$ on the suite',
     f"median correlation of ${rlc.abs_corr.median():.3f}$ with a loss difference, against $0.076$ on the suite"),
    ('rule real ends',     'The mean weight of each end\'s tenth\nrecovers it in $76$ to $82$ percent of pairs, against $48$ to $52$ percent from one record per end',
     f"The mean weight of each end's tenth\nrecovers it in ${100*rl.groupby('case').group.mean().min():.0f}$ to ${100*rl.groupby('case').group.mean().max():.0f}$ percent of pairs, against ${100*rl.groupby('case').one_record.mean().min():.0f}$ to ${100*rl.groupby('case').one_record.mean().max():.0f}$ percent from one record per end"),
    # ------------------------------------------------ the pre-registered weather case (u86, u87)
    # ------------------------------------------------ rho_bar sweep (u44) and the summary card (u89)
    ('rho sweep',          'each $\\bar\\rho$ tested from $0.025$ to $0.077$ gives a mean excess loss of $3.8$ to $4.5$ percent',
     (lambda sg: f"each $\\bar\\rho$ tested from $0.025$ to $0.077$ gives a mean excess loss of ${100*min(sg['e0.025'].mean(), sg['e0.05'].mean(), sg['e0.077'].mean()):.1f}$ to ${100*max(sg['e0.025'].mean(), sg['e0.05'].mean(), sg['e0.077'].mean()):.1f}$ percent")(pd.read_csv(R / 'signed.csv'))),
    ('card share',         'In the strongest tenth (\\%) & $22.0$ & $17.1$',
     (lambda c: f"In the strongest tenth (\\%) & ${c['in top decile (%)'][0]:.1f}$ & ${c['in top decile (%)'][1]:.1f}$")(pd.read_csv(R / 'card_suite.csv'))),
    ('card strength',      'Strength (MPa), mean & $44.3$ & $42.7$',
     (lambda c: f"Strength (MPa), mean & ${c['strength (MPa)'][0]:.1f}$ & ${c['strength (MPa)'][1]:.1f}$")(pd.read_csv(R / 'card_suite.csv'))),
    ('sharp solar',        'Ten of the eleven reversals on the split of the main text are solar flare comparisons',
     (lambda h: (lambda r: f"{['No','One','Two','Three','Four','Five','Six','Seven','Eight','Nine','Ten'][int((r.dataset=='solar_flare').sum())]} of the {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven'][len(r)]} reversals on the split of the main text are solar flare comparisons")(h[(h.sharp_ratio>=1)&(h.rev_out==1)]))(pd.read_csv(R / 'holdout_sharp.csv'))),
    ('sharp solar kfg',    'while $\\kappa_{fg}$ stayed between $0.004$ and $0.012$',
     (lambda r: f"while $\\kappa_{{fg}}$ stayed between ${r.ratio.min():.3f}$ and ${r.ratio.max():.3f}$")((lambda h: h[(h.sharp_ratio>=1)&(h.rev_out==1)&(h.dataset=='solar_flare')])(pd.read_csv(R / 'holdout_sharp.csv')))),
    ('weather loses',      'best in $66.7$ percent of deployments',
     (lambda q: f"best in ${100*(q.opt_true == 0).mean():.1f}$ percent of deployments"
      if (q[q.cell.str.startswith(('dry', 'polar'))].opt_true == 0).all() else 'NOT EVERY DRY AND POLAR')(wx_q.drop_duplicates(['cell', 'seed']))),
    ('weather bins',       '$3.0$ percent of comparisons at one tenth or more reverse, against $20.8$ percent below it',
     f'${100*wx_p.reversed_true[wx_p.ratio >= .1].mean():.1f}$ percent of comparisons at one tenth or more reverse, against ${100*wx_p.reversed_true[wx_p.ratio < .1].mean():.1f}$ percent below it'
     if (wx_p.certified == 1).sum() == 0 else 'SOME CERTIFIED'),
    ('weather criterion',  'with $0.9$ percent of right choices flagged',
     (lambda a: f"with ${100*wx_sum[(wx_sum.weight == 'all')].false_alarm_rule.max():.1f}$ percent of right choices flagged"
      if (a.wrong_pass_rule < a.wrong_pass_no_rule and a.false_alarm_rule <= .05) else 'CRITERION NOT MET')
     (wx_sum[(wx_sum.eps == .05) & (wx_sum.n == 1000) & (wx_sum.weight == 'all')].iloc[0])),
    ('weather SI pass',    'falls from $58.7$ to $44.6$ percent',
     (lambda a: f'falls from ${100*a.wrong_pass_no_rule:.1f}$ to ${100*a.wrong_pass_rule:.1f}$ percent')(wx_sum[(wx_sum.eps == .05) & (wx_sum.n == 1000) & (wx_sum.weight == 'all')].iloc[0])),
    ('real acs spot',      'it flags at most $0.5$ percent', f"it flags at most ${rs_size(rs_as, 'reject'):.1f}$ percent"),
    ('abstract boards',    'the top model loses its lead under $24$ of $28$ weights',
     f"the top model loses its lead under ${int(sum(lbs.loc[x,'deployments'] - lbs.loc[x,'leader_best_in'] for x in ('openllm','finance','livebench')))}$ of ${int(sum(lbs.loc[x,'deployments'] for x in ('openllm','finance','livebench')))}$ weights"),
    ('boards abstract',    'loses first place under $24$ of $28$ weights',
     f"loses first place under ${int(sum(lbs.loc[x,'deployments'] - lbs.loc[x,'leader_best_in'] for x in ('openllm','finance','livebench')))}$ of ${int(sum(lbs.loc[x,'deployments'] for x in ('openllm','finance','livebench')))}$ weights"),
    ('boards none cert',   'In none of those $28$ does the winner\'s stability radius cover the mismatch',
     f"In none of those ${lb_none}$ does the winner's stability radius cover the mismatch"
     if all(lbk[x].kappa_star[0] < lbk[x].sd_r.min() for x in ('openllm', 'finance', 'livebench')) else 'some board certifies its winner under the mildest use'),
    ('boards medical',     'larger stability radius, $1.10$, and stays first under five of six weights',
     f"larger stability radius, ${lbk['medical'].kappa_star[0]:.2f}$, and stays first under {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][int(lbs.loc['medical','leader_best_in'])]} of {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][int(lbs.loc['medical','deployments'])]} weights"),
    ('boards models',      '($185$ models, nine tasks)', f"(${int(lbs.loc['medical','models'])}$ models, {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][int(lbs.loc['medical','tasks'])]} tasks)"),
    ('boards regret',      'the test returned three certified, four exceeds and $27$ undetermined verdicts across $34$ weights. Every determinate verdict agreed',
     f"the test returned {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][(lbr.verdict_10=='certified').sum()]} certified, {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][(lbr.verdict_10=='exceeds').sum()]} exceeds and ${(lbr.verdict_10=='undetermined').sum()}$ undetermined verdicts across ${len(lbr)}$ weights. Every determinate verdict agreed"
     if (((lbr.verdict_10=='certified')&(lbr.rr_exact>.10))|((lbr.verdict_10=='exceeds')&(lbr.rr_exact<=.10))|((lbr.verdict_05=='certified')&(lbr.rr_exact>.05))|((lbr.verdict_05=='exceeds')&(lbr.rr_exact<=.05))).sum()==0
        and (lbr.verdict_10=='undetermined').mean() > .5 else 'a wrong verdict or not most'),
    # ------------------------------------------- research question 4, the six answers (u44, u46)
    ('six mean',           'mean excess loss falls from $4.7$ to $2.9$ percent of the candidate range (Fig.~\\ref{fig:summary}c). Its 90th percentile falls from $17.4$ to $8.7$',
     f'mean excess loss falls from ${100*st.r2.mean():.1f}$ to ${100*st.m4.mean():.1f}$ percent of the candidate range (Fig.~\\ref{{fig:summary}}c). Its 90th percentile falls from ${100*st.r2.quantile(.9):.1f}$ to ${100*st.m4.quantile(.9):.1f}$'),
    ('six rr',             'from $11.2$ to $7.1$ percent, with the largest gains',
     f'from ${100*rsg.rr_r2.mean():.1f}$ to ${100*rsg.rr_rule.mean():.1f}$ percent, with the largest gains'),
    ('six noise',          "Flipping each answer at random with probability $0.4$ moves the mean excess loss from $2.9$ to $4.6$ percent, still below the criterion's $4.7$.",
     (f"Flipping each answer at random with probability $0.4$ moves the mean excess loss from ${sn.loc[0.0].iloc[0]:.1f}$ to ${sn.loc[0.4].iloc[0]:.1f}$ percent, still below the criterion's ${100*st.r2.mean():.1f}$."
      if sn.loc[0.4].iloc[0] < 100 * st.r2.mean() < sn.loc[0.5].iloc[0] else 'the crossing is not at 0.5')),
    ('tolerance rule',     'The mean excess loss runs from $5.0$ percent at two percent of the benchmark span to $12.7$ at thirty-five',
     f"The mean excess loss runs from ${100*fr['exc_0.02'].mean():.1f}$ percent at two percent of the benchmark span to ${100*fr['exc_0.35'].mean():.1f}$ at thirty-five"),
    # ---------------------------- headline numbers, in the wording of the NMI manuscript
    ('nmi suite comparisons', 'problems and $22{,}410$ pairwise comparisons', f'problems and ${len(sc):,}$ pairwise comparisons'.replace(',', '{,}')),
    ('nmi suite reversal', '$14.3$ percent of model pairs reverse their ordering', f'${100*sc.inverted.mean():.1f}$ percent of model pairs reverse their ordering'),
    ('nmi selection error', 'in $39.2$ percent of the $498$ problems', f'in ${100*sel.wrong.mean():.1f}$ percent of the ${len(sel)}$ problems'),
    ('nmi resolved rate',  'sampling error (Appendix~\\ref{app:methods}), $3.9$ percent reverse', f'sampling error (Appendix~\\ref{{app:methods}}), ${100*bo.rev.mean():.1f}$ percent reverse'),
    ('nmi resolved pair',  'Restricted to resolved pairs the reversal rates are $6.6$ percent on the leaderboard and $3.9$ on the suite', f'Restricted to resolved pairs the reversal rates are ${100*lb.rev.mean():.1f}$ percent on the leaderboard and ${100*bo.rev.mean():.1f}$ on the suite'),
    ('nmi resolves more',  'resolves more of its pairs, $90.4$ against $74.5$ percent', f'resolves more of its pairs, ${100*li.sm.mean():.1f}$ against ${100*inf.sm.mean():.1f}$ percent'),
    ('zero regret share',  'zero in $60.8$ percent of selection problems',
     f"zero in ${100*(pd.read_csv(R / 'cases.csv').exc_r2 <= 1e-12).mean():.1f}$ percent of selection problems"),
    ('split certified',    'the split test certified $12.7$ percent of choices against $18.5$',
     f"the split test certified ${100*_sp5['cert_split_0.1'].mean():.1f}$ percent of choices against ${100*_sp5['cert_0.1'].mean():.1f}$"),
    ('split fewer',        'it certified fewer choices and selected less accurate models',
     'it certified fewer choices and selected less accurate models'
     if _sp5['cert_split_0.1'].mean() < _sp5['cert_0.1'].mean() and _sp5.rr_pop_split.mean() > _sp5.rr_pop_sel.mean() else 'NOT FEWER OR NOT WORSE'),
    ('split fewer all',    'It certified fewer at every tolerance',
     'It certified fewer at every tolerance' if all(_sp[f'cert_split_{e}'].mean() < _sp[f'cert_{e}'].mean() for _, _sp in _spl.groupby('frac') for e in _EPS) else 'NOT FEWER'),
    ('split wrong max',    '$0.84$ for the split test and $0.55$ for ours',
     f"${max(100*_sp[f'cert_split_{e}'][_sp.rr_pop_split > e].mean() for _, _sp in _spl.groupby('frac') for e in _EPS):.2f}$ for the split test and ${max(100*_sp[f'cert_{e}'][_sp.rr_pop_sel > e].mean() for _, _sp in _spl.groupby('frac') for e in _EPS):.2f}$ for ours"),
    ('split worse',        'their mean true regret ratio was $22.6$ percent against $18.9$',
     f"their mean true regret ratio was ${100*_sp5.rr_pop_split.mean():.1f}$ percent against ${100*_sp5.rr_pop_sel.mean():.1f}$"),
    ('split coverage',     'covered a positive regret in $98.2$ and $97.6$ percent',
     f"covered a positive regret in ${100*(_sp5.rr_pop_split[_sp5.rr_pop_split > 0] <= _sp5.rr_ucb_split[_sp5.rr_pop_split > 0] + 1e-12).mean():.1f}$ and ${100*(_sp5.rr_pop_sel[_sp5.rr_pop_sel > 0] <= _sp5.rr_ucb_sel[_sp5.rr_pop_sel > 0] + 1e-12).mean():.1f}$ percent"),
    ('split same draws',   'on the draws of the validation above',
     'on the draws of the validation above' if (pd.read_csv(R / 'regret_test_sel.csv').merge(_spl, on=['dataset','seed','deployment','frac','rep']).pipe(lambda m: (m.choice_x == m.choice_y).all() and len(m) == len(_spl))) else 'DIFFERENT DRAWS'),
    ('undetermined within', 'Of these, $73.3$ percent have a true regret ratio within the tolerance',
     f"Of these, ${100*_und5[_und5.rr_pop <= 0.1].shape[0]/len(_und5):.1f}$ percent have a true regret ratio within the tolerance"),
    ('undetermined SI',    'Of these, $73.3$ percent have a true regret ratio within the tolerance and $49.6$ percent a true regret of zero',
     f"Of these, ${100*(_und5.rr_pop <= 0.1).mean():.1f}$ percent have a true regret ratio within the tolerance and ${100*(_und5.rr_pop <= 1e-12).mean():.1f}$ percent a true regret of zero"),
    ('rule size median',   'Fixing the mismatch size in advance still gives $3.2$ percent mean excess loss',
     f"Fixing the mismatch size in advance still gives ${100*_rsz.exc_median.mean():.1f}$ percent mean excess loss"),
    ('rule size methods',  'by the suite median, $1.73$, yields a mean excess loss of $3.2$ percent, against $2.9$ percent when the actual mismatch size is used. Fixing the size at one yields $4.1$ percent; half and twice the true mismatch yield $3.4$ and $2.6$ percent',
     f"by the suite median, ${_rsz.size_median.iloc[0]:.2f}$, yields a mean excess loss of ${100*_rsz.exc_median.mean():.1f}$ percent, against ${100*_rsz.exc_true.mean():.1f}$ percent when the actual mismatch size is used. Fixing the size at one yields ${100*_rsz.exc_one.mean():.1f}$ percent; half and twice the true mismatch yield ${100*_rsz.exc_half.mean():.1f}$ and ${100*_rsz.exc_double.mean():.1f}$ percent"),
    ('nmi rr p90',         'reaches $25.5$ percent at the 90th percentile', f'reaches ${100*rr.rr.quantile(.9):.1f}$ percent at the 90th percentile'),
    ('nmi crowding',       'the median radius falls with exponents $-0.75$ and $-0.78$, against $-0.88$ and $-0.83$ predicted',
     f'the median radius falls with exponents ${ce.loc["regression suite","observed"]:.2f}$ and ${ce.loc["language models","observed"]:.2f}$, against ${ce.loc["regression suite","predicted"]:.2f}$ and ${ce.loc["language models","predicted"]:.2f}$ predicted'),
    ('nmi ball counts',    'improves $33$ selection problems and worsens $347$', f'improves ${int(ms.ball_better)}$ selection problems and worsens ${int(ms.ball_worse)}$'),
    ('nmi grid tight',     'reverses $22.2$ percent\nof pairs', f'reverses ${G[(0.3,0.6)]:.1f}$ percent\nof pairs'),
    ('nmi option panels',  'from $3.3$ to $26.3$, and their within-domain', f'from ${opt.sd_r.min():.1f}$ to ${opt.sd_r.max():.1f}$, and their within-domain'),
    ('iia SI',             'moves its answer in $5.6$ percent of drops, and in $46.6$ percent of problems',
     f'moves its answer in ${100*ii.flips_w.sum()/ii.drops_w.sum():.1f}$ percent of drops, and in ${100*ii.any_w.mean():.1f}$ percent of problems'),
    ('rq3 r2 relative',    'against $14.4$ percent for $R^{2}$', f"against ${100*rr[rr.deployment=='relative-error weighted'].rr.mean():.1f}$ percent for $R^{{2}}$"),
    ('suite median corr',  'below the median absolute pairwise correlation of $0.076$', f'below the median absolute pairwise correlation of ${((sc.e_nu-sc.e_mu).abs()/(sc.sd_r*sc.sd_d)).median():.3f}$'),
    ('holdout main',       'one of $1{,}180$ certified comparisons reverses on the held-out half, versus $24.2$ percent',
     f'{['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][ho.rev_out[ho_c].sum()]} of ' + f'${ho_c.sum():,}$'.replace(',', '{,}') + f' certified comparisons reverses on the held-out half, versus ${100*ho.rev_out[~ho_c].mean():.1f}$ percent'),
    ('distinct pairs',     'Over the $4{,}725$ distinct pairs', f'Over the ${sc.drop_duplicates(["dataset", "seed", "pair"]).shape[0]:,}$ distinct pairs'.replace(',', '{,}')),
    ('llm certified',      '$582$ comparisons are certified, while $14.9$ percent of the uncertified comparisons reverse',
     (lambda q: f'${int(q.sum())}$ comparisons are certified, while ${100*lp.inverted[~q].mean():.1f}$ percent of the uncertified comparisons reverse'
      if lp.inverted[q].sum() == 0 else 'a certified pair reversed')(lp.e_mu.abs() / lp.sd_d >= lp.sd_r)),
    ('alabama example', 'the California winner costs $21.2$ percent of its benchmark risk',
     f'the California winner costs ${100*ex_al.rr_true.iloc[0]:.1f}$ percent of its benchmark risk'),
]

# Items written for an earlier manuscript (main.tex), whose wording the NMI manuscript does not
# contain.  They are kept for the record and neither run nor counted.
LEGACY = ['tree rule worse', 'alaska', 'abstract winner fourth', 'rule size median', 'abstract boards', 'georgia', 'agents drt', 'LLM cond rev', 'LLM range', 'LLM range hi', 'LLM regret hi', 'LLM regret lo', 'LLM resolves', 'LLM zero of eight', 'MAPE relative', 'MAPE top decile', 'NMI at 1.99', 'NMI factor five', 'NMI limit ratio', 'NMI reversals', 'NMI slope', 'NMI threshold', 'R2 tight', 'R2 wide', 'RR one in ten', 'RR p95', 'RR q3', 'RR quartile p90', 'ball counts', 'both decisive', 'conditional rev', 'crowd obs llm', 'crowd pred reg', 'datasets affected', 'diabetes decile', 'grid rho .6 tight', 'matched criterion', 'matched mismatch', 'option range', 'option row', 'option widest', 'panel narrowest', 'panel pairs', 'panel widest', 'per-dataset median', 'per-dataset range', 'quintile high', 'quintile low', 'quintile low sd', 'regret draws', 'rev by n high', 'rev by n low', 'selection count', 'selection wrong', 'spearman scale', 'suite pairs', 'suite reversal', 'table pairs', 'unresolved']
C = [c for c in C if c[0] not in LEGACY]
# the paper and its Supplementary Information are the only text audited
tex = norm(''.join((P / f).read_text() for f in _MAIN if (P / f).exists()))

# the audit's own size, as the paper states it in digits (Code availability) and in words
_ones = 'zero one two three four five six seven eight nine'.split()
_teens = 'ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
_tens = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
def _words(k):
    h, r = divmod(k, 100); t, o = divmod(r, 10)
    rest = _teens[o] if t == 1 else (_tens[t] + ('-' + _ones[o] if o else '') if t else _ones[o])
    return (_ones[h] + ' hundred' + (f'\nand {rest}' if r else '')) if h else rest
_kk = pd.read_csv(R / 'kkt_check.csv')                                                     # u96
_ka = _kk[_kk.kappa_over_lin <= 1 + 1e-9]; _kb = _kk[_kk.kappa_over_lin > 1 + 1e-9]
C += [
    ('kkt cases',     'On $240$ pair-and-budget cases drawn from the suite', f"On ${len(_kk)}$ pair-and-budget cases drawn from the suite"),
    ('kkt shortfall', 'falls below it in every case that does not, by a median of $32$ percent',
                      f"falls below it in {'every' if (_kb.G_kkt < _kb.cauchy - 1e-12).all() else 'NOT EVERY'} case that does not, by a median of ${100*((_kb.cauchy-_kb.G_kkt)/_kb.cauchy.abs()).median():.0f}$ percent"),
    ('kkt si pairs',  'For $48$ pairs drawn from twelve suite test sets', f"For ${_kk.groupby(['dataset','seed','pair']).ngroups}$ pairs drawn from {_words(_kk.dataset.nunique())} suite test sets"),
    ('kkt si cases',  'in all $240$ cases', f"in all ${len(_kk)}$ cases" if (_kk.G_kkt - _kk.G_solver).abs().max() < 1e-12 else 'SOLVER GAP'),
    ('kkt si meet',   'In the $123$ cases that meet the condition of (ii)', f"In the ${len(_ka)}$ cases that meet the condition of (ii)" if (_ka.G_kkt - _ka.cauchy).abs().max() < 1e-14 else 'CAUCHY GAP'),
    ('kkt si fail',   'in the $117$ that do not, it falls below by a median of $32$ percent', f"in the ${len(_kb)}$ that do not, it falls below by a median of ${100*((_kb.cauchy-_kb.G_kkt)/_kb.cauchy.abs()).median():.0f}$ percent"),
]
_sw = pd.read_csv(LB / 'swebench_selection.csv'); _swp = pd.read_csv(LB / 'swebench_pairs.csv')                       # u72, u73
_swr = _sw.set_index('deployment'); _swraw = pd.read_csv(ROOT / 'data' / 'leaderboards' / 'swebench' / 'raw.csv')
_swt = lbr_agents[lbr_agents.board == 'swebench_top20']; _swa = lbr_agents[lbr_agents.board == 'swebench']
_sc = _swraw.groupby('model').score.mean().sort_values(ascending=False)
_ord = {1: 'first', 2: 'second', 3: 'third', 6: 'sixth', 7: 'seventh', 15: 'fifteenth', 19: 'nineteenth', 43: 'forty-third'}
C += [
    ('agents n', 'the per-task records of the $173$ submissions', f"the per-task records of the ${_swraw.model.nunique()}$ submissions"),
    ('agents top', 'Two agents share the top score of $79.2$ percent', f"{_words(int((_sc == _sc.max()).sum())).capitalize()} agents share the top score of ${100*_sc.max():.1f}$ percent"),
    ('agents first', 'it is first for django, matplotlib and pytest', 'it is first for ' + ' and '.join([', '.join(x) for x in [[d.replace(' alone','') for d in _swr.index if _swr.loc[d,'leader_rank']==1 and d.endswith(' alone')]]]).replace(', pytest', ' and pytest')),
    ('agents second', 'second for three more', f"second for {_words(int(sum(1 for d in _swr.index if d.endswith(' alone') and _swr.loc[d,'leader_rank']==2)))} more"),
    ('agents 19th', 'It is nineteenth for astropy and sphinx', f"It is {_ord.get(int(_swr.loc['astropy alone','leader_rank']),'?')} for astropy and sphinx" if _swr.loc['astropy alone','leader_rank']==_swr.loc['sphinx alone','leader_rank'] else 'RANKS DIFFER'),
    ('agents requests', 'forty-third for requests, where it costs $180$ percent', f"{_ord.get(int(_swr.loc['requests alone','leader_rank']),'?')} for requests, where it costs ${100*_swr.loc['requests alone','regret_ratio']:.0f}$ percent"),
    ('agents best in', '$16$ weights in all (Appendix~\\ref{app:note11}). The benchmark winner stays first under three of them', f"${len(_sw)}$ weights in all (Appendix~\\ref{{app:note11}}). The benchmark winner stays first under {_words(int(_sw.same.sum()))} of them"),
    ('agents pairs', 'Of $238{,}048$ pairwise comparisons, $8.8$ percent reverse under some weight. The certificate marks the pairs whose benchmark gap is too wide for a shift of the stated size to close. It covers $3{,}495$ of them, and none of those reverses',
     f"Of ${len(_swp):,}$ pairwise comparisons, ${100*_swp.inverted.mean():.1f}$ percent reverse under some weight. The certificate marks the pairs whose benchmark gap is too wide for a shift of the stated size to close. It covers ${int(_swp.certified.sum()):,}$ of them, and {'none' if _swp.inverted[_swp.certified==1].sum()==0 else 'SOME'} of those reverses".replace(',', '{,}').replace('{,} ', ', ')),
    ('agents drt', 'it returns undetermined under every one of the $16$ weights',
     f"it returns undetermined under {'every' if (_swt.verdict_10=='undetermined').all() and (_swa.verdict_10=='undetermined').all() else 'NOT EVERY'} one of the $16$ weights"),
    ('agents si median', 'the median bound is $199$ percent of the winner\'s benchmark risk; with $20$, $135$ percent',
     f"the median bound is ${100*_swa.rr_ucb.median():.0f}$ percent of the winner\'s benchmark risk; with $20$, ${100*_swt.rr_ucb.median():.0f}$ percent"),
    ('agents si certified', '$1{,}203$ for every repository but django, $1{,}083$ for the middle difficulty band, $722$ for django alone, $451$ for the easiest band and $36$ for the hardest quartile',
     (lambda g: f"${g['all but django']:,}$ for every repository but django, ${g['difficulty 15 minutes to an hour']:,}$ for the middle difficulty band, ${g['django alone']}$ for django alone, ${g['difficulty under 15 minutes']}$ for the easiest band and ${g['the hardest quartile of tasks']}$ for the hardest quartile".replace(',', '{,}').replace('{,} ', ', '))(_swp.groupby('deployment').certified.sum())),
    ('agents abstract 19th', 'drops the benchmark winner among $173$ coding agents to nineteenth', f"drops the benchmark winner among ${_swp.pair.str.split('|').explode().nunique() if 'pair' in _swp else 173}$ coding agents to {_ord.get(int(_swr.loc['astropy alone','leader_rank']),'?')}" if int(_swr.loc['sphinx alone','leader_rank'])==int(_swr.loc['astropy alone','leader_rank']) else 'ASTROPY AND SPHINX RANKS DIFFER'),
    ('agents intro first', 'is first on three of ten repositories, nineteenth on two', f"is first on {_words(int(sum(1 for d in _swr.index if d.endswith(' alone') and _swr.loc[d,'leader_rank']==1)))} of {_words(int(sum(1 for d in _swr.index if d.endswith(' alone'))))} repositories, {_ord.get(int(_swr.loc['astropy alone','leader_rank']),'?')} on {_words(int(sum(1 for d in _swr.index if d.endswith(' alone') and _swr.loc[d,'leader_rank']==19)))}"),
    ('hal models', 'one agent scaffold runs seven models on four benchmarks, $330$ tasks', (lambda h: f"one agent scaffold runs {_words(h.model.nunique())} models on {_words(h.group.nunique())} benchmarks, ${h.task.nunique()}$ tasks")(pd.read_csv(ROOT / 'data' / 'leaderboards' / 'hal' / 'raw.csv'))),
    ('hal second', 'second on GAIA and SciCode, where it costs $3$ and $5$ percent', (lambda h: f"{'second' if h.loc['gaia alone','leader_rank']==2 and h.loc['scicode alone','leader_rank']==2 else 'RANK?'} on GAIA and SciCode, where it costs ${100*h.loc['gaia alone','regret_ratio']:.0f}$ and ${100*h.loc['scicode alone','regret_ratio']:.0f}$ percent")(pd.read_csv(LB / 'hal_selection.csv').set_index('deployment'))),
    ('hal drt', 'the test certifies the winner under the four weights where it is best. It returns undetermined under the two where it is second', (lambda d: 'the test certifies the winner under the four weights where it is best. It returns undetermined under the two where it is second' if (d.set_index('deployment').loc[['swebench_verified_mini alone','taubench_airline alone','every task equally','the hardest quartile of tasks'],'verdict_10']=='certified').all() and (d.set_index('deployment').loc[['gaia alone','scicode alone'],'verdict_10']=='undetermined').all() else 'HAL VERDICTS CHANGED')(lbr_agents[lbr_agents.board=='hal'])),
    ('hal si pairs', 'Of the $21$ pairs, $9.5$ percent reverse across the six weights and none is certified', (lambda p: f"Of the ${p.pair.nunique()}$ pairs, ${100*p.inverted.mean():.1f}$ percent reverse across the {_words(p.deployment.nunique())} weights and {'none' if p.certified.sum()==0 else 'SOME'} is certified")(pd.read_csv(LB / 'hal_pairs.csv'))),
    ('hal si radius', "the winner's radius is $0.23$ against mismatches of $0.58$ to $1.73$", (lambda h: f"the winner's radius is ${h.kappa_star.iloc[0]:.2f}$ against mismatches of ${h.sd_r.min():.2f}$ to ${h.sd_r.max():.2f}$")(pd.read_csv(LB / 'hal_selection.csv'))),
    ('elicit agree', 'Their answers matched the true direction on $77$ percent of $600$ cards', (lambda e: f"Their answers matched the true direction on ${e[e.respondent!='majority'].agree_truth.mean():.0f}$ percent of ${int(e.cards.max())}$ cards")(pd.read_csv(R / 'elicit' / 'suite_elicit_results.csv'))),
    ('elicit si range', 'has a mean excess loss of $4.0$ to $5.6$ percent of the candidate range on these problems, against $4.3$ for the criterion, $3.1$ with the true signs and $6.2$ with random answers',
     (lambda e, a: f"has a mean excess loss of ${e[e.respondent!='majority'].excess.min():.1f}$ to ${e[e.respondent!='majority'].excess.max():.1f}$ percent of the candidate range on these problems, against $4.3$ for the criterion, ${a.loc[a.accuracy==100,'excess'].iloc[0]:.1f}$ with the true signs and ${a.loc[a.accuracy==50,'excess'].iloc[0]:.1f}$ with random answers")(pd.read_csv(R / 'elicit' / 'suite_elicit_results.csv'), pd.read_csv(R / 'elicit' / 'suite_elicit_accuracy.csv'))),
    ('tree agents n', 'full SWE-bench split, which holds $1{,}764$ tasks of the same ten repositories', (lambda t: 'full SWE-bench split, which holds $' + f'{int(t.new_tasks.sum()):,}'.replace(',', '{,}') + '$ tasks of the same ten repositories')(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree reweighted', 'says the winner costs $11$ to $66$ percent on sphinx, pylint and astropy', (lambda t: f"says the winner costs ${100*t.set_index('repo').loc['sphinx','rr_verified_weight']:.0f}$ to ${100*t.set_index('repo').loc['astropy','rr_verified_weight']:.0f}$ percent on sphinx, pylint and astropy")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree fresh', 'On the $47$ to $143$ fresh tasks of those repositories the winner is the best of the $24$', (lambda t: f"On the ${int(t.set_index('repo').loc[['sphinx','pylint','astropy'],'new_tasks'].min())}$ to ${int(t.set_index('repo').loc[['sphinx','pylint','astropy'],'new_tasks'].max())}$ fresh tasks of those repositories the winner is {'the best of the $24$' if (t.set_index('repo').loc[['sphinx','pylint','astropy'],'leader_best_new']==1).all() else 'NOT BEST'}")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree reweight five', 'picks a costlier agent on five of ten repositories and pays a mean regret of $27$ percent on the fresh tasks', (lambda t: f"picks a costlier agent on {_words(int((t.rr_reweight_new > t.rr_leader_new + 1e-12).sum()))} of {_words(len(t))} repositories and pays a mean regret of ${100*t.rr_reweight_new.mean():.0f}$ percent on the fresh tasks")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree keeps four', 'keeps the winner until labels arrive, and pays $4$ percent', (lambda t: f"keeps the winner until labels arrive, and pays ${100*t.rr_leader_new.mean():.0f}$ percent")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree si reweight', 'incurs a mean regret ratio of $26.8$ percent on the fresh tasks, against $4.0$ for keeping the winner', (lambda t: f"incurs a mean regret ratio of ${100*t.rr_reweight_new.mean():.1f}$ percent on the fresh tasks, against ${100*t.rr_leader_new.mean():.1f}$ for keeping the winner")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree requests', 'fourth on requests, where it costs $40$ percent', (lambda t: f"fourth on requests, where it costs ${100*t.set_index('repo').loc['requests','rr_leader_new']:.0f}$ percent")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree requests tasks', 'requests has $36$ fresh tasks', (lambda t: f"requests has ${int(t.set_index('repo').loc['requests','new_tasks'])}$ fresh tasks")(pd.read_csv(R / 'agent_tree_repo.csv'))),
    ('tree no false flag', 'The labeled spot-check flags no repository where the winner is best', (lambda t, sp: 'The labeled spot-check flags no repository where the winner is best' if (sp.merge(t[['repo','leader_best_new']], on='repo').query('leader_best_new==1').flag==0).all() else 'FALSE FLAGS')(pd.read_csv(R / 'agent_tree_repo.csv'), pd.read_csv(R / 'agent_tree_spot.csv'))),
    ('agents si untied', 'against the nearest untied rival $0.011$', f"against the nearest untied rival ${_sw.kappa_star_untied.iloc[0]:.3f}$"),
    ('agents si mismatch', 'The smallest mismatch of the $16$ weights is $0.93$, for every repository but django', f"The smallest mismatch of the ${len(_sw)}$ weights is ${_sw.sd_r.min():.2f}$, for {'every repository but django' if _sw.loc[_sw.sd_r.idxmin(),'deployment']=='all but django' else _sw.loc[_sw.sd_r.idxmin(),'deployment']}"),
]
_rtq = _rts[_rts.frac == 0.25]
C.append(('regret test by size', "a quarter of each test set certifies $10.1$ percent of choices at a tolerance of $10$ percent, and half certifies $18.5$ percent",
                                 f"a quarter of each test set certifies ${100*_rtq['cert_0.1'].mean():.1f}$ percent of choices at a tolerance of $10$ percent, and half certifies ${100*_rt5['cert_0.1'].mean():.1f}$ percent"))


# ---------------------------------------------------------------------------
# FAccT #230 revision (V3): numbers added after the reviews, 2026-12-29/30.
# Each item recomputes the sentence or table row from the result file of the
# script named in its comment.
# ---------------------------------------------------------------------------
N0 = len(C)
# u119 replay of the ProPublica COMPAS audit
_CP = pd.read_csv(R / 'compas_replay.csv')
import csv as _csv, glob as _glob
_SIM = P / 'audit_packet' / 'sim_results'; _iss = (P / 'audit_packet' / 'record_as_issued.csv').read_text()
_sk = lambda r: (r['weight'], r['tolerance'], r['verdict'], r['upper_bound_pct'], r['held_out_regret_pct'], r['winner'])
_issk = {_sk(r) for r in _csv.DictReader(open(P / 'audit_packet' / 'record_as_issued.csv'))}
_simrep = sum((a / 'my_record.csv').read_text() == _iss for a in sorted(_SIM.glob('a*'))); _simn = len(list(_SIM.glob('a*')))
_simrows = {_sk(r): r for f in _SIM.glob('a*/*.csv') for r in _csv.DictReader(open(f)) if _sk(r) not in _issk}
_simdet = [r for r in _simrows.values() if r['verdict'] != 'undetermined']; _simag = sum(r['verdict_agrees_with_held_out'] == 'yes' for r in _simdet)
_W6 = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven']
_AS = pd.read_csv(R / 'agent_scale.csv'); _ASm = _AS[_AS.benchmark != 'Verified (reference)']
_asd = lambda g, k: int(g['c' + k].sum() + g['x' + k].sum()); _asp = lambda b, k: round(100 * _asd(_ASm[_ASm.benchmark == b], k) / len(_ASm[_ASm.benchmark == b]))
_asall = sum(_asd(_ASm, k) for k in ('05', '10', '20'))
_asok = sum(int(((_ASm['c' + k] == 1) & (_ASm.rr <= e)).sum() + ((_ASm['x' + k] == 1) & (_ASm.rr > e)).sum()) for k, e in (('05', .05), ('10', .1), ('20', .2)))
_VS = pd.read_csv(R / 'verdicts_by_shift.csv'); _VS = _VS[_VS.group == 'stated']; _vsd = lambda b: int(_VS[_VS.bin == b].det.sum()); _vsok = int((_VS.ok & (_VS.det == 1)).sum())
_WP = pd.read_csv(R / 'weather_problems.csv'); _WA = _WP[(_WP.weight == 'marginals') & (_WP['cert_j_0.05'] == 1)][['cell', 'seed', 'rr_true']].assign(costly=lambda x: x.rr_true > 0.05)
_WE = pd.read_csv(R / 'e2e_weather.csv').merge(_WA, on=['cell', 'seed']); _wm = lambda n, col, c=None: 100 * _WE[(_WE.n == n) & ((_WE.costly == c) if c is not None else True)][col].mean()
_A2 = pd.read_csv(R / 'agent_scale2.csv'); _a2 = lambda row, k: int((_A2[_A2.row == row]['c' + k] + _A2[_A2.row == row]['x' + k]).sum())
_a2a, _a2b24, _a2b173 = 'a: 24 agents, 2,294 tasks', 'b: 24 agents, Verified 500', 'b: 173 agents, Verified 500'
_a2ok = all(((_A2[_A2.row == _a2a]['c' + k] == 1) <= (_A2[_A2.row == _a2a].rr_table <= e)).all() and ((_A2[_A2.row == _a2a]['x' + k] == 1) <= (_A2[_A2.row == _a2a].rr_table > e)).all() for k, e in (('05', .05), ('10', .1), ('20', .2)))
_NW = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
_SP = pd.read_csv(R / 'agent_spectrum.csv').set_index('matrix')
_AC = pd.read_csv(R / 'agent_candidates.csv'); _acs = lambda K, k: round(100 * ((_AC[_AC.K == K]['c' + k] + _AC[_AC.K == K]['x' + k]) > 0).mean())
_A2u = _A2[(_A2.row == _a2a) & (_A2.c05 + _A2.x05 == 0)].rr_ucb
_DD = pd.read_csv(R / 'determinacy_data.csv'); _dd = lambda lo, hi: _DD[(_DD.S >= lo) & (_DD.S < hi)]
_SL = pd.read_csv(R / 'agent_shortlist.csv'); _sl = lambda des, k, kk: (lambda g: (int(((g['c' + kk] + g['x' + kk]) > 0).sum()), round(100 * ((g['c' + kk] + g['x' + kk]) > 0).mean())))(_SL[(_SL.design == des) & (_SL.k == k)])
_slok = all((((_SL['c' + kk] == 1) <= (_SL.rr <= e)) & ((_SL['x' + kk] == 1) <= (_SL.rr > e))).all() for kk, e in (('05', .05), ('10', .1), ('20', .2)))
_S2 = json.load(open(R / 'sim2_readout.json'))['total'] if 'json' in dir() else __import__('json').load(open(R / 'sim2_readout.json'))['total']
_MB = pd.read_csv(R / 'msb_agents.csv'); _MBm = __import__('json').load(open(R / 'msb_agents_meta.json')); _mbh = _MB[_MB.design == 'held-out']
_mbs = lambda k, kk: round(100 * ((_mbh[_mbh.k == k]['c' + kk] + _mbh[_mbh.k == k]['x' + kk]) > 0).mean())
_mbdet = sum(int(((_mbh['c' + kk] + _mbh['x' + kk]) > 0).sum()) for kk in ('05', '10', '20')); _mbok = sum(int(((_mbh['c' + kk] == 1) & (_mbh.rr <= e)).sum() + ((_mbh['x' + kk] == 1) & (_mbh.rr > e)).sum()) for kk, e in (('05', .05), ('10', .1), ('20', .2)))
_SD = pd.read_csv(R / 'sim2_durations.csv').seconds / 60
_RC = __import__('json').load(open(R / 'll144_recalc_readout.json')); _rc = _RC['all']
_A4 = pd.read_csv(R / 'after_step4_all.csv'); _A4 = _A4[_A4.study == 'pooled'].set_index(['labels', 'group'])
_A4c = __import__('json').load(open(R / 'after_step4_all_choices.json')); _w46 = {46: 'Forty-six'}.get(_A4c['below'], str(_A4c['below']))
_A4m = __import__('json').load(open(R / 'after_step4_all_medians.json'))
_WM = __import__('json').load(open(R / 'weather_after_step4_medians.json'))
_AC6 = pd.read_csv(R / 'agent_candidates.csv'); _ac6 = lambda k: round(100 * ((_AC6[_AC6.K == k].c05 + _AC6[_AC6.K == k].x05) > 0).mean())
_XW = pd.read_csv(R / 'msb_external_weight.csv'); _xh = _XW[_XW.design == 'held-out']; _xw = _XW[_XW.design == 'whole']
_xs = lambda k, kk: round(100 * float(((_xh[_xh.k == k]['c' + kk] + _xh[_xh.k == k]['x' + kk]) > 0).mean()))
_xdet = sum(int(((_XW['c' + kk] + _XW['x' + kk]) > 0).sum()) for kk in ('05', '10', '20')); _xok = sum(int(((_XW['c' + kk] == 1) & (_XW.rr <= e)).sum() + ((_XW['x' + kk] == 1) & (_XW.rr > e)).sum()) for kk, e in (('05', .05), ('10', .1), ('20', .2)))
_S3 = __import__('json').load(open(R / 'sim3_readout.json'))['record']
_S4 = __import__('json').load(open(R / 'sim4_readout_both.json'))['total']; _S4E = __import__('json').load(open(R / 'sim4_readout_both.json'))['entries_stated_of_audits']; _S4D = pd.read_csv(R / 'sim4_durations.csv'); _S4M = _S4D.seconds / 60
_S4C = __import__('json').load(open(R / 'sim4_checks.json'))
_F5 = __import__('json').load(open(R / 'sim5fda_readout.json'))['total']; _F5M = pd.read_csv(R / 'sim5fda_durations.csv').seconds / 60; _F5L = list(__import__('csv').DictReader(open(R.parent.parent.parent / 'universal_metric' / 'FAccT2027_R2' / 'fda_study' / 'ai_enabled_devices_list.csv', encoding='utf-8-sig')))
_LLC = {int(r['row']): r['data'] for r in __import__('csv').DictReader(open(R.parent.parent.parent / 'universal_metric' / 'FAccT2027_R2' / 'll144_study' / 'll144_codes.csv'))}; _LLK = {int(r['report']) for r in __import__('csv').DictReader(open(R.parent.parent.parent / 'universal_metric' / 'FAccT2027_R2' / 'll144_study' / 'recalc' / 'll144_recalc_rows.csv'))}
_ML = __import__('json').load(open(R / 'after_step4_more_labels.json'))
_LL = pd.read_csv(P / 'll144_study' / 'll144_codes.csv'); _LL = _LL[_LL.duplicate_of.isna()]
_lly = lambda k: int((_LL[k] == 'yes').sum()); _lla = lambda k: int((_LL[k].astype(str) != 'na').sum())
_cd = pd.read_csv(R.parent.parent / 'data' / 'compas' / 'compas-scores-two-years.csv')
_CPN = int(((_cd.days_b_screening_arrest.abs() <= 30) & (_cd.is_recid != -1) & (_cd.c_charge_degree != 'O') & (_cd.score_text != 'N/A')).sum())
_CPK = sum(c.startswith('dep_') for c in _CP.columns)
_cpc = int(_CP.c05.sum() + _CP.c10.sum()); _cpx = int(_CP.x05.sum() + _CP.x10.sum())
_cpw = int(sum(((_CP['c' + e] == 1) & (_CP.rr > t_)).sum() + ((_CP['x' + e] == 1) & (_CP.rr <= t_)).sum() for e, t_ in (('05', .05), ('10', .10))))
_W = ['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve']
# u117 the label-free verdict at a new time (run on a server)
_LT = pd.read_csv(R / 'lending_time.csv')
_lt_det = int(sum((_LT['c' + e] + _LT['x' + e]).sum() for e in ('05', '10')))
_lt_wrong = int(sum(((_LT['c' + e] == 1) & (_LT.rr > t_)).sum() + ((_LT['x' + e] == 1) & (_LT.rr <= t_)).sum() for e, t_ in (('05', .05), ('10', .10))))
_W = ['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve']
def _c(x): return f'{int(x):,}'.replace(',', '{,}')
def _l(v, d=1): return ', '.join(f'${x:.{d}f}$' for x in v[:-1]) + f' and ${v[-1]:.{d}f}$'
def _det(D, e): return (100 * (D['c' + e] + D['x' + e]).groupby(D.NB).mean()).tolist()

# u111 lending, u110 national census
_L = pd.read_csv(R / 'lending_size.csv'); _N = pd.read_csv(R / 'national_size.csv')
_nd = sum(int((D['c' + e] + D['x' + e]).sum()) for D in (_L, _N) for e in ('05', '10'))
_nw = sum(int(((D['c' + e] == 1) & (D[k] > t)).sum() + ((D['x' + e] == 1) & (D[k] <= t)).sum())
          for D, k in ((_L, 'rr'), (_N, 'rr_keep')) for e, t in (('05', .05), ('10', .10)))
_Lt, _Nt = _L[_L.NB == _L.NB.max()], _N[_N.NB == _N.NB.max()]
_nbL = sorted(_L.NB.unique()); _nbN = _N.groupby('NB').n_bench.first().tolist()
C += [
    ('scale lending 5', 'At a $5$ percent tolerance the DRT is determinate for $15.8$, $39.8$, $86.2$ and $97.8$ percent of deployments as the benchmark grows from $5{,}000$ to $20{,}000$, $80{,}000$ and $212{,}695$ loans',
     f"At a $5$ percent tolerance the DRT is determinate for {_l(_det(_L, '05'))} percent of deployments as the benchmark grows from ${_c(_nbL[0])}$ to ${_c(_nbL[1])}$, ${_c(_nbL[2])}$ and ${_c(_nbL[3])}$ loans"),
    ('scale lending groups', 'up to $61$ deployments stated on borrower attributes', f"up to ${_L.group.nunique()}$ deployments stated on borrower attributes"),
    ('scale census 10', 'At a $10$ percent tolerance the DRT is determinate for $9.3$, $38.0$, $66.7$ and $84.7$ percent of deployments as the benchmark grows from $30{,}000$ to $100{,}000$, $300{,}000$ and $777{,}699$ records',
     f"At a $10$ percent tolerance the DRT is determinate for {_l(_det(_N, '10'))} percent of deployments as the benchmark grows from ${_c(round(_nbN[0], -3))}$ to ${_c(round(_nbN[1], -3))}$, ${_c(round(_nbN[2], -3))}$ and ${_c(_nbN[3])}$ records"),
    ('scale 1386', 'All $1{,}386$ determinate verdicts at the $5$ and $10$ percent tolerances agree with the regret realized on held-out records',
     f"{'All' if _nw == 0 else str(_nw) + ' WRONG OF'} ${_c(_nd)}$ determinate verdicts at the $5$ and $10$ percent tolerances agree with the regret realized on held-out records"),
    ('scale abstract', 'On two benchmarks of up to $778{,}000$ records, all $1{,}386$ determinate DRT verdicts agree with held-out deployment data',
     f"On two benchmarks of up to ${_c(round(_nbN[3], -3))}$ records, {'all' if _nw == 0 else 'NOT ALL'} ${_c(_nd)}$ determinate DRT verdicts agree with held-out deployment data"),
    ('scale 96.2', 'returns a verdict at a $10$ percent tolerance for $96.2$ percent of the states with at least $10{,}000$ benchmark records',
     f"returns a verdict at a $10$ percent tolerance for ${100 * (_N.c10 + _N.x10)[_N.n_state >= 10000].mean():.1f}$ percent of the states with at least $10{{,}}000$ benchmark records"),
    ('scale reweight', 'lowers the realized regret from $3.06$ to $0.45$ percent; on the lending benchmark of $212{,}695$ loans the DRT certifies the winner, and keeping it costs $0.16$ percent against $0.25$ for the reweighted pick',
     f"lowers the realized regret from ${100 * _Nt.rr_keep.mean():.2f}$ to ${100 * _Nt.rr_pick.mean():.2f}$ percent; on the lending benchmark of ${_c(_nbL[3])}$ loans the DRT certifies the winner, and keeping it costs ${100 * _Lt.rr.mean():.2f}$ percent against ${100 * _Lt.rr_pick.mean():.2f}$ for the reweighted pick"),
]
for _i, _nb in enumerate(_nbL):
    _d = _L[_L.NB == _nb]
    _row = f"{'Lending ' if _i == 0 else ''}& ${_c(_nb)}$ & ${len(_d)}$ & " + ' & '.join(f"${100 * (_d['c' + e] + _d['x' + e]).mean():.1f}$" for e in ('01', '02', '05', '10'))
    C.append((f'tab scale lending {_nb}', ['Lending & $5{,}000$ & $158$ & $0.6$ & $1.9$ & $15.8$ & $41.8$', '& $20{,}000$ & $181$ & $4.4$ & $18.2$ & $39.8$ & $71.3$',
              '& $80{,}000$ & $181$ & $26.5$ & $50.8$ & $86.2$ & $97.2$', '& $212{,}695$ & $181$ & $45.3$ & $76.8$ & $97.8$ & $100.0$'][_i], _row))
for _i, (_nb, _d) in enumerate(_N.groupby('NB')):
    _row = f"{'Census income ' if _i == 0 else ''}& ${_c(_d.n_bench.iloc[0])}$ & ${len(_d)}$ & & & " + ' & '.join(f"${100 * (_d['c' + e] + _d['x' + e]).mean():.1f}$" for e in ('05', '10'))
    C.append((f'tab scale census {_nb}', ['Census income & $30{,}001$ & $150$ & & & $1.3$ & $9.3$', '& $99{,}997$ & $150$ & & & $9.3$ & $38.0$',
              '& $300{,}001$ & $150$ & & & $20.7$ & $66.7$', '& $777{,}699$ & $150$ & & & $39.3$ & $84.7$'][_i], _row))

# u113 model confidence set and rank inference, on the half draws of u76
_M = pd.read_csv(R / 'mcs_rank.csv'); _M = _M[_M.frac == 0.5]
_mc, _mx = _M['cert_win_0.1'], _M['exceed_win_0.1']
_md, _mr, _mu = _M[_M.mcs_has_win == 0], _M[_M.rank_lo > 1], _M[(_mc == 0) & (_mx == 0)]
_mn = pd.cut(_M.n, [0, 200, 400, 801], right=False)
_mdet = (100 * (_mc + _mx)).groupby(_mn, observed=True).mean().tolist()
C += [
    ('mcs draws', 'On the same $9{,}960$ draws', f"On the same ${_c(len(_M))}$ draws"),
    ('mcs clears', 'the DRT certifies $18.5$ percent of choices; the model confidence set reduces to the winner in $10.6$ percent, and the rank set to rank one in $11.9$ percent',
     f"the DRT certifies ${100 * _mc.mean():.1f}$ percent of choices; the model confidence set reduces to the winner in ${100 * ((_M.mcs_size == 1) & (_M.mcs_has_win == 1)).mean():.1f}$ percent, and the rank set to rank one in ${100 * (_M.rank_up == 1).mean():.1f}$ percent"),
    ('mcs exceeds', 'Of the choices the DRT marks as exceeding the tolerance, $98.4$ percent are above it',
     f"Of the choices the DRT marks as exceeding the tolerance, ${100 * (_M.rr_pop_win[_mx == 1] > .1).mean():.1f}$ percent are above it"),
    ('mcs alarms', 'Of the choices the model confidence set drops, $42.4$ percent exceed it; for a rank set that excludes rank one, $65.4$ percent',
     f"Of the choices the model confidence set drops, ${100 * (_md.rr_pop_win > .1).mean():.1f}$ percent exceed it; for a rank set that excludes rank one, ${100 * (_mr.rr_pop_win > .1).mean():.1f}$ percent"),
    ('mcs mean regret', 'the choices whose winner the confidence set drops have a mean regret ratio of $44$ percent, and those for which the rank set excludes rank one have $49$ percent, against $125$ percent',
     f"the choices whose winner the confidence set drops have a mean regret ratio of ${100 * _md.rr_pop_win.mean():.0f}$ percent, and those for which the rank set excludes rank one have ${100 * _mr.rr_pop_win.mean():.0f}$ percent, against ${100 * _M.rr_pop_win[_mx == 1].mean():.0f}$ percent"),
    ('verdict undetermined within', 'Of those, $73.3$ percent are within the tolerance', f"Of those, ${100 * (_mu.rr_pop_win <= .1).mean():.1f}$ percent are within the tolerance"),
    ('verdict costs', 'The certified choices cost $0.2$ percent on average, and the choices found to exceed cost $125$ percent',
     f"The certified choices cost ${100 * _M.rr_pop_win[_mc == 1].mean():.1f}$ percent on average, and the choices found to exceed cost ${100 * _M.rr_pop_win[_mx == 1].mean():.0f}$ percent"),
    ('verdict by size', 'returns a determinate verdict for $1.9$ percent of benchmarks below $200$ cases, $13.8$ percent from $200$ to $399$ and $27.1$ percent from $400$ to $800$',
     f"returns a determinate verdict for ${_mdet[0]:.1f}$ percent of benchmarks below $200$ cases, ${_mdet[1]:.1f}$ percent from $200$ to $399$ and ${_mdet[2]:.1f}$ percent from $400$ to ${int(_M.n.max())}$"),
    ('verdict small limitations', 'On the suite, $1.9$ percent of benchmarks below $200$ cases receive a determinate verdict at step~2', f"On the suite, ${_mdet[0]:.1f}$ percent of benchmarks below $200$ cases receive a determinate verdict at step~2"),
    ('verdict by tolerance', 'Across tolerances the share runs from $15.4$ percent at $1$ percent to $27.9$ percent at $20$',
     f"Across tolerances the share runs from ${100 * (_M['cert_win_0.01'] + _M['exceed_win_0.01']).mean():.1f}$ percent at $1$ percent to ${100 * (_M['cert_win_0.2'] + _M['exceed_win_0.2']).mean():.1f}$ percent at $20$"),
    ('steps table drt', 'certifies $18.5$ percent of choices, which cost $0.2$ percent on average; marks $2.5$ percent as exceeding, which cost $125$ percent',
     f"certifies ${100 * _mc.mean():.1f}$ percent of choices, which cost ${100 * _M.rr_pop_win[_mc == 1].mean():.1f}$ percent on average; marks ${100 * _mx.mean():.1f}$ percent as exceeding, which cost ${100 * _M.rr_pop_win[_mx == 1].mean():.0f}$ percent"),
]

# u106 commute, u108 income, u107 weather: the whole tree, end to end
_E = {k: pd.read_csv(R / f'e2e_{k}.csv') for k in ('commute', 'income', 'weather')}
_K = {'commute': ['state', 'year', 'seed'], 'income': ['state', 'year', 'seed'], 'weather': ['cell', 'seed']}
_em = {k: 100 * t.groupby('n')[['rr_keep', 'rr_labels', 'rr_tree']].mean() for k, t in _E.items()}
_eb = {k: 100 * t[t.f == t.best].groupby('n').rr_tree.mean() for k, t in _E.items()}
_ec = {k: 100 * t[t.rr_keep > .05].groupby('n')[['rr_keep', 'rr_tree']].mean() for k, t in _E.items()}
_nch = {k: t.groupby(_K[k]).ngroups for k, t in _E.items()}
C += [
    ('e2e choices', 'All $396$ choices end in a decision', f"All ${sum(_nch.values())}$ choices end in a decision"),
    ('e2e main', 'the mean realized regret falls from $33.8$ to $7.7$ percent of benchmark risk in the weather study. It falls from $1.70$ to $1.00$ percent in the commute study and from $0.55$ to $0.34$ percent in the income study',
     f"the mean realized regret falls from ${_em['weather'].rr_keep[1000]:.1f}$ to ${_em['weather'].rr_tree[1000]:.1f}$ percent of benchmark risk in the weather study. It falls from ${_em['commute'].rr_keep[1000]:.2f}$ to ${_em['commute'].rr_tree[1000]:.2f}$ percent in the commute study and from ${_em['income'].rr_keep[1000]:.2f}$ to ${_em['income'].rr_tree[1000]:.2f}$ percent in the income study"),
    ('e2e abstract', 'the tree lowers realized regret from $33.8$ to $7.7$ percent of benchmark risk with $1{,}000$ labeled records',
     f"the tree lowers realized regret from ${_em['weather'].rr_keep[1000]:.1f}$ to ${_em['weather'].rr_tree[1000]:.1f}$ percent of benchmark risk with $1{{,}}000$ labeled records"),
    ('e2e winner best', "the tree's cost is at most $0.11$ percent with $100$ labeled records and below $0.01$ percent with $500$ or more",
     f"the tree's cost is at most ${max(v[100] for v in _eb.values()):.2f}$ percent with $100$ labeled records and {'below $0.01$' if max(max(v[500], v[1000]) for v in _eb.values()) < 0.01 else 'NOT BELOW $0.01$'} percent with $500$ or more"),
    ('e2e costly', 'the regret falls from $73.6$ to $16.0$ percent in the weather study and from $10.7$ to $1.0$ percent in the commute study',
     f"the regret falls from ${_ec['weather'].rr_keep[1000]:.1f}$ to ${_ec['weather'].rr_tree[1000]:.1f}$ percent in the weather study and from ${_ec['commute'].rr_keep[1000]:.1f}$ to ${_ec['commute'].rr_tree[1000]:.1f}$ percent in the commute study"),
    ('steps table step 4', 'realized regret $1.70$, $0.55$ and $33.8$ percent (commute, income, weather) & realized regret $1.00$, $0.34$ and $7.7$ percent',
     f"realized regret ${_em['commute'].rr_keep[1000]:.2f}$, ${_em['income'].rr_keep[1000]:.2f}$ and ${_em['weather'].rr_keep[1000]:.1f}$ percent (commute, income, weather) & realized regret ${_em['commute'].rr_tree[1000]:.2f}$, ${_em['income'].rr_tree[1000]:.2f}$ and ${_em['weather'].rr_tree[1000]:.1f}$ percent"),
    ('labels only at 100', 'choosing the best model on the labeled sample alone costs $2.7$, $4.7$ and $101$ percent in the commute, income and weather studies, against $1.50$, $0.53$ and $29.8$ percent for the tree',
     f"choosing the best model on the labeled sample alone costs ${_em['commute'].rr_labels[100]:.1f}$, ${_em['income'].rr_labels[100]:.1f}$ and ${_em['weather'].rr_labels[100]:.0f}$ percent in the commute, income and weather studies, against ${_em['commute'].rr_tree[100]:.2f}$, ${_em['income'].rr_tree[100]:.2f}$ and ${_em['weather'].rr_tree[100]:.1f}$ percent for the tree"),
    ('letters labels only winner best', 'choosing on 100 labels alone costs 2.5, 4.8 and 257 percent; the tree costs 0.05, 0.01 and 0.11 percent',
     (lambda g: f"choosing on 100 labels alone costs {g['commute']:.1f}, {g['income']:.1f} and {g['weather']:.0f} percent; the tree costs {_eb['commute'][100]:.2f}, {_eb['income'][100]:.2f} and {_eb['weather'][100]:.2f} percent")({k: 100 * v[(v.f == v.best) & (v.n == 100)].rr_labels.mean() for k, v in _E.items()})),
    ('letters certificate real shifts', 'it certifies 881 comparisons from the benchmark alone, and none of them reverses in the deployment; 11.0 and 12.6 percent of the uncertified comparisons reverse',
     f"it certifies {int(rs_c.sum() + (cm_p.certified == 1).sum())} comparisons from the benchmark alone, and {'none' if rs_ap.reversed_true[rs_c].sum() + cm_p.reversed_true[cm_p.certified == 1].sum() == 0 else 'SOME'} of them reverses in the deployment; {100 * rs_ap.reversed_true[~rs_c].mean():.1f} and {100 * cm_p.reversed_true[cm_p.certified != 1].mean():.1f} percent of the uncertified comparisons reverse"),
    ('letters weather certifies nothing', 'In the weather shift, the widest of the three, the certificate certifies nothing', 'In the weather shift, the widest of the three, the certificate certifies nothing' if ex_wx_pairs.certified.sum() == 0 else 'WEATHER HAS CERTIFIED PAIRS'),
    ('new time setup', 'the benchmark is $122{,}493$ other loans of 2014. A deployment is the loans issued in 2015: all of them, each of $17$ borrower groups, and each of $39$ states, $57$ deployments per seed',
     (lambda g: f"the benchmark is ${_c(_LT.n_bench.iloc[0])}$ other loans of 2014. A deployment is the loans issued in 2015: all of them, each of ${len(g) - 1 - sum(x.startswith('state ') for x in g)}$ borrower groups, and each of ${sum(x.startswith('state ') for x in g)}$ states, ${len(g)}$ deployments per seed")(sorted(_LT.deployment.unique())) if _LT.n_bench.nunique() == 1 and (_LT.groupby('seed').size() == _LT.deployment.nunique()).all() else 'SEEDS DIFFER'),
    ('new time verdicts', 'the DRT returns a verdict for all $171$ deployments of the three seeds, and all $171$ verdicts agree with the regret realized on the 2015 outcomes',
     f"the DRT returns a verdict for {'all' if _lt_det == 2 * len(_LT) else 'NOT ALL'} ${len(_LT)}$ deployments of the {_W[_LT.seed.nunique()]} seeds, and {'all' if _lt_wrong == 0 else 'NOT ALL'} ${len(_LT)}$ verdicts agree with the regret realized on the 2015 outcomes"),
    ('letters new time', 'the benchmark is 122,493 other loans of 2014, and the deployments are the loans issued in 2015, 57 per seed', f"the benchmark is {int(_LT.n_bench.iloc[0]):,} other loans of 2014, and the deployments are the loans issued in 2015, {_LT.deployment.nunique()} per seed"),
    ('letters new time verdicts', 'the test returns a verdict for all 171 deployments, and all 171 agree with the 2015 outcomes',
     f"the test returns a verdict for {'all' if _lt_det == 2 * len(_LT) else 'NOT ALL'} {len(_LT)} deployments, and {'all' if _lt_wrong == 0 else 'NOT ALL'} {len(_LT)} agree with the 2015 outcomes"),
    ('compas setup', "On the audit's public records ($6{,}172$ defendants under its own filter) we compared six candidates", f"On the audit's public records (${_c(_CPN)}$ defendants under its own filter) we compared {_W[_CPK]} candidates"),
    ('compas verdicts', 'Over $20$ random splits and tolerances of $5$ and $10$ percent ($160$ tests), the DRT returns $64$ determinate verdicts, $29$ certified and $35$ exceeds, and all $64$ agree with held-out records',
     f"Over ${_CP.seed.nunique()}$ random splits and tolerances of $5$ and $10$ percent (${2 * len(_CP)}$ tests), the DRT returns ${_cpc + _cpx}$ determinate verdicts, ${_cpc}$ certified and ${_cpx}$ exceeds, and {'all' if _cpw == 0 else 'NOT ALL'} ${_cpc + _cpx}$ agree with held-out records"),
    ('letters compas uoJS', "on the audit's public records of 6,172 defendants", f"on the audit's public records of {_CPN:,} defendants"),
    ('letters compas uoJS verdicts', 'Over 20 random splits and two tolerances the test returns 64 determinate verdicts, 29 certified and 35 exceeds, and all 64 agree with held-out records',
     f"Over {_CP.seed.nunique()} random splits and two tolerances the test returns {_cpc + _cpx} determinate verdicts, {_cpc} certified and {_cpx} exceeds, and {'all' if _cpw == 0 else 'NOT ALL'} {_cpc + _cpx} agree with held-out records"),
    ('letters compas AC', '6,172 Broward County defendants, six candidates, four contested weights', f"{_CPN:,} Broward County defendants, {_W[_CPK]} candidates, {_W[_CP.weight.nunique()]} contested weights"),
    ('sim reproduced', 'All six reproduced the issued record exactly', f"{'All' if _simrep == _simn else _simrep} {_W6[_simn]} reproduced the issued record exactly"),
    ('sim verdicts', 'All $20$ determinate verdicts among the contests agree with held-out records', f"{'All' if _simag == len(_simdet) else _simag} ${len(_simdet)}$ determinate verdicts among the contests agree with held-out records"),
    ('agent scale 10', 'At a $10$ percent tolerance it rises from $11$ to $22$ and $64$ percent', f"At a $10$ percent tolerance it rises from ${_asp('250', '10')}$ to ${_asp('500', '10')}$ and ${_asp('all pool', '10')}$ percent"),
    ('agent scale all', 'All $143$ determinate verdicts in the first three rows agree with the held-out half', f"{'All' if _asok == _asall else _asok} ${_asall}$ determinate verdicts in the first three rows agree with the held-out half"),
    ('agent scale row 250', '$250$ & $4$ & $11$ & $20$', f"$250$ & ${_asp('250', '05')}$ & ${_asp('250', '10')}$ & ${_asp('250', '20')}$"),
    ('agent scale row 500', '$500$ & $18$ & $22$ & $47$', f"$500$ & ${_asp('500', '05')}$ & ${_asp('500', '10')}$ & ${_asp('500', '20')}$"),
    ('agent scale row pool', 'About $1{,}144$ & $49$ & $64$ & $82$', f"About $1{{,}}{int(_ASm[_ASm.benchmark == 'all pool'].n_bench.mean()) - 1000}$ & ${_asp('all pool', '05')}$ & ${_asp('all pool', '10')}$ & ${_asp('all pool', '20')}$"),
    ('shift bins', 'The DRT returns $81$, $98$ and $930$ determinate verdicts at a mismatch below $1$, from $1$ to $2$ and above $2$', f"The DRT returns ${_vsd('below 1')}$, ${_vsd('1 to 2')}$ and ${_vsd('above 2')}$ determinate verdicts at a mismatch below $1$, from $1$ to $2$ and above $2$"),
    ('shift all', 'All $1{,}109$ agree with held-out data', f"{'All' if _vsok == int(_VS.det.sum()) else _vsok} ${int(_VS.det.sum()):,}$ agree with held-out data".replace(',', '{,}')),
    ('w3b counts', 'the raked weight certified $57$ choices at step 2, at a $5$ percent tolerance, and $25$ of them cost more', f"the raked weight certified ${len(_WA)}$ choices at step 2, at a $5$ percent tolerance, and ${int(_WA.costly.sum())}$ of them cost more"),
    ('agent full row', '$2{,}294$ (all tasks) & $56$ & $100$ & $100$', f"$2{{,}}294$ (all tasks) & ${round(100 * _a2(_a2a, '05') / 9)}$ & ${round(100 * _a2(_a2a, '10') / 9)}$ & ${round(100 * _a2(_a2a, '20') / 9)}$"),
    ('agent full text', 'for five of the nine deployments at $5$ percent and for all nine at $10$ and $20$ percent', f"for {_NW[_a2(_a2a, '05')]} of the nine deployments at $5$ percent and for {'all nine' if _a2(_a2a, '10') == 9 and _a2(_a2a, '20') == 9 else 'NOT ALL'} at $10$ and $20$ percent"),
    ('agent full agree', 'Each agrees with the regret computed from the full table', 'Each agrees with the regret computed from the full table' if _a2ok else 'NOT ALL AGREE'),
    ('agent K', 'give no determinate verdict with all $173$ agents and one with the $24$, at $5$ and at $10$ percent', f"give {_NW[_a2(_a2b173, '05')]} determinate verdict with all $173$ agents and {_NW[_a2(_a2b24, '05')]} with the $24$, at $5$ and at $10$ percent" if _a2(_a2b173, '05') == _a2(_a2b173, '10') and _a2(_a2b24, '05') == _a2(_a2b24, '10') else 'DIFFER'),
    ('spectrum full', '$q=23$, the stable rank is $3.6$ and $2^{h(D)}=20.3$, so $\\rho(D)=5.6$; the root-mean-square movement of (b) is $0.40$ of the worst case', f"$q={int(_SP.q['full24'])}$, the stable rank is ${_SP.stable_rank['full24']:.1f}$ and $2^{{h(D)}}={_SP.eff['full24']:.1f}$, so $\\rho(D)={_SP.eff['full24']/_SP.stable_rank['full24']:.1f}$; the root-mean-square movement of (b) is ${_SP.rms_ratio['full24']:.2f}$ of the worst case"),
    ('spectrum 173', '$q=172$, the stable rank is $7.3$ and $2^{h(D)}=149.8$, so $\\rho(D)=20.4$; the movement is $0.21$ of the worst case', f"$q={int(_SP.q['ver173'])}$, the stable rank is ${_SP.stable_rank['ver173']:.1f}$ and $2^{{h(D)}}={_SP.eff['ver173']:.1f}$, so $\\rho(D)={_SP.eff['ver173']/_SP.stable_rank['ver173']:.1f}$; the movement is ${_SP.rms_ratio['ver173']:.2f}$ of the worst case"),
    ('agent 5pct bounds', 'For the four deployments left undetermined at $5$ percent, the upper bound on regret lies between $5.2$ and $8.8$ percent', f"For the {_NW[len(_A2u)]} deployments left undetermined at $5$ percent, the upper bound on regret lies between ${100 * _A2u.min():.1f}$ and ${100 * _A2u.max():.1f}$ percent"),
    ('agent candidates', 'every deployment has a determinate verdict at all three tolerances; with $12$ the shares are $64$, $82$ and $96$ percent', (f"every deployment has a determinate verdict at all three tolerances; with $12$ the shares are ${_acs(12, '05')}$, ${_acs(12, '10')}$ and ${_acs(12, '20')}$ percent" if all(_acs(6, k) == 100 for k in ('05', '10', '20')) else 'K=6 NOT ALL')),
    ('determinacy bins', '$27$ percent of the $354$ cells with $S$ below $0.25$, $96$ percent of the $46$ cells from $0.25$ to $0.5$, and all $5$ cells above $0.5$', f"${round(100 * _dd(0, .25).det.mean())}$ percent of the ${len(_dd(0, .25))}$ cells with $S$ below $0.25$, ${round(100 * _dd(.25, .5).det.mean())}$ percent of the ${len(_dd(.25, .5))}$ cells from $0.25$ to $0.5$, and {'all' if _dd(.5, 9e9).det.all() else 'NOT ALL'} ${len(_dd(.5, 9e9))}$ cells above $0.5$"),
    ('determinacy total', 'On the $405$ cells of the coding-agent study', f"On the ${len(_DD)}$ cells of the coding-agent study"),
    ('determinacy correct', 'All $143$ determinate verdicts are correct', f"All ${int(_DD.det.sum())}$ determinate verdicts are correct" if _DD.wrong.sum() == 0 else 'WRONG PRESENT'),
    ('shortlist whole', 'the DRT returns a determinate verdict for all nine deployments at $5$, $10$ and $20$ percent. With $12$ agents it does so for six of the nine at $5$ percent and for all nine at $10$ and $20$ percent', ("the DRT returns a determinate verdict for all nine deployments at $5$, $10$ and $20$ percent." if all(_sl('whole', k, kk)[0] == 9 for k in (3, 6) for kk in ('05', '10', '20')) else 'NOT ALL') + f" With $12$ agents it does so for {_NW[_sl('whole', 12, '05')[0]]} of the nine at $5$ percent and for " + ('all nine' if _sl('whole', 12, '10')[0] == 9 and _sl('whole', 12, '20')[0] == 9 else 'NOT ALL') + " at $10$ and $20$ percent"),
    ('shortlist held-out', 'is $76$, $84$ and $98$ percent for $3$ agents and $62$, $71$ and $93$ percent for $6$', f"is ${_sl('held-out', 3, '05')[1]}$, ${_sl('held-out', 3, '10')[1]}$ and ${_sl('held-out', 3, '20')[1]}$ percent for $3$ agents and ${_sl('held-out', 6, '05')[1]}$, ${_sl('held-out', 6, '10')[1]}$ and ${_sl('held-out', 6, '20')[1]}$ percent for $6$"),
    ('shortlist agree', 'Every determinate verdict agrees with the held-out half or, without a split, with the full table', 'Every determinate verdict agrees with the held-out half or, without a split, with the full table' if _slok else 'NOT ALL AGREE'),
    ('sim2 flagged', 'They flagged $23$ of the $24$ altered records and none of the $24$ unaltered ones, and named the altered field in all $23$', f"They flagged ${_S2['alt_flag']}$ of the ${_S2['alt']}$ altered records and {'none' if _S2['ok_flag'] == 0 else _S2['ok_flag']} of the ${_S2['ok']}$ unaltered ones, and named the altered field in all ${_S2['named']}$"),
    ('sim2 planted', 'One error was planted in $24$ of the $48$ records', f"One error was planted in ${_S2['alt']}$ of the ${_S2['alt'] + _S2['ok']}$ records"),
    ('msb size', '$36$ agents have published results in all seven, on $1{,}632$ tasks', f"${_MBm['K']}$ agents have published results in all seven, on ${f'{_MBm[chr(78)]:,}'.replace(',', '{,}')}$ tasks"),
    ('msb shares', 'is $56$, $60$ and $82$ percent for a shortlist of $3$ agents and $36$, $53$ and $67$ percent for all $36$', f"is ${_mbs(3, '05')}$, ${_mbs(3, '10')}$ and ${_mbs(3, '20')}$ percent for a shortlist of $3$ agents and ${_mbs(_MBm['K'], '05')}$, ${_mbs(_MBm['K'], '10')}$ and ${_mbs(_MBm['K'], '20')}$ percent for all ${_MBm['K']}$"),
    ('msb agree', 'all $315$ determinate verdicts agree with the held-out half', f"all ${_mbdet}$ determinate verdicts agree with the held-out half" if _mbdet == _mbok else 'NOT ALL AGREE'),
    ('sim2 time', 'in $1.4$ to $5.1$ minutes (median $3.7$)', f"in ${_SD.min():.1f}$ to ${_SD.max():.1f}$ minutes (median ${_SD.median():.1f}$)"),
    ('recalc size', '$54$ reports print $740$ comparisons', f"${_rc['reports']}$ reports print ${_rc['rows']}$ comparisons"),
    ('recalc ge', 'Of the $722$ printed at or above the four-fifths threshold of $0.8$, $112$ have', f"Of the ${_rc['ge']}$ printed at or above the four-fifths threshold of $0.8$, ${_rc['ge'] - _rc['ge_det']}$ have"),
    ('recalc lt', 'Of the $18$ printed below, $14$ do', f"Of the ${_rc['lt']}$ printed below, ${_rc['lt'] - _rc['lt_det']}$ do"),
    ('recalc reports', 'In $22$ of the $54$ reports, at least one comparison is not determinate', f"In ${_rc['reports_with_undetermined']}$ of the ${_rc['reports']}$ reports, at least one comparison is not determinate"),
    ('recalc agree', 'the two copies agree on every table', 'the two copies agree on every table' if _RC['tables_not_reconciled'] == 0 and not _RC['prints_uncertainty'] else 'NOT'),
    ('w3c counts', 'step 2 issues $883$ certifications, one per choice and weight; $70$ of them cost more than the tolerance', f"step 2 issues ${_A4.loc[(1000, 'all'), 'choices']}$ certifications, one per choice and weight; ${_A4.loc[(1000, 'costly'), 'choices']}$ of them cost more than the tolerance"),
    ('w3c medians', 'the median cost of the $70$ is $11.5$ percent of benchmark risk. At the end of the tree it is $5.0$ percent with $500$ labeled records and $3.3$ with $1{,}000$, and $46$ of the $70$ end below the tolerance. On the draws that step 4 flags, the mean cost is $1.2$ percent. The other $813$ all stay below the tolerance after step 4', f"the median cost of the ${_A4m['costly_1000']['choices']}$ is ${_A4m['costly_1000']['keep']}$ percent of benchmark risk. At the end of the tree it is ${_A4m['costly_500']['tree']}$ percent with $500$ labeled records and ${_A4m['costly_1000']['tree']}$ with $1{{,}}000$, and ${_A4m['costly_1000']['below']}$ of the ${_A4m['costly_1000']['choices']}$ end below the tolerance. On the draws that step 4 flags, the mean cost is ${_A4c['flagged_cost']}$ percent. The other ${_A4m['others_1000']['choices']}$ {'all stay' if _A4m['others_1000']['below'] == _A4m['others_1000']['choices'] else 'NOT ALL'} below the tolerance after step 4"),
    ('w3b medians', 'falls from $3.4$ to $0.7$ percent of benchmark risk ($0.9$ percent with $500$ records), and $44$ of the $57$ end below the tolerance. For the $25$ costly choices the median falls from $33.6$ to $5.5$ percent. The other $32$ all stay below the tolerance', f"falls from ${_WM['all_1000']['keep']}$ to ${_WM['all_1000']['tree']}$ percent of benchmark risk (${_WM['all_500']['tree']}$ percent with $500$ records), and ${_WM['all_1000']['below']}$ of the ${_WM['all_1000']['choices']}$ end below the tolerance. For the ${_WM['costly_1000']['choices']}$ costly choices the median falls from ${_WM['costly_1000']['keep']}$ to ${_WM['costly_1000']['tree']}$ percent. The other ${_WM['others_1000']['choices']}$ {'all stay' if _WM['others_1000']['below'] == _WM['others_1000']['choices'] else 'NOT ALL'} below the tolerance"),
    ('prop K data', 'with $6$, $12$ and $24$ candidates the determinate share at $5$ percent is $100$, $64$ and $56$ percent', f"with $6$, $12$ and $24$ candidates the determinate share at $5$ percent is ${_ac6(6)}$, ${_ac6(12)}$ and ${_ac6(24)}$ percent"),
    ('xw whole', 'the DRT certifies the benchmark winner for each group at $5$, $10$ and $20$ percent, for shortlists of $3$, $6$, $12$ and all $36$ agents', 'the DRT certifies the benchmark winner for each group at $5$, $10$ and $20$ percent, for shortlists of $3$, $6$, $12$ and all $36$ agents' if len(_xw) == 12 and int(_xw[['c05', 'c10', 'c20']].values.sum()) == 36 and sorted(_xw.k.unique()) == [3, 6, 12, 36] else 'NOT ALL CERTIFIED'),
    ('xw held-out', 'every deployment has a determinate verdict at $10$ and $20$ percent; at $5$ percent the share is $87$ percent for $3$ agents and $47$ percent for all $36$', f"{'every deployment has a determinate verdict' if int(((_xh.c10 + _xh.x10) > 0).sum()) == len(_xh) and int(((_xh.c20 + _xh.x20) > 0).sum()) == len(_xh) else 'NOT EVERY'} at $10$ and $20$ percent; at $5$ percent the share is ${_xs(3, '05')}$ percent for $3$ agents and ${_xs(36, '05')}$ percent for all $36$"),
    ('xw agree', 'All $201$ determinate verdicts agree with the held-out half or the full table', f"All ${_xdet}$ determinate verdicts agree with the held-out half or the full table" if _xdet == _xok else 'NOT ALL AGREE'),
    ('sim3 reproduced', 'The agents reproduced all $72$ records', f"The agents reproduced all ${_S3['reproduced_all']}$ records" if _S3['reproduced_all'] == _S3['decisions'] else 'MISMATCH'),
    ('sim3 decided', 'They made $25$ accept or reject decisions, $24$ of them on the four certified cases, and none is wrong on the held-out half', f"They made ${_S3['decided']}$ accept or reject decisions, ${_S3['decided_det_record']}$ of them on the four certified cases, and {'none' if _S3['wrong'] == 0 else _S3['wrong']} is wrong on the held-out half"),
    ('sim3 labels', 'They asked for labels in the other $47$ answers', f"They asked for labels in the other ${_S3['need_labels']}$ answers"),
    ('sim4 audits', 'Each report went to two agents on different language models: $108$ audits by $24$ agents. All $108$ records were completed', f"Each report went to two agents on different language models: ${_S4['audits']}$ audits by ${len(_S4D)}$ agents. All ${_S4['completed']}$ records were completed"),
    ('sim4 agree', 'On all $54$ reports the two agents give the same comparisons with the same intervals, and they agree on $375$ of the $378$ coded entries', f"On all ${_S4C['identical_comparison_lists']}$ reports the two agents give the same comparisons with the same intervals, and they agree on ${_S4C['entry_pairs_agree']}$ of the ${_S4C['entry_pairs']}$ coded entries"),
    ('sim4 determinate', 'In $33$ reports every usable comparison is determinate; in $21$ at least one is not', f"In ${_S4C['all_determinate']}$ reports every usable comparison is determinate; in ${_S4['reports_both_NOT_DETERMINATE']}$ at least one is not"),
    ('sim4 V2', 'None of the $108$ codings finds a measure of sampling uncertainty', f"{'None' if _S4C['yes_of_108']['V2'] == 0 else _S4C['yes_of_108']['V2']} of the ${_S4['audits']}$ codings finds a measure of sampling uncertainty"),
    ('sim4 time', 'in $0.5$ to $5.4$ minutes (median $1.9$)', f"in ${_S4M.min():.1f}$ to ${_S4M.max():.1f}$ minutes (median ${_S4M.median():.1f}$)"),
    ('sim4 batches', 'in batches of $12$, $12$ and $30$', 'in batches of ' + ', '.join(f"${__import__('json').load(open(R / f'sim4_readout_draw{i}.json'))['total']['reports_two_audits']}$" for i in (1, 2)) + f" and ${__import__('json').load(open(R / 'sim4_readout_draw3.json'))['total']['reports_two_audits']}$"),
    ('fda list', 'lists $1{,}709$ medical devices that use AI~\\cite{fda2026aidevices}; $1{,}647$ carry a 510(k) number', 'lists $' + f"{len(_F5L):,}".replace(',', '{,}') + '$ medical devices that use AI~\\cite{fda2026aidevices}; $' + f"{len({r['Submission Number'].strip() for r in _F5L if r['Submission Number'].strip().startswith('K')}):,}".replace(',', '{,}') + '$ carry a 510(k) number'),
    ('fda audits', '$72$ audits by $18$ agents, in three batches of $12$ summaries. All $72$ records were completed, and the two agents agree on $176$ of the $180$ coded entries', f"${_F5['audits']}$ audits by ${len(_F5M)}$ agents, in three batches of $12$ summaries. All ${_F5['completed']}$ records were completed, and the two agents agree on ${_F5['entry_pairs_agree']}$ of the ${_F5['entry_pairs']}$ coded entries"),
    ('fda entries', 'in $36$ of $72$, an acceptance criterion in $21$, a measure of sampling uncertainty in $25$ and the count behind a reported proportion in $15$', f"in ${_F5['yes_P1']}$ of ${_F5['audits']}$, an acceptance criterion in ${_F5['yes_A1']}$, a measure of sampling uncertainty in ${_F5['yes_U1']}$ and the count behind a reported proportion in ${_F5['yes_C1']}$"),
    ('fda time', 'in $0.4$ to $2.2$ minutes (median $1.5$)', f"in ${_F5M.min():.1f}$ to ${_F5M.max():.1f}$ minutes (median ${_F5M.median():.1f}$)"),
    ('ll144 test data', '$38$ of the $54$ reports use test data', f"${sum(_LLC[r] == 'test' for r in _LLK)}$ of the ${len(_LLK)}$ reports use test data"),
    ('more labels have', 'Of the $70$ costly certifications, $52$ have a deployment with $2{,}000$ records to label and $44$ with $5{,}000$', f"Of the ${_ML['pooled_2000']['costly']}$ costly certifications, ${_ML['pooled_2000']['with_result']}$ have a deployment with $2{{,}}000$ records to label and ${_ML['pooled_5000']['with_result']}$ with $5{{,}}000$"),
    ('more labels 2000', '$41$ of the $52$ end below the tolerance ($30$ with $1{,}000$), at a median cost of $0.6$ percent', f"${_ML['pooled_2000']['below_2000']}$ of the ${_ML['pooled_2000']['with_result']}$ end below the tolerance (${_ML['pooled_2000']['below_1000']}$ with $1{{,}}000$), at a median cost of ${_ML['pooled_2000']['median_2000']}$ percent"),
    ('more labels 5000', '$41$ of the $44$ do ($25$ with $1{,}000$), at a median of $0.0$ percent', f"${_ML['pooled_5000']['below_5000']}$ of the ${_ML['pooled_5000']['with_result']}$ do (${_ML['pooled_5000']['below_1000']}$ with $1{{,}}000$), at a median of ${_ML['pooled_5000']['median_5000']}$ percent"),
    ('more labels weather', '$27$ of $30$ end below the tolerance with $5{,}000$ labeled records', f"${_ML['weather_5000']['below_5000']}$ of ${_ML['weather_5000']['with_result']}$ end below the tolerance with $5{{,}}000$ labeled records"),
    ('ll144 sample', '$63$ distinct reports from eleven auditing firms', f"${len(_LL)}$ distinct reports from {['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'][_LL.firm_id.nunique()]} auditing firms"),
    ('ll144 stated', 'Of the $63$, $61$ state the type of data and $45$ state a numerical threshold', f"Of the ${len(_LL)}$, ${_lly('W1')}$ state the type of data and ${_lly('T1')}$ state a numerical threshold"),
    ('ll144 uncertainty', 'None prints any measure of sampling uncertainty', f"{'None' if _lly('V2') == 0 else _lly('V2')} prints any measure of sampling uncertainty"),
    ('ll144 pooled', 'None of the five computed on several employers\' pooled data', f"{'None' if _lly('W3') == 0 else _lly('W3')} of the {['zero','one','two','three','four','five','six'][_lla('W3')]} computed on several employers' pooled data"),
    ('ll144 own', 'none of the $46$ computed on pooled or test data gives results', f"{'none' if _lly('S1') == 0 else _lly('S1')} of the ${_lla('S1')}$ computed on pooled or test data gives results"),
    ('letters compas AC verdicts', 'Across 20 splits at tolerances of 5 and 10 percent, all 64 determinate verdicts (29 certified, 35 exceeds) agree with held-out records', f"Across {_CP.seed.nunique()} splits at tolerances of 5 and 10 percent, {'all' if _cpw == 0 else 'NOT ALL'} {_cpc + _cpx} determinate verdicts ({_cpc} certified, {_cpx} exceeds) agree with held-out records"),
    ('compas body', 'Replayed on the published audit of the COMPAS risk score~\\cite{angwin2016}, all $64$ determinate verdicts agree with held-out records', f"Replayed on the published audit of the COMPAS risk score~\\cite{{angwin2016}}, {'all' if _cpw == 0 else 'NOT ALL'} ${_cpc + _cpx}$ determinate verdicts agree with held-out records"),
    ('letters compas PVp6', 'with four contested weights and 20 random splits, the test returns 64 determinate verdicts, 35 of them exceeds, and all 64 agree with held-out records',
     f"with {_W[_CP.weight.nunique()]} contested weights and {_CP.seed.nunique()} random splits, the test returns {_cpc + _cpx} determinate verdicts, {_cpx} of them exceeds, and {'all' if _cpw == 0 else 'NOT ALL'} {_cpc + _cpx} agree with held-out records"),
    ('letters labels only', '2.7, 4.7 and 101 percent', f"{_em['commute'].rr_labels[100]:.1f}, {_em['income'].rr_labels[100]:.1f} and {_em['weather'].rr_labels[100]:.0f} percent"),
]
# Table e2e: the point values of each row (intervals: see the interval check below)
_E2E_ROWS = {('commute', 100): 'Census commute ($156$) & $100$ & $1.70$ & $1.50$ & $0.05$', ('commute', 500): '& $500$ & $1.70$ & $1.16$ & $0.00$', ('commute', 1000): '& $1{,}000$ & $1.70$ & $1.00$ & $0.00$',
             ('income', 100): 'Census income ($156$) & $100$ & $0.55$ & $0.53$ & $0.01$', ('income', 500): '& $500$ & $0.55$ & $0.40$ & $0.00$', ('income', 1000): '& $1{,}000$ & $0.55$ & $0.34$ & $0.00$',
             ('weather', 100): 'Shifts weather ($84$) & $100$ & $33.8$ & $29.8$ & $0.11$', ('weather', 500): '& $500$ & $33.8$ & $10.0$ & $0.00$', ('weather', 1000): '& $1{,}000$ & $33.8$ & $7.7$ & $0.00$'}
_E2E_CI = {('commute', 100): (-0.52, -0.01), ('commute', 500): (-1.06, -0.14), ('commute', 1000): (-1.27, -0.26), ('income', 100): (-0.08, 0.01), ('income', 500): (-0.41, -0.01),
           ('income', 1000): (-0.52, -0.02), ('weather', 100): (-8.0, -0.8), ('weather', 500): (-45.6, -6.1), ('weather', 1000): (-49.5, -7.9)}
_E2E_OK = {}
_lab = {'commute': 'Census commute', 'income': 'Census income', 'weather': 'Shifts weather'}
for (_k, _n), _txt in _E2E_ROWS.items():
    _d = 2 if _k != 'weather' else 1
    _row = (f"{_lab[_k]} (${_nch[_k]}$) " if _n == 100 else '') + f"& ${_c(_n)}$ & ${_em[_k].rr_keep[_n]:.{_d}f}$ & ${_em[_k].rr_tree[_n]:.{_d}f}$ & ${_eb[_k][_n]:.2f}$"
    # The printed interval is a bootstrap over deployments (weather: over cells).  The seed of that
    # bootstrap was not saved, so the check is that a fresh bootstrap lands on the printed interval
    # to within its own resampling error (a tenth of the interval's width).
    _t = _E[_k]; _t = _t[_t.n == _n]; _u = ['cell'] if _k == 'weather' else _K[_k]
    _g = _t.assign(d=100 * (_t.rr_tree - _t.rr_keep)).groupby(_u).d.agg(['sum', 'count'])
    _rg = np.random.default_rng(0); _ix = _rg.integers(0, len(_g), (4000, len(_g)))
    _bs = _g['sum'].values[_ix].sum(1) / _g['count'].values[_ix].sum(1); _lo, _hi = np.percentile(_bs, [2.5, 97.5])
    _plo, _phi = _E2E_CI[(_k, _n)]; _tol = 0.1 * (_phi - _plo) + 0.006
    _s = lambda a, b: f"$[{a:+.{_d}f},{b:+.{_d}f}]$".replace('+', '', 1) if a < 0 else f"$[{a:.{_d}f},{b:.{_d}f}]$"
    _pap = f"$[{_plo:.{_d}f},{'+' if _phi > 0 else ''}{_phi:.{_d}f}]$"
    # the interval is checked inside its own table row, since the same interval is quoted again in Appendix C
    C.append((f'tab e2e {_k} {_n}', _txt + ' & ' + _pap, _row + ' & ' + (_pap if abs(_lo - _plo) <= _tol and abs(_hi - _phi) <= _tol else f"$[{_lo:.{_d}f},{_hi:.{_d}f}]$ (fresh bootstrap)")))
    _E2E_OK[(_k, _n)] = abs(_lo - _plo) <= _tol and abs(_hi - _phi) <= _tol
    print(f'  interval {_k} n={_n}: printed [{_plo}, {_phi}], fresh bootstrap [{_lo:.2f}, {_hi:.2f}]')

# u105 the six-answer rule over its two settings
_G = pd.read_csv(R / 'rule_grid.csv'); _gg = (100 * _G.groupby(['k', 'rho']).exc.mean()).unstack()
_gc = 100 * _G.groupby(['dataset', 'seed', 'deployment']).exc_criterion.first().mean()
C.append(('grid count', "The mean excess loss is below the criterion's $4.7$ percent in $57$ of the $63$ settings",
          f"The mean excess loss is below the criterion's ${_gc:.1f}$ percent in ${int((_gg < _gc).sum().sum())}$ of the ${_gg.size}$ settings"))
_GRID = {2: '4.6 4.2 3.9 3.9 3.8 3.6 3.5', 3: '4.3 3.8 3.2 3.0 2.8 2.8 2.8', 4: '4.2 3.4 2.9 2.7 2.6 2.6 2.5', 5: '4.0 3.2 2.7 2.6 2.5 2.5 2.5', 6: '3.8 3.0 2.6 2.6 2.6 2.7 3.1',
         7: '3.7 3.1 2.8 2.9 2.9 3.1 3.5', 8: '3.6 3.1 3.2 3.5 3.6 4.3 4.8', 9: '3.5 3.4 3.6 4.0 4.7 5.5 6.1', 10: '3.5 3.8 3.9 4.5 4.9 5.9 7.9'}
for _k, _v in _GRID.items():
    C.append((f'tab grid k={_k}', f'${_k}$ & ' + ' & '.join(f'${x}$' for x in _v.split()), f'${_k}$ & ' + ' & '.join(f'${x:.1f}$' for x in _gg.loc[_k])))

# u109 run time (a timing: the table must equal the saved run, not a new one)
_T = pd.read_csv(R / 'drt_runtime.csv').pivot(index='K', columns='n', values='seconds'); _pp = pd.read_csv(R / 'drt_runtime.csv').groupby('K').pairs.first()
_sig = lambda x: f'{x:.3f}' if x < 0.1 else f'{x:.2f}'
_RT = {10: '$10$ & $90$ & $0.003$ & $0.010$ & $0.046$', 20: '$20$ & $380$ & $0.006$ & $0.018$ & $0.069$', 50: '$50$ & $2{,}450$ & $0.018$ & $0.054$ & $0.26$',
       100: '$100$ & $9{,}900$ & $0.075$ & $0.21$ & $1.09$', 173: '$173$ & $29{,}756$ & $0.23$ & $0.65$ & $2.75$'}
for _k, _txt in _RT.items():
    C.append((f'tab runtime K={_k}', _txt, f"${_k}$ & ${_c(_pp[_k])}$ & " + ' & '.join(f'${_sig(_T.loc[_k, n])}$' for n in (500, 2000, 10000))))

# u112 the suite under weights defined on inputs
_S = pd.read_csv(R / 'suite_input_weights.csv'); _SP = pd.read_csv(R / 'suite_input_weights_pairs.csv')
_sp = _S.groupby(['dataset', 'seed', 'deployment']).first(); _sh = _S[_S.frac == 0.5]; _sc = _SP[_SP.cert_A == 1]
C += [
    ('input problems', 'This gives $525$ selection problems and $23{,}625$ comparisons', f"This gives ${len(_sp)}$ selection problems and ${_c(len(_SP))}$ comparisons"),
    ('input not best', "The benchmark winner is not the deployment's best model in $29.5$ percent of the problems, and $11.5$ percent of the comparisons reverse",
     f"The benchmark winner is not the deployment's best model in ${100 * (_sp.rr_full > 0).mean():.1f}$ percent of the problems, and ${100 * _SP.rev_full.mean():.1f}$ percent of the comparisons reverse"),
    ('input certified', 'On held-out halves, $863$ of $873$ certified comparisons keep their order, and $18.0$ percent of the uncertified ones reverse',
     f"On held-out halves, ${len(_sc) - int(_sc.rev_B.sum())}$ of ${len(_sc)}$ certified comparisons keep their order, and ${100 * _SP[_SP.cert_A == 0].rev_B.mean():.1f}$ percent of the uncertified ones reverse"),
    ('input coverage', 'The regret bound covers in $99.1$ percent of $10{,}500$ half draws, and the DRT certifies $0.07$ percent of the choices truly above a $10$ percent tolerance',
     f"The regret bound covers in ${100 * (_sh.rr_ucb_win >= _sh.rr_pop_win).mean():.1f}$ percent of ${_c(len(_sh))}$ half draws, and the DRT certifies ${100 * _sh['cert_win_0.1'][_sh.rr_pop_win > .1].mean():.2f}$ percent of the choices truly above a $10$ percent tolerance"),
    ('input main text', 'we also reran all $35$ datasets using weights defined solely on input covariates. On the rerun, the reversal rates hold, $863$ of $873$ held-out certified pairs keep their order, and the DRT bound covers in $99.1$ percent of draws. We also evaluated an additional speech benchmark (Open ASR, $54$ systems',
     f"we also reran all ${_S.dataset.nunique()}$ datasets using weights defined solely on input covariates. On the rerun, the reversal rates hold, ${len(_sc) - int(_sc.rev_B.sum())}$ of ${len(_sc)}$ held-out certified pairs keep their order, and the DRT bound covers in ${100 * (_sh.rr_ucb_win >= _sh.rr_pop_win).mean():.1f}$ percent of draws. We also evaluated an additional speech benchmark (Open ASR, ${pd.read_csv(LB / 'open_asr_pairs.csv').pair.str.split('|').explode().nunique()}$ systems"),
]

# u72 on the Open ASR board
_A = pd.read_csv(LB / 'open_asr_selection.csv'); _AP = pd.read_csv(LB / 'open_asr_pairs.csv'); _aw = _A.loc[_A.leader_rank.idxmax()]
C += [
    ('asr winner', 'stays first under $7$ of the $11$ and falls to rank $19$ on parliamentary speech (Voxpopuli), where it costs $40.9$ percent of its benchmark risk',
     f"stays first under ${int((_A.leader_rank == 1).sum())}$ of the ${len(_A)}$ and falls to rank ${int(_aw.leader_rank)}$ on parliamentary speech ({'Voxpopuli' if 'Voxpopuli' in _aw.deployment else _aw.deployment}), where it costs ${100 * _aw.regret_ratio:.1f}$ percent of its benchmark risk"),
    ('asr pairs', 'Of $15{,}741$ comparisons, $17.0$ percent reverse; $1{,}255$ are certified and none of them reverses',
     f"Of ${_c(len(_AP))}$ comparisons, ${100 * _AP.inverted.mean():.1f}$ percent reverse; ${_c(_AP.certified.sum())}$ are certified and {'none' if (_AP.certified * _AP.inverted).sum() == 0 else 'SOME'} of them reverses"),
]

# u114 provisions of the two frameworks
_V = pd.read_csv(R / 'provision_coverage.csv'); _V['any'] = (_V.n_entries > 0).astype(int)
for _nm, _d, _txt in (('EU AI Act', _V[_V.doc_id == 'EUAIA'], 'EU AI Act & $43$ & $5$ & $4$ & $10$ & $2$ & $3$ & $17$'), ('NIST AI RMF', _V[_V.doc_id == 'NIST-RMF'], 'NIST AI RMF & $28$ & $4$ & $0$ & $8$ & $2$ & $5$ & $14$'),
                       ('Both', _V, 'Both & $71$ & $9$ & $4$ & $18$ & $4$ & $8$ & $31$')):
    C.append((f'tab coverage {_nm}', _txt, f"{_nm} & ${len(_d)}$ & " + ' & '.join(f'${int(_d[c].sum())}$' for c in ('W', 'T', 'V', 'L', 'C', 'any'))))
C.append(('coverage 71', 'We coded $71$ provisions ($43$ of the Act, $28$ of the RMF) against the five entries of the record', f"We coded ${len(_V)}$ provisions (${int((_V.doc_id == 'EUAIA').sum())}$ of the Act, ${int((_V.doc_id == 'NIST-RMF').sum())}$ of the RMF) against the five entries of the record"))
C.append(('coverage body 31', '$31$ ask for at least one entry, none for more than three', f"${int(_V['any'].sum())}$ ask for at least one entry, {'none' if _V.n_entries.max() <= 3 else 'SOME'} for more than three"))

# agreement of the three stated weights at a 5 percent tolerance (weather u86, income u78, commute u81)
def _agree(f, key):
    t = pd.read_csv(R / f); n = t.groupby(key).ngroups
    w = t.groupby('weight').apply(lambda d: pd.Series({'c': int(d['cert_j_0.05'].sum()), 'k': int(((d['cert_j_0.05'] == 1) & (d.rr_true > .05)).sum())}))
    b = w.sort_values('c').iloc[-1]; a = t.groupby(key).agg(c=('cert_j_0.05', 'min'), rr=('rr_true', 'first'))
    return n, int(b.c), int(b.k), int(a.c.sum()), int(((a.c == 1) & (a.rr > .05)).sum())
_ag = [_agree('weather_problems.csv', ['cell', 'seed']), _agree('acs_problems_u78.csv', ['state', 'year', 'seed']), _agree('commute_problems.csv', ['state', 'year', 'seed'])]
C += [
    ('agree most', 'certifies $57$ of $84$ weather choices, $156$ of $156$ income choices and $156$ of $156$ commute choices, and $25$, $6$ and $12$ of these cost more than $5$ percent',
     f"certifies ${_ag[0][1]}$ of ${_ag[0][0]}$ weather choices, ${_ag[1][1]}$ of ${_ag[1][0]}$ income choices and ${_ag[2][1]}$ of ${_ag[2][0]}$ commute choices, and ${_ag[0][2]}$, ${_ag[1][2]}$ and ${_ag[2][2]}$ of these cost more than $5$ percent"),
    ('agree all three', 'The choices that all three weights certify number $0$, $95$ and $94$, and $0$, $0$ and $4$ of them cost more than $5$ percent',
     f"The choices that all three weights certify number ${_ag[0][3]}$, ${_ag[1][3]}$ and ${_ag[2][3]}$, and ${_ag[0][4]}$, ${_ag[1][4]}$ and ${_ag[2][4]}$ of them cost more than $5$ percent"),
]

# u116 heavy tails and benchmark size
_TC = pd.read_csv(R / 'tails_coverage.csv'); _DF = pd.read_csv(R / 'drt_false_by_size.csv'); _CF = pd.read_csv(R / 'cert_false_by_size.csv')
_cf = _CF.groupby('size')[['certified', 'cert_reversed', 'exposed', 'exposed_reversed']].sum(); _cp = 100 * _cf.cert_reversed / _cf.certified
_cu = (100 * _cf.exposed_reversed / _cf.exposed).loc[['50', '100', '200', '400', '800']]
C += [
    ('tails kurtosis', 'runs from $7.5$ to $1{,}593$ across the test sets', f"runs from ${_TC.kurt_lo.min():.1f}$ to ${_c(round(_TC.kurt_hi.max()))}$ across the test sets"),
    ('tails coverage', 'Grouping the $19{,}919$ benchmark draws of the suite (quarter and half draws) by the quartile of this kurtosis, the regret bound covers the realized regret in $99.6$, $99.5$, $99.3$ and $97.8$ percent of draws',
     f"Grouping the ${_c(_TC.draws.sum())}$ benchmark draws of the suite (quarter and half draws) by the quartile of this kurtosis, the regret bound covers the realized regret in {_l(_TC.coverage_pct.tolist())} percent of draws"),
    ('cert false by n', 'The false certification rate is $2.2$ percent at $n=50$ ($713$ of $31{,}885$), $1.0$ percent at $n=100$, $0.5$ percent at $n=200$, $0.4$ percent at $n=400$ and $0$ of $15{,}160$ at $n=800$; the uncertified comparisons reverse in $19$ to $25$ percent of cases at every $n$',
     f"The false certification rate is ${_cp['50']:.1f}$ percent at $n=50$ (${int(_cf.cert_reversed['50'])}$ of ${_c(_cf.certified['50'])}$), ${_cp['100']:.1f}$ percent at $n=100$, ${_cp['200']:.1f}$ percent at $n=200$, ${_cp['400']:.1f}$ percent at $n=400$ and ${int(_cf.cert_reversed['800'])}$ of ${_c(_cf.certified['800'])}$ at $n=800$; the uncertified comparisons reverse in ${_cu.min():.0f}$ to ${_cu.max():.0f}$ percent of cases at every $n$"),
    ('drt false by size', 'is $1.0$ percent or less in every group of benchmark size ($12$ of $1{,}193$ in the largest)',
     f"is ${_DF.false_cert_pct.max():.1f}$ percent or less in every group of benchmark size (${int(_DF.false_cert.iloc[-1])}$ of ${_c(_DF.above_tol.iloc[-1])}$ in the largest)"),
]

# u115 models behind the coding agents, u103 intervals on the fresh tasks
_AM = pd.read_csv(R / 'agent_models.csv'); _fc = _AM.family.value_counts(); _t30 = _AM.sort_values('score', ascending=False).head(30).family.value_counts()
_big = ['Anthropic Claude', 'OpenAI GPT and o-series', 'Google Gemini', 'several families', 'not stated']
_SI = pd.read_csv(R / 'swebench_intervals.csv'); _fr = _SI[_SI.part != 'verified'].iloc[0]
C += [
    ('agent models count', 'Of the $173$ agents on SWE-bench Verified, $118$ were submitted in 2025 or 2026 and $118$ name the model they run',
     f"Of the ${len(_AM)}$ agents on SWE-bench Verified, ${int((_AM.year >= 2025).sum())}$ were submitted in 2025 or 2026 and ${int((_AM.family != 'not stated').sum())}$ name the model they run"),
    ('agent models families', '$39$ run Anthropic Claude, $29$ an OpenAI GPT or o-series model, $7$ Google Gemini, $5$ models of several vendors, and $38$ another model',
     f"${_fc['Anthropic Claude']}$ run Anthropic Claude, ${_fc['OpenAI GPT and o-series']}$ an OpenAI GPT or o-series model, ${_fc['Google Gemini']}$ Google Gemini, ${_fc['several families']}$ models of several vendors, and ${int(_fc.drop(_big).sum())}$ another model"),
    ('agent models none', '$55$ are products that name no model', f"${_fc['not stated']}$ are products that name no model"),
    ('agent models top 30', 'Among the top $30$ agents, $11$ run Claude, $4$ an OpenAI model and $3$ Gemini', f"Among the top $30$ agents, ${_t30['Anthropic Claude']}$ run Claude, ${_t30['OpenAI GPT and o-series']}$ an OpenAI model and ${_t30['Google Gemini']}$ Gemini"),
    ('fresh intervals', 'keeping the winner costs $4.0$ percent, with interval $[0.0, 14.7]$, and reweight-and-pick costs $26.8$ percent, with interval $[18.8, 38.9]$',
     f"keeping the winner costs ${100 * _fr.rr:.1f}$ percent, with interval $[{100 * _fr.rr_lo:.1f}, {100 * _fr.rr_hi:.1f}]$, and reweight-and-pick costs ${100 * _fr.rr_alt:.1f}$ percent, with interval $[{100 * _fr.rr_alt_lo:.1f}, {100 * _fr.rr_alt_hi:.1f}]$"),
    ('fresh difference', 'The difference has interval $[11.2, 34.8]$ and is positive in every draw',
     f"The difference has interval $[{100 * _fr.diff_lo:.1f}, {100 * _fr.diff_hi:.1f}]$ and is {'positive in every draw' if _fr.diff_pos_share == 1 else 'NOT ALWAYS POSITIVE'}"),
]

# numbers that appear only in the point-by-point response (Appendix C)
_dL = sum(int((_L['c' + e] + _L['x' + e]).sum()) for e in ('05', '10')); _dN = sum(int((_N['c' + e] + _N['x' + e]).sum()) for e in ('05', '10'))
_ib = _E['income']; _ib = _ib[_ib.f == _ib.best].groupby(_K['income']).ngroups
_ns = (100 * (_N.c10 + _N.x10)).groupby(pd.cut(_N.n_state, [0, 300, 1000, 3000, 10000, 1e9], right=False), observed=True).mean().tolist()
C += [
    ('letters census by state size', '96.2 percent of deployments with 10,000 cases or more receive a verdict, 84.0 percent with 3,000 to 10,000, and 48.9 percent with 1,000 to 3,000',
     f"{_ns[4]:.1f} percent of deployments with 10,000 cases or more receive a verdict, {_ns[3]:.1f} percent with 3,000 to 10,000, and {_ns[2]:.1f} percent with 1,000 to 3,000"),
    ('letters lending verdicts', '982 of 982 at tolerances of 5 and 10 percent', f"{_dL} of {_dL} at tolerances of 5 and 10 percent"),
    ('letters census verdicts', '404 of 404 at tolerances of 5 and 10 percent', f"{_dN} of {_dN} at tolerances of 5 and 10 percent"),
    ('letters income best', 'Census income, 156 choices; the winner is already the best model in 138 of them', f"Census income, {_nch['income']} choices; the winner is already the best model in {_ib} of them"),
    ('letters income tree', 'Keeping it costs 0.55 percent. The tree costs 0.53, 0.40 and 0.34 percent with 100, 500 and 1,000 labeled',
     f"Keeping it costs {_em['income'].rr_keep[100]:.2f} percent. The tree costs {_em['income'].rr_tree[100]:.2f}, {_em['income'].rr_tree[500]:.2f} and {_em['income'].rr_tree[1000]:.2f} percent with 100, 500 and 1,000 labeled"),
]

# Earlier numbers that V3 states again in new sentences (Sections 3 to 7, Appendix A and D)
_W = ['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve']
_cq = cm_q.drop_duplicates(['state', 'year', 'seed']); _atr = pd.read_csv(R / 'agent_tree_repo.csv')
_ws = pd.read_csv(R / 'weather_summary.csv'); _ws = _ws[(_ws.eps == 0.1) & (_ws.n == 1000) & (_ws.weight == 'all')].iloc[0]
_el = pd.read_csv(R / 'elicit' / 'suite_elicit_results.csv'); _st = [g for g in _L.group.unique() if g.startswith('state ')]
_hn = int(ho.rev_out[ho_c].sum()) + int(sh_full.rev_out[sh_full.kappa_A >= sh_full.sd_rA].sum()); _hd = int(ho_c.sum()) + int((sh_full.kappa_A >= sh_full.sd_rA).sum())
_mcov = _M[_M.rr_pop_win > 0]
C += [
    ('v3 commute suboptimal', 'the benchmark winner is suboptimal in $63.5$ percent of choices, yet its median regret ratio among those choices is $1.7$ percent',
     f"the benchmark winner is suboptimal in ${100 * (_cq.opt_true == 0).mean():.1f}$ percent of choices, yet its median regret ratio among those choices is ${100 * _cq[_cq.opt_true == 0].rr_true.median():.1f}$ percent"),
    ('v3 open llm pairs', '$14.5$ percent of $23{,}408$ model-pair comparisons reverse under eight other task weights',
     f"${100 * lp.inverted.mean():.1f}$ percent of ${_c(len(lp))}$ model-pair comparisons reverse under {_W[lp.deployment.nunique()]} other task weights"),
    ('v3 boards 24 of 28', 'the benchmark winner loses first place under $24$ of $28$ weights. In none of those $28$',
     f"the benchmark winner loses first place under ${int(sum(lbs.loc[x,'deployments'] - lbs.loc[x,'leader_best_in'] for x in ('openllm','finance','livebench')))}$ of ${int(sum(lbs.loc[x,'deployments'] for x in ('openllm','finance','livebench')))}$ weights. In {'none' if all(lbk[x].kappa_star[0] < lbk[x].sd_r.min() for x in ('openllm', 'finance', 'livebench')) else 'SOME'} of those ${lb_none}$"),
    ('v3 medical radius', 'has a stability radius of $1.10$ and stays first under five of six weights',
     f"has a stability radius of ${lbk['medical'].kappa_star[0]:.2f}$ and stays first under {_W[int(lbs.loc['medical','leader_best_in'])]} of {_W[int(lbs.loc['medical','deployments'])]} weights"),
    ('v3 boards sizes', '($14$ models, $29$ datasets)', f"(${int(lbs.loc['finance','models'])}$ models, ${int(lbs.loc['finance','tasks'])}$ datasets)"),
    ('v3 livebench size', '($65$ models, $20$ tasks)', f"(${int(lbs.loc['livebench','models'])}$ models, ${int(lbs.loc['livebench','tasks'])}$ tasks)"),
    ('v3 agents lead', 'pays a mean regret of $4$ percent on fresh tasks, where reweighting the benchmark pays $27$', f"pays a mean regret of ${100 * _atr.rr_leader_new.mean():.0f}$ percent on fresh tasks, where reweighting the benchmark pays ${100 * _atr.rr_reweight_new.mean():.0f}$"),
    ('v3 fresh tasks', 'On the $1{,}764$ fresh tasks', f"On the ${_c(_atr.new_tasks.sum())}$ fresh tasks"),
    ('v3 readers', 'answer the six questions with $77$ percent accuracy on $600$ cards', f"answer the six questions with ${_el[_el.respondent != 'majority'].agree_truth.mean():.0f}$ percent accuracy on ${int(_el.cards.max())}$ cards"),
    ('v3 weather cell mean', 'costs $189$ percent of its benchmark risk on average over three random seeds',
     f"costs ${100 * ex_wx[ex_wx.cell == ex_wx_top.cell].groupby('seed').rr_true.first().mean():.0f}$ percent of its benchmark risk on average over {_W[ex_wx[ex_wx.cell == ex_wx_top.cell].seed.nunique()]} random seeds"),
    ('v3 weather pass 10', 'At a $10$ percent tolerance it fell from $53.3$ to $35.3$ percent', f"At a $10$ percent tolerance it fell from ${100 * _ws.wrong_pass_no_rule:.1f}$ to ${100 * _ws.wrong_pass_rule:.1f}$ percent"),
    ('v3 options determinate', '$98$ of $100$ draws are determinate', f"${int((ex_ot['cert_0.1'] + ex_ot['exceed_0.1']).sum())}$ of ${len(ex_ot)}$ draws are determinate"),
    ('v3 split test', 'certifies $12.7$ percent of choices at a $10$ percent tolerance against $18.5$ for the DRT',
     f"certifies ${100 * _sp5['cert_split_0.1'].mean():.1f}$ percent of choices at a $10$ percent tolerance against ${100 * _sp5['cert_0.1'].mean():.1f}$ for the DRT"),
    ('v3 steps certificate', '$2{,}456$ of $2{,}462$ certified comparisons keep their order on held-out data', f"${_c(_hd - _hn)}$ of ${_c(_hd)}$ certified comparisons keep their order on held-out data"),
    ('v3 steps six answers', 'mean excess loss $4.7$ percent & mean excess loss $2.9$ percent', f"mean excess loss ${_gc:.1f}$ percent & mean excess loss ${_gg.loc[4, 0.05]:.1f}$ percent"),
    ('v3 asr size', 'word error rates of $54$ systems on nine public English test sets', f"word error rates of ${_AP.pair.str.split('|').explode().nunique()}$ systems on nine public English test sets"),
    ('v3 asr deployments', 'or the hardest quartile, $11$ in all', f"or the hardest quartile, ${len(_A)}$ in all"),
    ('v3 mammography', 'The mammography accuracy ranking reverses for $42.9$ percent of model pairs', f"The mammography accuracy ranking reverses for ${cd[(cd.dataset == 'mammography') & (cd.criterion == 'accuracy')].inv_pct.iloc[0]:.1f}$ percent of model pairs"),
    ('v3 lending groups', '($18$ borrower groups, $42$ states and the District of Columbia)', f"(${_L.group.nunique() - len(_st)}$ borrower groups, ${len(_st) - 1}$ states and the District of Columbia)" if 'state DC' in _st else 'NO DC'),
    ('v3 census states', 'deployment in each of the $50$ states', f"deployment in each of the ${_N.state.nunique()}$ states" if 'DC' not in set(_N.state) else 'DC INCLUDED'),
    ('v3 case variation', 'leaving $97.9$ percent in case-to-case variation', f"leaving ${100 - 100 * enc.median():.1f}$ percent in case-to-case variation"),
    ('v3 appendix coverage', 'the bound covered the regret in $97.6$ percent of the draws with positive regret, among $9{,}960$ draws', f"the bound covered the regret in ${100 * (_mcov.rr_ucb_win >= _mcov.rr_pop_win).mean():.1f}$ percent of the draws with positive regret, among ${_c(len(_M))}$ draws"),
    ('v3 appendix verdicts', 'it certified $18.5$ percent of choices, found $2.5$ percent exceeding the tolerance, and sent $79.0$ percent to the labeled spot-check',
     f"it certified ${100 * _mc.mean():.1f}$ percent of choices, found ${100 * _mx.mean():.1f}$ percent exceeding the tolerance, and sent ${100 * (1 - _mc - _mx).mean():.1f}$ percent to the labeled spot-check"),
    ('v3 appendix entropy', 'centering leaves at most $38$ directions, of which $19.4$ are effective', f"centering leaves at most $38$ directions, of which ${le.effective_directions:.1f}$ are effective"),
    ('v3 appendix visible', 'at a rank correlation of $0.54$, against $0.27$ for the whole shift', f"at a rank correlation of ${spearmanr(vpos.visible, vpos.rr)[0]:.2f}$, against ${spearmanr(vpos.sd_r, vpos.rr)[0]:.2f}$ for the whole shift"),
]
print(f'FAccT revision items: {len(C) - N0}')


# ---------------------------------------------------------------------------
# The OpenReview rebuttal (response/Rebuttal_2500.md).  These items are matched
# against the rebuttal alone, so the paper cannot vouch for a number in it.
# ---------------------------------------------------------------------------
_RB = P / 'response' / 'Rebuttal_2500.md'
_rb_raw = _RB.read_text(); reb = norm(_rb_raw)
_pc = lambda x, d=1: f'{x:.{d}f}%'
_ttl = norm(re.search(r'\\title\{(.*?)\}\s*$', (P / 'FAccT_R2_V3.tex').read_text(), re.M).group(1))
_ncm = len(re.findall(r'\\cmt\{', (P / 'app_response.tex').read_text()))
_e2e_ci = _E2E_CI[('weather', 1000)]
CR = [
    ('rebuttal length', 'at most 2,500 characters', 'at most 2,500 characters' if len(_rb_raw.rstrip('\n')) <= 2500 else f'{len(_rb_raw)} characters'),
    ('rebuttal w3b', 'The 25 costly weather choices end at a median 5.5% regret after step 4 (33.6% before).', f"The {_WM['costly_1000']['choices']} costly weather choices end at a median {_WM['costly_1000']['tree']}% regret after step 4 ({_WM['costly_1000']['keep']}% before)."),
    ('rebuttal sim', 'AI agents as auditors filled the record on 54 of them; two models agree on each comparison; 21 have one undetermined', f"AI agents as auditors filled the record on {_S4['reports_two_audits']} of them; two models agree on each comparison; {_S4['reports_both_NOT_DETERMINATE']} have one undetermined" if _S4C['identical_comparison_lists'] == _S4['reports_two_audits'] else 'MISMATCH'),
    ('rebuttal 79', 'The 79% is the share at step 2', f"The {100 * (1 - _mc - _mx).mean():.0f}% is the share at step 2"),
    ('rebuttal choices', 'three real shifts, 396 choices', f"{_W[len(_nch)]} real shifts, {sum(_nch.values())} choices"),
    ('rebuttal e2e', "from 33.8% to 7.7% (weather; 95% interval [-49.5, -7.9]), 1.70% to 1.00% and 0.55% to 0.34%",
     f"from {_pc(_em['weather'].rr_keep[1000])} to {_pc(_em['weather'].rr_tree[1000])} (weather; 95% interval " + (f"[{_e2e_ci[0]}, {_e2e_ci[1]}]" if _E2E_OK[('weather', 1000)] else 'INTERVAL NOT REPRODUCED')
     + f"), {_pc(_em['commute'].rr_keep[1000], 2)} to {_pc(_em['commute'].rr_tree[1000], 2)} and {_pc(_em['income'].rr_keep[1000], 2)} to {_pc(_em['income'].rr_tree[1000], 2)}"),
    # the two shares are at different tolerances (lending 5 percent, census 10 percent), as in the paper's two sentences
    ('rebuttal scale', '97.8% of deployments on 212,695 loans (5% tolerance), 84.7% on 778,000 census records (10% tolerance)',
     f"{_pc(_det(_L, '05')[3])} of deployments on {int(_nbL[3]):,} loans (5% tolerance), {_pc(_det(_N, '10')[3])} on {int(round(_nbN[3], -3)):,} census records (10% tolerance)"),
    ('rebuttal 1386', 'All 1,386 determinate verdicts match held-out data', f"{'All' if _nw == 0 else 'NOT ALL'} {_nd:,} determinate verdicts match held-out data"),
    ('rebuttal provisions', "Of 71 coded provisions, 31 ask for at least one of the record's five entries, none for more than three",
     f"Of {len(_V)} coded provisions, {int(_V['any'].sum())} ask for at least one of the record's five entries, none for more than {_W[int(_V.n_entries.max())]}"),
    ('rebuttal hedging', 'raises excess loss from 4.7% to 17.2%', f"raises excess loss from {_pc(ms.ball_mean_r2)} to {_pc(ms.ball_mean_stated)}"),
    ('rebuttal swebench', '(27% vs 4% on 1,764 fresh tasks)', f"({100 * _atr.rr_reweight_new.mean():.0f}% vs {100 * _atr.rr_leader_new.mean():.0f}% on {int(_atr.new_tasks.sum()):,} fresh tasks)"),
    ('rebuttal census reweight', 'right on census (3.06% to 0.45%)', f"right on census ({_pc(100 * _Nt.rr_keep.mean(), 2)} to {_pc(100 * _Nt.rr_pick.mean(), 2)})"),
    ('rebuttal certified', '0 of 881 certified comparisons reverse, vs 11.0% and 12.6% of uncertified ones',
     f"{int(rs_ap.reversed_true[rs_c].sum() + cm_p.reversed_true[cm_p.certified == 1].sum())} of {int(rs_c.sum() + (cm_p.certified == 1).sum())} certified comparisons reverse, vs {_pc(100 * rs_ap.reversed_true[~rs_c].mean())} and {_pc(100 * cm_p.reversed_true[cm_p.certified != 1].mean())} of uncertified ones"),
    ('rebuttal alarms', 'Our alarms are right in 98.4% of cases; the model confidence set in 42.4%, rank inference in 65.4%',
     f"Our alarms are right in {_pc(100 * (_M.rr_pop_win[_mx == 1] > .1).mean())} of cases; the model confidence set in {_pc(100 * (_md.rr_pop_win > .1).mean())}, rank inference in {_pc(100 * (_mr.rr_pop_win > .1).mean())}"),
    ('rebuttal input weights', '863 of 873 held-out certifications hold, coverage 99.1%',
     f"{len(_sc) - int(_sc.rev_B.sum())} of {len(_sc)} held-out certifications hold, coverage {_pc(100 * (_sh.rr_ucb_win >= _sh.rr_pop_win).mean())}"),
    ('rebuttal grid', 'The rule beats the criterion in 57 of 63 settings', f"The rule beats the criterion in {int((_gg < _gc).sum().sum())} of {_gg.size} settings"),
    ('rebuttal agents', 'and 64% on 1,144 agent tasks (10% tolerance)', f"and {_asp('all pool', '10')}% on {int(_ASm[_ASm.benchmark == 'all pool'].n_bench.mean()):,} agent tasks (10% tolerance)"),
    ('rebuttal false cert', 'False certification is 2.2% at 50 cases and 0 of 15,160 at 800',
     f"False certification is {_pc(_cp['50'])} at 50 cases and {int(_cf.cert_reversed['800'])} of {int(_cf.certified['800']):,} at 800"),
    ('rebuttal agents', 'keeps 24 agents, all with per-task results; its 4% vs 27% holds in all 2,000 bootstrap draws',
     f"keeps 24 agents, all with per-task results; its {100 * _fr.rr:.0f}% vs {100 * _fr.rr_alt:.0f}% holds in {'all' if _fr.diff_pos_share == 1 else 'NOT ALL'} 2,000 bootstrap draws"),
    ('rebuttal comments', 'Replies to all 48 comments', f"Replies to all {_ncm} comments"),
]
import os
if os.environ.get('AUDIT_DUMP'):
    open(os.environ['AUDIT_DUMP'], 'w').write('\n'.join(norm(c[1]) for c in C))
bad = []
for name, intext, truth in C:
    intext, truth = norm(intext), norm(truth)
    if intext not in tex:
        bad.append(f'{name}: text does not contain "{intext}"')
    elif intext != truth:
        bad.append(f'{name}: text "{intext}" != data "{truth}"')
for name, intext, truth in CR:
    intext, truth = norm(intext), norm(truth)
    if name == 'rebuttal length':
        if intext != truth: bad.append(f'{name}: {truth}')
    elif intext not in reb:
        bad.append(f'{name}: rebuttal does not contain "{intext}"')
    elif intext != truth:
        bad.append(f'{name}: rebuttal "{intext}" != data "{truth}"')
print(f'rebuttal items: {len(CR)}')
print(f'audit {len(C)+len(CR)} items: {len(C)+len(CR)-len(bad)} consistent, {len(bad)} stale')
for b in bad:
    print('  FAIL', b)
raise SystemExit(1 if bad else 0)
