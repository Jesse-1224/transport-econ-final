# -*- coding: utf-8 -*-
"""
運輸經濟期末專題：公路客運增班與票價調降之旅客吸引效果比較
重現程式（對應成果簡報第三至五部分）

讀取「運輸經濟期末報告_資料檔.xlsx」，依簡報章節順序（3.4、4.1–4.5、五）輸出估計結果，並將結果另存為「執行結果.txt」。

本程式只使用資料檔中的原始工作表（01–08），所有變數皆在程式內重新建構，
不使用「10_分析資料」工作表，以便檢查變數建構過程。
"""
import sys, io, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller
from linearmodels.iv import IV2SLS
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = HERE / "運輸經濟期末報告_資料檔.xlsx"

# ---------------------------------------------------------------------------
# 輸出同時寫到螢幕與「執行結果.txt」
# ---------------------------------------------------------------------------
class Tee(io.TextIOBase):
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
        return len(s)
    def flush(self):
        for st in self.streams: st.flush()

def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)

def star(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""

def fmt(b, se, p):
    return f"{b:.3f}{star(p)} ({se:.3f})"

def HAC(L):
    """Newey–West（Bartlett）標準誤，落後 L 期"""
    return dict(cov_type="HAC", cov_kwds={"maxlags": L})

def sum_test(r, a="lnP", b="lnF"):
    """檢定 a + b = 0，回傳 (估計值, 標準誤, z, p)"""
    t = r.t_test(f"{a} + {b} = 0")
    e, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
    return e, se, e / se, float(np.squeeze(t.pvalue))

def show(r, vars_, title):
    print(f"\n[{title}]  N = {int(r.nobs)}，調整後 R² = {r.rsquared_adj:.3f}")
    for v in vars_:
        if v in r.params:
            print(f"  {v:12s} {fmt(r.params[v], r.bse[v], r.pvalues[v])}")
    if "lnP" in r.params and "lnF" in r.params:
        e, se, z, p = sum_test(r)
        print(f"  β1 + β2     {fmt(e, se, p)}  z = {z:.2f}")

# ---------------------------------------------------------------------------
# 1. 讀取原始資料並建構變數（簡報 3.1、3.2）
# ---------------------------------------------------------------------------
def load():
    xl = pd.ExcelFile(DATA)
    tot = pd.read_excel(xl, "01_公路客運合計").rename(columns={
        "年": "year", "月": "month", "行車次數（班次）": "trips", "行駛里程（車公里）": "veh_km",
        "客運人數（人次）": "pax", "延人公里（人公里）": "pkm", "客運收入（元）": "rev"})
    seg = {}
    for key, sh in [("f", "02_國道客運"), ("g", "03_一般公路客運")]:
        d = pd.read_excel(xl, sh).rename(columns={
            "年": "year", "月": "month", "路線數（條）": f"{key}_routes", "行車次數（班次）": f"{key}_trips",
            "行駛里程（車公里）": f"{key}_veh_km", "客運人數（人次）": f"{key}_pax",
            "延人公里（人公里）": f"{key}_pkm", "客運收入（元）": f"{key}_rev"})
        seg[key] = d[["year", "month"] + [c for c in d.columns if c.startswith(key + "_")]]
    rail = pd.read_excel(xl, "04_臺鐵高鐵").rename(columns={
        "年": "year", "月": "month", "臺鐵旅客人數（人次）": "tra_pax", "高鐵旅客人數（人次）": "hsr_pax"})
    cpi = pd.read_excel(xl, "05_CPI").rename(columns={
        "年": "year", "月": "month", "CPI總指數（110年=100）": "cpi", "CPI油料費指數（110年=100）": "cpi_fuel"})
    drv = pd.read_excel(xl, "06_駕駛員人數").rename(columns={
        "年（年底）": "year", "公路汽車客運駕駛員人數（人）": "drivers"})
    veh = pd.read_excel(xl, "07_機動車輛登記數").rename(columns={
        "年": "year", "月": "month", "自用小客車登記數（輛）": "car", "機車登記數（輛）": "moto"})
    wp = pd.read_excel(xl, "08_薪資人口").rename(columns={
        "年": "year", "月": "month", "每人每月經常性薪資（元，名目）": "wage", "戶籍人口數（人）": "pop"})

    df = tot[["year", "month", "trips", "veh_km", "pax", "pkm", "rev"]]
    for d in [seg["f"], seg["g"], rail[["year", "month", "tra_pax", "hsr_pax"]], cpi, veh, wp]:
        df = df.merge(d, on=["year", "month"], how="left")
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    df = df.sort_values("date").reset_index(drop=True)

    # 駕駛員人數：年底值放在 12 月，線性內插至月；不外插
    d = pd.DataFrame({"date": pd.to_datetime(drv.year.astype(int).astype(str) + "-12-01"), "drivers": drv.drivers})
    df = df.merge(d, on="date", how="left")
    df["drivers"] = df.drivers.interpolate(limit_area="inside")

    # 變數定義
    df["P"] = df.rev / df.pkm / df.cpi * 100                       # 每人公里實質收入（代理票價）
    for k in ["f", "g"]:
        df[f"P_{k}"] = df[f"{k}_rev"] / df[f"{k}_pkm"] / df.cpi * 100
        df[f"lnQ_{k}"], df[f"lnF_{k}"], df[f"lnP_{k}"] = np.log(df[f"{k}_pax"]), np.log(df[f"{k}_trips"]), np.log(df[f"P_{k}"])
    for a, b in [("lnQ", "pax"), ("lnP", "P"), ("lnF", "trips"), ("lnTRA", "tra_pax"),
                 ("lnHSR", "hsr_pax"), ("lnDRV", "drivers"), ("lnCAR", "car"), ("lnMOTO", "moto"), ("lnPOP", "pop")]:
        df[a] = np.log(df[b])
    df["lnFUEL"] = np.log(df.cpi_fuel / df.cpi * 100)              # 實質油料價格
    df["lnWAGE"] = np.log(df.wage / df.cpi * 100)                  # 實質經常性薪資

    t = df.date
    df["covid"] = ((t >= "2020-02-01") & (t <= "2022-12-01")).astype(int)
    df["lockdown"] = ((t >= "2021-05-01") & (t <= "2021-07-01")).astype(int)
    df["tpass"] = (t >= "2023-07-01").astype(int)
    df["tpass2"] = (t >= "2025-12-01").astype(int)
    df["taoyuan"] = (t >= "2016-12-01").astype(int)
    df["mrt"] = (t >= "2017-03-01").astype(int)                    # 桃園機場捷運通車
    df["post"] = (t >= "2023-01-01").astype(int)
    df["trend"] = ((df.year - 2011) * 12 + df.month - 1) / 12.0    # 2011/1 = 0，每月 +1/12
    df["m"] = df.month.astype(str)
    df["t_idx"] = (df.year - 2011) * 12 + df.month - 1
    for k in range(1, 7):
        df[f"lnF_l{k}"], df[f"lnP_l{k}"] = df.lnF.shift(k), df.lnP.shift(k)
    for v in ["lnQ", "lnP", "lnF", "lnTRA", "lnHSR", "covid", "lockdown", "tpass", "taoyuan"]:
        df["d" + v] = df[v] - df[v].shift(12)                        # 十二個月差分
    return df

CTRL = "lnTRA + lnHSR + covid + lockdown + tpass + taoyuan + C(m)"

def main():
    df = load()
    t = df.date
    S = df[(t >= "2013-10-01") & (t <= "2026-04-01")].copy()       # 主樣本 151 個月
    PRE = df[(t >= "2013-10-01") & (t <= "2020-01-01")].copy()     # 疫前 76 個月
    POST = df[(t >= "2023-01-01") & (t <= "2026-04-01")].copy()    # 疫後 40 個月

    # -----------------------------------------------------------------------
    section("4.1 敘述統計（2013/10–2026/4）")
    desc = pd.DataFrame({
        "客運人數（萬人次／月）": S.pax / 1e4, "總班次（萬班／月）": S.trips / 1e4,
        "每人公里實質收入（元）": S.P, "臺鐵旅客（萬人次／月）": S.tra_pax / 1e4,
        "高鐵旅客（萬人次／月）": S.hsr_pax / 1e4, "駕駛員（人）": S.drivers})
    out = desc.agg(["mean", "std", "min", "max", "count"]).T
    out["變異係數"] = out["std"] / out["mean"]
    print(out.round(3).to_string())

    # -----------------------------------------------------------------------
    section("3.4 ADF 單根檢定：十二個月差分的設計依據（含截距與趨勢，AIC 選落後階數）")
    for v in ["lnQ", "lnP", "lnF", "lnTRA", "lnHSR"]:
        a = adfuller(S[v], regression="ct", autolag="AIC")
        print(f"  {v:6s} ADF = {a[0]:.3f}，p = {a[1]:.3f}")
    for v in ["lnQ", "lnF"]:
        d = df.set_index("date")["d" + v].loc["2014-10-01":"2026-04-01"].dropna()
        a = adfuller(d, maxlag=14, regression="ct", autolag="AIC")
        print(f"  Δ12{v:4s} ADF = {a[0]:.3f}，10% 臨界值 = {a[4]['10%']:.3f}，選用落後 {a[2]} 期")

    # -----------------------------------------------------------------------
    section("4.2 模型一、模型二估計結果（模型一、模型一含時間趨勢、模型二疫前／疫後）")
    V = ["lnP", "lnF", "lnTRA", "lnHSR", "covid", "lockdown", "tpass", "taoyuan", "trend"]
    m1 = smf.ols(f"lnQ ~ lnP + lnF + {CTRL}", S).fit(**HAC(12)); show(m1, V, "模型一")
    m1t = smf.ols(f"lnQ ~ lnP + lnF + trend + {CTRL}", S).fit(**HAC(12)); show(m1t, V, "模型一（含趨勢）")
    pre = smf.ols("lnQ ~ lnP + lnF + lnTRA + lnHSR + taoyuan + C(m)", PRE).fit(**HAC(6)); show(pre, V, "模型二：疫前")
    post = smf.ols("lnQ ~ lnP + lnF + lnTRA + lnHSR + tpass + C(m)", POST).fit(**HAC(6)); show(post, V, "模型二：疫後")
    print("\n  模型一 95% 信賴區間：\n", m1.conf_int().loc[["lnP", "lnF"]].round(3).to_string())
    print("  疫前 95% 信賴區間：\n", pre.conf_int().loc[["lnP", "lnF"]].round(3).to_string())

    print("\n  [小樣本修正：t 分配與自由度修正]")
    for name, frm, data, L in [("模型一", f"lnQ ~ lnP + lnF + {CTRL}", S, 12),
                               ("疫前", "lnQ ~ lnP + lnF + lnTRA + lnHSR + taoyuan + C(m)", PRE, 6),
                               ("疫後", "lnQ ~ lnP + lnF + lnTRA + lnHSR + tpass + C(m)", POST, 6)]:
        r = smf.ols(frm, data).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True}, use_t=True)
        keep = [v for v in ["lnP", "lnHSR", "tpass"] if v in r.params]
        print("   ", name, {v: (round(r.bse[v], 3), round(r.pvalues[v], 3)) for v in keep})

    # -----------------------------------------------------------------------
    section("4.3 模型三：分配落後模型")
    lF = " + ".join(f"lnF_l{k}" for k in range(1, 7)); lP = " + ".join(f"lnP_l{k}" for k in range(1, 7))
    for lab, data in [("151 個月（落後值引用 2013/4 起資料）", S), ("145 個月（先截取主樣本）", S[S.date >= "2014-04-01"])]:
        r = smf.ols(f"lnQ ~ lnP + {lP} + lnF + {lF} + {CTRL}", data).fit(**HAC(12))
        print(f"\n[{lab}] N = {int(r.nobs)}")
        for nm, b0, lags in [("總班次", "lnF", lF), ("票價代理變數", "lnP", lP)]:
            s6 = r.t_test(f"{b0} + {lags} = 0"); s16 = r.t_test(f"{lags} = 0")
            W = r.wald_test(", ".join(f"{x.strip()} = 0" for x in lags.split("+")), scalar=True)
            print(f"  {nm}：t 月 {fmt(r.params[b0], r.bse[b0], r.pvalues[b0])}；"
                  f"第 1–6 期合計 {float(np.squeeze(s16.effect)):.3f}（p = {float(np.squeeze(s16.pvalue)):.2f}）；"
                  f"第 t+6 月 {float(np.squeeze(s6.effect)):.3f}（{float(np.squeeze(s6.sd)):.3f}）；"
                  f"聯合檢定 χ²(6) = {float(W.statistic):.1f}，p = {float(W.pvalue):.3f}")

    # -----------------------------------------------------------------------
    section("4.4 穩健性檢驗：替代估計方法與交互作用")
    D12 = df[(t >= "2014-10-01") & (t <= "2026-04-01")]
    r = smf.ols("dlnQ ~ dlnP + dlnF + dlnTRA + dlnHSR + dcovid + dlockdown + dtpass + dtaoyuan", D12).fit(**HAC(12))
    e, se, z, p = sum_test(r, "dlnP", "dlnF")
    print(f"  十二個月差分：θ1 {fmt(r.params.dlnP, r.bse.dlnP, r.pvalues.dlnP)}，θ2 {fmt(r.params.dlnF, r.bse.dlnF, r.pvalues.dlnF)}，"
          f"θ1+θ2 = {e:.3f}（z = {z:.2f}），N = {int(r.nobs)}")
    r = smf.ols("dlnQ ~ dlnP + dlnF + dlnTRA + dlnHSR", D12).fit(**HAC(12))
    print(f"  十二個月差分（不含政策虛擬變數）：θ2 = {r.params.dlnF:.3f}")

    S2 = S.dropna(subset=["lnDRV"]).copy()
    for lab, extra in [("2SLS", ""), ("2SLS＋線性時間趨勢", " + trend")]:
        import patsy
        y, X = patsy.dmatrices(f"lnQ ~ lnP{extra} + {CTRL}", S2, return_type="dataframe")
        iv = IV2SLS(y, X, S2[["lnF"]], S2[["lnDRV"]]).fit(cov_type="kernel", kernel="bartlett", bandwidth=12)
        fs = smf.ols(f"lnF ~ lnDRV + lnP{extra} + {CTRL}", S2).fit(**HAC(12))
        print(f"  {lab}：P {fmt(iv.params.lnP, iv.std_errors.lnP, iv.pvalues.lnP)}，F {fmt(iv.params.lnF, iv.std_errors.lnF, iv.pvalues.lnF)}，"
              f"N = {int(iv.nobs)}；第一階段 π1 = {fs.params.lnDRV:.3f}，t = {fs.tvalues.lnDRV:.2f}")
    ols147 = smf.ols(f"lnQ ~ lnP + lnF + {CTRL}", S2).fit(**HAC(12))
    print(f"  同樣 147 個月的 OLS 總班次彈性 = {ols147.params.lnF:.3f}")
    r = smf.ols(f"lnQ ~ lnP + lnF + tpass2 + {CTRL}", S).fit(**HAC(12))
    print(f"  模型一＋tpass2：P {fmt(r.params.lnP, r.bse.lnP, r.pvalues.lnP)}，F {fmt(r.params.lnF, r.bse.lnF, r.pvalues.lnF)}，tpass2 = {r.params.tpass2:.3f}（p = {r.pvalues.tpass2:.3f}）")
    r = smf.ols(f"lnQ ~ lnP * lnF + {CTRL}", S).fit(**HAC(12))
    print(f"  交互作用 lnP × lnF = {fmt(r.params['lnP:lnF'], r.bse['lnP:lnF'], r.pvalues['lnP:lnF'])}，p = {r.pvalues['lnP:lnF']:.2f}")

    # 疫前與疫後交互作用：Newey–West 標準誤只累加同一段內相距 1–12 個月的共變異項
    M2 = pd.concat([PRE, POST])
    r = smf.ols("lnQ ~ lnP + lnF + post:lnP + post:lnF + post + lnTRA + lnHSR + tpass + taoyuan + C(m)", M2).fit()
    X, e_ = r.model.exog, r.resid.values; ti = M2.t_idx.values; u = X * e_[:, None]
    Sm = u.T @ u
    for i in range(len(ti)):
        for j in range(i + 1, len(ti)):
            lag = ti[j] - ti[i]
            if 1 <= lag <= 12:
                w = 1 - lag / 13; Sm += w * (np.outer(u[i], u[j]) + np.outer(u[j], u[i]))
    XtXi = np.linalg.inv(X.T @ X); Vc = XtXi @ Sm @ XtXi
    idx = {n: i for i, n in enumerate(r.model.exog_names)}
    print(f"\n  [疫前與疫後交互作用，N = {int(r.nobs)}，標準誤按實際月份間隔計算]")
    for v in ["lnP", "lnF", "post:lnP", "post:lnF"]:
        se_ = np.sqrt(Vc[idx[v], idx[v]]); p_ = 2 * stats.norm.sf(abs(r.params[v] / se_))
        print(f"    {v:10s} {fmt(r.params[v], se_, p_)}  p = {p_:.3f}")
    Rm = np.zeros((2, len(idx))); Rm[0, idx["post:lnP"]] = 1; Rm[1, idx["post:lnF"]] = 1
    b = Rm @ r.params.values; Wst = b @ np.linalg.inv(Rm @ Vc @ Rm.T) @ b
    print(f"    聯合檢定 χ²(2) = {Wst:.2f}，p = {stats.chi2.sf(Wst, 2):.3f}")
    print(f"    疫後總班次彈性 = {r.params.lnF + r.params['post:lnF']:.3f}；疫後票價代理變數彈性 = {r.params.lnP + r.params['post:lnP']:.3f}")
    d_ = post.params.lnF - pre.params.lnF; sd_ = np.sqrt(post.bse.lnF ** 2 + pre.bse.lnF ** 2)
    print(f"    分開估計之總班次彈性差 = {post.params.lnF:.5f} − {pre.params.lnF:.5f} ≈ {d_:.3f}（標準誤 {sd_:.3f}，p ≈ {2*stats.norm.sf(abs(d_/sd_)):.3f}）")

    # -----------------------------------------------------------------------
    section("4.4 穩健性檢驗：控制變數替代設定（全期間）")
    D = "covid + lockdown + tpass + taoyuan + C(m)"
    for lab, rhs, ex in [("原模型一", "lnTRA + lnHSR", []), ("只控制臺鐵", "lnTRA", ["lnTRA"]),
                         ("只控制高鐵", "lnHSR", ["lnHSR"]), ("不控制鐵路運量", "", []),
                         ("加入實質油料價格", "lnTRA + lnHSR + lnFUEL", ["lnFUEL"]),
                         ("加入汽機車登記數", "lnTRA + lnHSR + lnCAR + lnMOTO", ["lnCAR", "lnMOTO"]),
                         ("加入人口與實質薪資", "lnTRA + lnHSR + lnPOP + lnWAGE", ["lnPOP", "lnWAGE"]),
                         ("五項全放（不列表）", "lnTRA + lnHSR + lnFUEL + lnCAR + lnMOTO + lnPOP + lnWAGE", ["lnCAR", "lnPOP"])]:
        frm = f"lnQ ~ lnP + lnF + {rhs + ' + ' if rhs else ''}{D}"
        r = smf.ols(frm, S).fit(**HAC(12)); e, se, z, p = sum_test(r)
        extra = "；".join(f"{v} {fmt(r.params[v], r.bse[v], r.pvalues[v])}" for v in ex)
        print(f"  {lab:14s} P {fmt(r.params.lnP, r.bse.lnP, r.pvalues.lnP)}  F {fmt(r.params.lnF, r.bse.lnF, r.pvalues.lnF)}  "
              f"和 {fmt(e, se, p)}（z = {z:.2f}）  {extra}")
    print("  與時間趨勢之相關係數：", S[["lnCAR", "lnWAGE"]].corrwith(S.trend).round(3).to_dict())

    # -----------------------------------------------------------------------
    section("4.5 國道與一般公路客運分項估計")
    coef_pre = {}
    for k, lab in [("f", "國道"), ("g", "一般公路")]:
        Q, P, F = f"lnQ_{k}", f"lnP_{k}", f"lnF_{k}"
        for per, data, rhs, L in [("全期間", S, f"lnTRA + lnHSR + {D}", 12), ("疫前", PRE, "lnTRA + lnHSR + taoyuan + C(m)", 6),
                                  ("疫後", POST, "lnTRA + lnHSR + tpass + C(m)", 6)]:
            r = smf.ols(f"{Q} ~ {P} + {F} + {rhs}", data).fit(**HAC(L)); e, se, z, p = sum_test(r, P, F)
            print(f"  {lab}{per}：P {fmt(r.params[P], r.bse[P], r.pvalues[P])}  F {fmt(r.params[F], r.bse[F], r.pvalues[F])}  "
                  f"TRA {fmt(r.params.lnTRA, r.bse.lnTRA, r.pvalues.lnTRA)}  HSR {fmt(r.params.lnHSR, r.bse.lnHSR, r.pvalues.lnHSR)}  "
                  f"和 {fmt(e, se, p)}  N = {int(r.nobs)}  調整後R² = {r.rsquared_adj:.3f}")
            if per == "疫前": coef_pre[k] = (r.params[P], r.params[F])
    r = smf.ols(f"lnQ_f ~ lnP_f + lnF_f + lnTRA + lnHSR + mrt + {D}", S).fit(**HAC(12))
    print(f"  國道＋mrt：mrt = {fmt(r.params.mrt, r.bse.mrt, r.pvalues.mrt)}（約 {np.exp(r.params.mrt)-1:.1%}），F = {r.params.lnF_f:.3f}")
    # 疫前兩類票價係數差：各月估計貢獻相減後估 6 期 Newey–West 變異數
    psi = {}
    for k in ["f", "g"]:
        r = smf.ols(f"lnQ_{k} ~ lnP_{k} + lnF_{k} + lnTRA + lnHSR + taoyuan + C(m)", PRE).fit()
        X, e_ = r.model.exog, r.resid.values; A = np.linalg.inv(X.T @ X / len(e_))
        psi[k] = ((X * e_[:, None]) @ A.T)[:, r.model.exog_names.index(f"lnP_{k}")]
    dd = psi["f"] - psi["g"]; n = len(dd)
    Sv = dd @ dd / n + sum(2 * (1 - l / 7) * (dd[l:] @ dd[:-l]) / n for l in range(1, 7))
    diff = coef_pre["f"][0] - coef_pre["g"][0]; sdd = np.sqrt(Sv / n)
    print(f"  疫前票價係數差（國道 − 一般公路）= {diff:.3f}（標準誤 {sdd:.3f}，p ≈ {2*stats.norm.sf(abs(diff/sdd)):.4f}）")
    for k, lab in [("f", "國道"), ("g", "一般公路")]:
        b1, b2 = coef_pre[k]
        print(f"  {lab}（疫前彈性）：降價 20% 運量 {0.8**b1-1:+.1%}，增班 20% 運量 {1.2**b2-1:+.1%}")
    y25 = df[df.year == 2025]
    print(f"  2025 年：國道人次占 {y25.f_pax.sum()/y25.pax.sum():.1%}、收入占 {y25.f_rev.sum()/y25.rev.sum():.1%}、"
          f"車公里占 {y25.f_veh_km.sum()/y25.veh_km.sum():.1%}；平均運距 國道 {y25.f_pkm.sum()/y25.f_pax.sum():.1f}、"
          f"一般 {y25.g_pkm.sum()/y25.g_pax.sum():.1f} 公里")

    # -----------------------------------------------------------------------
    section("五、政策情境模擬")
    b1, b2 = pre.params.lnP, pre.params.lnF
    print(f"  採疫前未四捨五入彈性：β1 = {b1:.6f}，β2 = {b2:.6f}")
    Q0, R0, VK0, DRV0 = y25.pax.sum(), y25.rev.sum(), y25.veh_km.sum(), df.loc[df.date == "2025-12-01", "drivers"].iloc[0]
    print(f"  基準 2025：運量 {Q0/1e4:,.2f} 萬人次、收入 {R0/1e8:.4f} 億元、行駛里程 {VK0/1e8:.4f} 億車公里、駕駛 {DRV0:,.0f} 人")
    gA, gB = 0.8 ** b1 - 1, 1.2 ** b2 - 1
    dQA, dQB = Q0 * gA, Q0 * gB
    lossA = R0 * (1 - 0.8 * (1 + gA)); revB = R0 * gB; dVK = VK0 * 0.2
    gov_A = R0 * 0.2 * (1 + gA); opA = R0 * gA
    print(f"  運量與收入：情境 A 運量 {gA:+.1%}（{dQA/1e4:+,.1f} 萬人次），收入 {-lossA/R0:+.1%}（{-lossA/1e8:+.2f} 億元），每新增一人次減收 {lossA/dQA:.2f} 元")
    print(f"              情境 B 運量 {gB:+.1%}（{dQB/1e4:+,.1f} 萬人次），收入 {revB/1e8:+.2f} 億元，新增 {dVK/1e4:,.0f} 萬車公里、駕駛約 {DRV0*0.2:.0f} 人")
    ciP, ciF = pre.conf_int().loc["lnP"], pre.conf_int().loc["lnF"]
    print(f"              95% 信賴區間：A {0.8**ciP[1]-1:+.1%} 至 {0.8**ciP[0]-1:+.1%}；B {1.2**ciF[0]-1:+.1%} 至 {1.2**ciF[1]-1:+.1%}")
    print(f"  政府補足票差：政府支出 ≈ {R0/1e8:.5f} 億 × {1+gA:.6f} × 20% = {gov_A/1e8:.2f} 億元，每新增一人次 {gov_A/dQA:.1f} 元；業者收入 {opA/1e8:+.2f} 億元")
    for c in [30, 40, 50, 60]:
        print(f"  以 c 舉例：c = {c} 元，增班每新增一人次淨支出 {(dVK*c-revB)/dQB:.1f} 元")
    be = revB / dVK; tot = (lossA + revB) / dVK; per = (lossA / dQA * dQB + revB) / dVK
    g_tot = (gov_A + revB) / dVK; g_per = (gov_A / dQA * dQB + revB) / dVK
    print(f"  成本門檻：增班損益兩平 {be:.2f} 元；業者負擔 總支出門檻 {tot:.2f}、每人次門檻 {per:.2f}；政府補貼 總支出門檻 {g_tot:.2f}、每人次門檻 {g_per:.2f}")
    print(f"  c = 50 元：業者增班總淨支出 {(dVK*50-revB)/1e8:.2f} 億元，每人次 {(dVK*50-revB)/dQB:.2f} 元")
    # 20% 情境差異檢定
    a = np.zeros(len(pre.params)); nm = list(pre.params.index)
    a[nm.index("lnF")], a[nm.index("lnP")] = np.log(1.2), -np.log(0.8)
    est = a @ pre.params.values; sd = np.sqrt(a @ pre.cov_params().values @ a)
    print(f"  20% 情境對數差檢定：{est:.4f}，標準誤 {sd:.4f}，z = {est/sd:.2f}")
    # 成本參考值（09_成本參考）：依 2025 年車公里比重加權，取至小數一位
    wf = y25.f_veh_km.sum() / VK0
    for lab, cf in [("成本參考值（國道採 2006 年三排座核定值 22.179 元）", 22.179), ("成本參考值（國道採 2023 年四排座建議值 33.9 元）", 33.9)]:
        c = round(wf * cf + (1 - wf) * 45.851, 1)
        print(f"  {lab}：c = {c:.1f} 元，增班業者總淨支出 {(dVK*c-revB)/1e8:.2f} 億元，每新增一人次 {(dVK*c-revB)/dQB:.1f} 元")

    # -----------------------------------------------------------------------
    section("五、政策情境模擬：敏感度分析")
    print(f"  改用全期間總班次彈性 {m1.params.lnF:.3f}：增班運量 {1.2**m1.params.lnF-1:+.1%}")
    y19 = df[df.year == 2019]; ratio = y25.cpi.mean() / y19.cpi.mean()
    R19 = y19.rev.sum() * ratio; Q19 = y19.pax.sum(); dVK19 = y19.veh_km.sum() * 0.2
    l19 = R19 * (1 - 0.8 * (1 + gA)); r19 = R19 * gB
    print(f"  2019 基準（CPI 比值 {y25.cpi.mean():.5f} ÷ {y19.cpi.mean():.5f}）：門檻 {r19/dVK19:.3f}、{(l19+r19)/dVK19:.3f}、"
          f"{(l19/(Q19*gA)*(Q19*gB)+r19)/dVK19:.3f} 元")
    for lab, b2x in [("疫後彈性（主樣本）", post.params.lnF)]:
        gBx = 1.2 ** b2x - 1; rB = R0 * gBx; dQx = Q0 * gBx
        print(f"  {lab} {b2x:.5f}：增班運量 {gBx:+.1%}，總支出門檻 {(lossA+rB)/dVK:.1f}，每人次門檻 {(lossA/dQA*dQx+rB)/dVK:.1f}；"
              f"c = 40 元時增班總淨支出 {(dVK*40-rB)/1e8:.2f} 億元（原 {(dVK*40-revB)/1e8:.2f}）")
    T = dict(QA=0, QB=0, lA=0, rB=0, vk=0)
    for k in ["f", "g"]:
        c1, c2 = coef_pre[k]; Qk, Rk = y25[f"{k}_pax"].sum(), y25[f"{k}_rev"].sum()
        T["QA"] += Qk * (0.8 ** c1 - 1); T["QB"] += Qk * (1.2 ** c2 - 1)
        T["lA"] += Rk * (1 - 0.8 * 0.8 ** c1); T["rB"] += Rk * (1.2 ** c2 - 1); T["vk"] += y25[f"{k}_veh_km"].sum() * 0.2
    print(f"  分項加總：增班 {T['QB']/Q0:+.1%}、降價 {T['QA']/Q0:+.1%}，總支出門檻 {(T['lA']+T['rB'])/T['vk']:.1f} 元；"
          f"c = 42 元時 增班 {(T['vk']*42-T['rB'])/1e8:.2f} 億、降價 {T['lA']/1e8:.2f} 億（合計模型：增班 {(dVK*42-revB)/1e8:.2f} 億、降價 {lossA/1e8:.2f} 億）")

    # -----------------------------------------------------------------------
    section("延伸樣本檢查：資料延伸至 2026 年 9 月")
    for end in ["2026-04-01", "2026-09-01"]:
        r = smf.ols(f"lnQ ~ lnP + lnF + {CTRL}", df[(t >= "2013-10-01") & (t <= end)]).fit(**HAC(12)); e, se, z, p = sum_test(r)
        print(f"  全期間至 {end[:7]}：N = {int(r.nobs)}，P {fmt(r.params.lnP, r.bse.lnP, r.pvalues.lnP)}，F {fmt(r.params.lnF, r.bse.lnF, r.pvalues.lnF)}，和 {fmt(e, se, p)}")
        r = smf.ols("lnQ ~ lnP + lnF + lnTRA + lnHSR + tpass + C(m)", df[(t >= "2023-01-01") & (t <= end)]).fit(**HAC(6)); e, se, z, p = sum_test(r)
        print(f"  疫後至 {end[:7]}：N = {int(r.nobs)}，P {fmt(r.params.lnP, r.bse.lnP, r.pvalues.lnP)}，F {fmt(r.params.lnF, r.bse.lnF, r.pvalues.lnF)}，和 {fmt(e, se, p)}")
    b2x = r.params.lnF; gBx = 1.2 ** b2x - 1; rB = R0 * gBx; dQx = Q0 * gBx; c = 36.4
    print(f"  以延伸疫後彈性 {b2x:.5f}：增班運量 {gBx:+.1%}，總支出門檻 {(lossA+rB)/dVK:.1f} 元；c = 36.4 元時 增班 {(dVK*c-rB)/1e8:.2f} 億元，每人次 {(dVK*c-rB)/dQx:.1f} 元")

if __name__ == "__main__":
    log = open(HERE / "執行結果.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    print("重現程式：公路客運增班與票價調降")
    main()
    print("\n完成。結果已另存為「執行結果.txt」。")
    sys.stdout = sys.__stdout__
    log.close()
