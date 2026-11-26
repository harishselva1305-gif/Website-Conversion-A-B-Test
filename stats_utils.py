"""Statistical helpers. Everything is computed from the data passed in."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest, proportion_confint, confint_proportions_2indep,
)
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from data_generator import REQUIRED_COLUMNS


def group_summary(df):
    """Per-group visitors, conversions, rate, revenue."""
    out = {}
    for g in ["A", "B"]:
        sub = df[df["group"] == g]
        n = len(sub)
        c = int(sub["converted"].sum()) if n else 0
        out[g] = {
            "visitors": n,
            "conversions": c,
            "non_converted": n - c,
            "rate": c / n if n else np.nan,
            "revenue": float(sub["revenue"].sum()) if n else 0.0,
            "rpv": float(sub["revenue"].sum()) / n if n else np.nan,
            "bounce_rate": float(sub["bounce"].mean()) if n else np.nan,
            "avg_duration": float(sub["session_duration"].mean()) if n else np.nan,
            "avg_pages": float(sub["page_views"].mean()) if n else np.nan,
        }
    return out


def lift_metrics(sa, sb):
    """Absolute difference (percentage points) and relative lift (%)."""
    ra, rb = sa["rate"], sb["rate"]
    abs_diff_pp = (rb - ra) * 100
    rel_lift = (rb - ra) / ra * 100 if ra and not np.isnan(ra) else np.nan
    return abs_diff_pp, rel_lift


def two_proportion_test(ca, na, cb, nb, alpha=0.05):
    """Pooled two-proportion z-test, chi-square, Fisher, and Wald/Newcombe CIs."""
    res = {"valid": False}
    if na == 0 or nb == 0:
        return res
    pa, pb = ca / na, cb / nb
    res["valid"] = True
    res["pa"], res["pb"] = pa, pb
    try:
        z, p = proportions_ztest([cb, ca], [nb, na], alternative="two-sided")
    except Exception:
        z, p = np.nan, np.nan
    res["z"], res["p_value"] = float(z), float(p)

    table = np.array([[ca, na - ca], [cb, nb - cb]])
    if (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
        chi2, chi_p, _, _ = stats.chi2_contingency(table, correction=False)
        res["chi2"], res["chi2_p"] = float(chi2), float(chi_p)
    else:
        res["chi2"], res["chi2_p"] = np.nan, np.nan
    res["fisher_p"] = float(stats.fisher_exact(table)[1])

    # Confidence interval for (pB - pA), Newcombe method (robust).
    try:
        lo, hi = confint_proportions_2indep(cb, nb, ca, na, method="newcomb",
                                            compare="diff", alpha=alpha)
    except Exception:
        se = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        zc = stats.norm.ppf(1 - alpha / 2)
        lo, hi = (pb - pa) - zc * se, (pb - pa) + zc * se
    res["diff_ci"] = (float(lo), float(hi))

    # Individual CIs (Wilson).
    res["ci_a"] = tuple(map(float, proportion_confint(ca, na, alpha=alpha, method="wilson")))
    res["ci_b"] = tuple(map(float, proportion_confint(cb, nb, alpha=alpha, method="wilson")))

    # Relative lift CI via delta method on log risk ratio.
    if ca > 0 and cb > 0:
        rr = pb / pa
        se_log = np.sqrt((1 - pb) / (nb * pb) + (1 - pa) / (na * pa))
        zc = stats.norm.ppf(1 - alpha / 2)
        res["rel_lift_ci"] = ((rr * np.exp(-zc * se_log) - 1) * 100,
                              (rr * np.exp(zc * se_log) - 1) * 100)
    else:
        res["rel_lift_ci"] = (np.nan, np.nan)

    res["significant"] = bool(p < alpha) if not np.isnan(p) else False
    # Cohen's h effect size
    res["cohens_h"] = float(2 * np.arcsin(np.sqrt(pb)) - 2 * np.arcsin(np.sqrt(pa)))
    # Observed power at the observed effect
    try:
        h = abs(res["cohens_h"])
        res["observed_power"] = float(NormalIndPower().power(
            effect_size=h, nobs1=na, alpha=alpha, ratio=nb / na)) if h > 0 else alpha
    except Exception:
        res["observed_power"] = np.nan
    return res


def required_sample_size(baseline, mde, alpha=0.05, power=0.80, mde_type="relative",
                         allocation_b=0.5):
    """Per-group sample size for a two-sided two-proportion test."""
    if mde_type == "relative":
        target = baseline * (1 + mde)
    else:
        target = baseline + mde
    if not (0 < baseline < 1) or not (0 < target < 1) or target == baseline:
        return None
    es = proportion_effectsize(target, baseline)
    ratio = allocation_b / (1 - allocation_b)
    n1 = NormalIndPower().solve_power(effect_size=abs(es), alpha=alpha, power=power,
                                      ratio=ratio, alternative="two-sided")
    return {"n_control": int(np.ceil(n1)), "n_treatment": int(np.ceil(n1 * ratio)),
            "target_rate": target, "effect_size": float(es)}


def srm_check(df, expected_a=0.5, threshold=0.001):
    """Sample ratio mismatch via chi-square goodness of fit."""
    na = int((df["group"] == "A").sum())
    nb = int((df["group"] == "B").sum())
    total = na + nb
    if total == 0:
        return {"valid": False}
    exp = [total * expected_a, total * (1 - expected_a)]
    chi2, p = stats.chisquare([na, nb], f_exp=exp)
    return {"valid": True, "na": na, "nb": nb, "chi2": float(chi2), "p_value": float(p),
            "mismatch": bool(p < threshold), "threshold": threshold}


def validate_experiment(df, alpha=0.05, power=0.8, mde=0.10, expected_a=0.5,
                        start=None, end=None, min_days=7):
    """Return a list of (severity, check, message). severity: ok / warn / fail."""
    checks = []
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        checks.append(("fail", "Schema", f"Missing columns: {', '.join(missing_cols)}"))
        return checks
    checks.append(("ok", "Schema", "All required columns are present."))

    # Missing values
    miss = df[REQUIRED_COLUMNS].isna().sum()
    miss = miss[miss > 0]
    if len(miss):
        checks.append(("fail", "Missing values",
                       "Missing values found: " + ", ".join(f"{k}={v}" for k, v in miss.items())))
    else:
        checks.append(("ok", "Missing values", "No missing values."))

    # Duplicates
    dups = int(df["user_id"].duplicated().sum())
    if dups:
        checks.append(("fail", "Duplicate user IDs",
                       f"{dups:,} duplicate user_id rows. Users may be counted twice or exposed to both variants."))
    else:
        checks.append(("ok", "Duplicate user IDs", "All user IDs are unique."))

    # Invalid groups
    bad_groups = int((~df["group"].isin(["A", "B"])).sum())
    if bad_groups:
        checks.append(("fail", "Group labels", f"{bad_groups:,} rows have a group other than A or B."))
    else:
        checks.append(("ok", "Group labels", "All rows are labelled A or B."))

    # Invalid conversion
    conv = pd.to_numeric(df["converted"], errors="coerce")
    bad_conv = int((~conv.isin([0, 1])).sum())
    if bad_conv:
        checks.append(("fail", "Conversion values", f"{bad_conv:,} rows have converted not in {{0, 1}}."))
    else:
        checks.append(("ok", "Conversion values", "Conversion flag is strictly 0/1."))

    # Revenue consistency
    rev = pd.to_numeric(df["revenue"], errors="coerce")
    neg = int((rev < 0).sum())
    rev_no_conv = int(((conv == 0) & (rev > 0)).sum())
    if neg or rev_no_conv:
        checks.append(("warn", "Revenue consistency",
                       f"{neg:,} negative revenue rows; {rev_no_conv:,} non-converted users with revenue."))
    else:
        checks.append(("ok", "Revenue consistency", "Revenue is non-negative and only on conversions."))

    # SRM
    srm = srm_check(df[df["group"].isin(["A", "B"])], expected_a)
    if srm["valid"]:
        if srm["mismatch"]:
            checks.append(("fail", "Sample ratio mismatch",
                           f"SRM detected (chi-square p = {srm['p_value']:.2e}, A={srm['na']:,}, B={srm['nb']:,}). "
                           "Assignment may be broken; do not trust the result."))
        else:
            checks.append(("ok", "Sample ratio mismatch",
                           f"No SRM detected (chi-square p = {srm['p_value']:.4f}, A={srm['na']:,}, B={srm['nb']:,}). "
                           "This is evidence against a gross assignment problem, not proof of good randomization."))
        # Practical imbalance
        total = srm["na"] + srm["nb"]
        share_a = srm["na"] / total
        if abs(share_a - expected_a) > 0.02:
            checks.append(("warn", "Allocation balance",
                           f"Group A share is {share_a:.1%} vs expected {expected_a:.0%}."))

    # Covariate balance (device / source) -- randomization sanity check
    for col in ["device", "traffic_source"]:
        ct = pd.crosstab(df[col], df["group"])
        if ct.shape[0] > 1 and ct.shape[1] == 2 and (ct.values.sum(axis=0) > 0).all():
            _, p, _, _ = stats.chi2_contingency(ct)
            if p < 0.01:
                checks.append(("warn", f"Covariate balance: {col}",
                               f"{col} mix differs between groups (p = {p:.4f}). Randomization may be biased."))
            else:
                checks.append(("ok", f"Covariate balance: {col}",
                               f"{col} mix looks similar across groups (p = {p:.3f})."))

    # Sample size
    base = df.loc[df["group"] == "A", "converted"].mean()
    if pd.notna(base) and 0 < base < 1:
        req = required_sample_size(base, mde, alpha, power, "relative", 1 - expected_a)
        if req:
            na = int((df["group"] == "A").sum())
            nb = int((df["group"] == "B").sum())
            if na < req["n_control"] or nb < req["n_treatment"]:
                checks.append(("warn", "Sample size",
                               f"Insufficient sample for the planned MDE: need {req['n_control']:,} / "
                               f"{req['n_treatment']:,} per group, have {na:,} / {nb:,}."))
            else:
                checks.append(("ok", "Sample size",
                               f"Sample meets the planned requirement ({req['n_control']:,} per group needed)."))

    # Duration
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.notna().any():
        days = (ts.max() - ts.min()).days + 1
        if days < min_days:
            checks.append(("warn", "Experiment duration",
                           f"Only {days} day(s) of data. Run at least {min_days} days to cover weekly cycles."))
        else:
            checks.append(("ok", "Experiment duration", f"{days} days of data."))
        if start is not None and end is not None:
            out = int(((ts.dt.date < start) | (ts.dt.date > end)).sum())
            if out:
                checks.append(("warn", "Date window",
                               f"{out:,} rows fall outside the configured start/end dates."))
    else:
        checks.append(("fail", "Timestamps", "Timestamps could not be parsed."))
    return checks


def segment_table(df, col, alpha=0.05):
    """Per-segment A/B comparison with p-values."""
    rows = []
    for seg, sub in df.groupby(col):
        a = sub[sub["group"] == "A"]["converted"]
        b = sub[sub["group"] == "B"]["converted"]
        if len(a) == 0 or len(b) == 0:
            continue
        r = two_proportion_test(int(a.sum()), len(a), int(b.sum()), len(b), alpha)
        ra, rb = a.mean(), b.mean()
        rows.append({
            col: seg, "Visitors A": len(a), "Visitors B": len(b),
            "Rate A (%)": ra * 100, "Rate B (%)": rb * 100,
            "Diff (pp)": (rb - ra) * 100,
            "Lift (%)": (rb - ra) / ra * 100 if ra > 0 else np.nan,
            "p-value": r["p_value"],
            "CI low (pp)": r["diff_ci"][0] * 100, "CI high (pp)": r["diff_ci"][1] * 100,
        })
    out = pd.DataFrame(rows)
    if len(out):
        m = len(out)
        out["p-value (Bonferroni)"] = (out["p-value"] * m).clip(upper=1.0)
        out["Significant (adj.)"] = np.where(out["p-value (Bonferroni)"] < alpha, "Yes", "No")
    return out


def bootstrap_revenue_ci(df, alpha=0.05, n_boot=2000, seed=0):
    """Bootstrap CI for difference in revenue per visitor (B - A)."""
    a = df.loc[df["group"] == "A", "revenue"].to_numpy()
    b = df.loc[df["group"] == "B", "revenue"].to_numpy()
    if len(a) == 0 or len(b) == 0:
        return None
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    t, p = stats.ttest_ind(b, a, equal_var=False)
    return {"diff": float(b.mean() - a.mean()), "ci": (float(lo), float(hi)), "welch_p": float(p)}
