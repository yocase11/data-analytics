import pandas as pd
import numpy as np


def _base_assumptions(prices_df: pd.DataFrame):
    df = prices_df.copy()
    # default middlemen margin (fraction of retail price)
    df["price_base"] = df["price"]
    # assume a per-unit cost for production as a fraction of price (configurable in callers)
    # callers may overwrite 'cost_per_unit' column if they have better data
    if "cost_per_unit" not in df.columns:
        df["cost_per_unit"] = df["price"] * 0.4
    df["quantity"] = df.get("quantity", pd.Series(1, index=df.index))
    return df


def simulate_direct_market(prices_df: pd.DataFrame, margin_reduction=0.2, cost_percent_change=0.0):
    """Simulate scenario where middlemen take less margin and compute farmer profit.

    margin_reduction: fraction (0-1) of the middlemen margin removed (i.e., more revenue to farmer)
    cost_percent_change: fractional change to production cost (e.g., -0.1 if costs drop 10%)

    Returns DataFrame with columns: date, district, crop, price_base, price_direct, quantity,
      cost_per_unit, revenue_base, revenue_direct, profit_base, profit_direct
    """
    df = _base_assumptions(prices_df)
    # assume middlemen take 10% of the price normally; margin_reduction reduces that share
    base_middleman_share = 0.10
    df["price_direct"] = df["price_base"] * (1 + margin_reduction * base_middleman_share)

    # adjust costs if cost_percent_change provided
    df["cost_per_unit_scenario"] = df["cost_per_unit"] * (1 + cost_percent_change)

    df["revenue_base"] = df["price_base"] * df["quantity"]
    df["revenue_direct"] = df["price_direct"] * df["quantity"]

    df["profit_base"] = (df["price_base"] - df["cost_per_unit"]) * df["quantity"]
    df["profit_direct"] = (df["price_direct"] - df["cost_per_unit_scenario"]) * df["quantity"]
    return df


def what_if_digital_access(prices_df: pd.DataFrame, adoption_rate=0.5, premium_if_adopt=0.05):
    """Simulate partial adoption of platforms that give better prices and compute impacts.

    adoption_rate: fraction of farmers who adopt direct-to-market tools
    premium_if_adopt: additional fractional price improvement for adopters
    """
    df = _base_assumptions(prices_df)
    # adopters get a price premium, non-adopters keep base price
    df["price_improved"] = df["price_base"] * (1 + premium_if_adopt)
    # effective price is weighted by adoption rate
    df["price_effective"] = df["price_base"] * (1 - adoption_rate) + df["price_improved"] * adoption_rate
    df["revenue_base"] = df["price_base"] * df["quantity"]
    df["revenue_effective"] = df["price_effective"] * df["quantity"]
    df["profit_base"] = (df["price_base"] - df["cost_per_unit"]) * df["quantity"]
    df["profit_effective"] = (df["price_effective"] - df["cost_per_unit"]) * df["quantity"]
    return df


def summarize_impact(df_base: pd.DataFrame, df_scenario: pd.DataFrame, groupby_cols=None):
    """Aggregate baseline and scenario dataframes and return impact summary.

    groupby_cols: list of columns to group by (e.g., ['district','crop'] or ['date'])
    Returns DataFrame with columns: group keys, revenue_base, revenue_scenario, revenue_delta,
      profit_base, profit_scenario, profit_delta, pct_profit_change
    """
    if groupby_cols is None:
        groupby_cols = ["date"]
    agg_cols = {
        "revenue_base": "sum",
        "revenue_direct": "sum" if "revenue_direct" in df_scenario.columns else "sum",
        "revenue_effective": "sum" if "revenue_effective" in df_scenario.columns else "sum",
        "profit_base": "sum",
        "profit_direct": "sum" if "profit_direct" in df_scenario.columns else "sum",
        "profit_effective": "sum" if "profit_effective" in df_scenario.columns else "sum",
    }

    # prepare base aggregation
    base = df_base.copy()
    base_agg = base.groupby(groupby_cols).agg({"revenue_base": "sum", "profit_base": "sum"}).reset_index()

    # prepare scenario aggregation — try to find the scenario revenue/profit column
    scen = df_scenario.copy()
    if "revenue_direct" in scen.columns:
        scen_agg = scen.groupby(groupby_cols).agg({"revenue_direct": "sum", "profit_direct": "sum"}).reset_index()
        scen_agg = scen_agg.rename(columns={"revenue_direct": "revenue_scenario", "profit_direct": "profit_scenario"})
    elif "revenue_effective" in scen.columns:
        scen_agg = scen.groupby(groupby_cols).agg({"revenue_effective": "sum", "profit_effective": "sum"}).reset_index()
        scen_agg = scen_agg.rename(columns={"revenue_effective": "revenue_scenario", "profit_effective": "profit_scenario"})
    else:
        # fallback: try to sum any revenue/profit columns
        scen_agg = scen.groupby(groupby_cols).agg({"revenue_base": "sum", "profit_base": "sum"}).reset_index()
        scen_agg = scen_agg.rename(columns={"revenue_base": "revenue_scenario", "profit_base": "profit_scenario"})

    merged = base_agg.merge(scen_agg, on=groupby_cols, how="outer").fillna(0)
    merged["revenue_delta"] = merged["revenue_scenario"] - merged["revenue_base"]
    merged["profit_delta"] = merged["profit_scenario"] - merged["profit_base"]
    # percent change relative to base (safe divide)
    merged["pct_profit_change"] = np.where(
        merged["profit_base"] == 0,
        np.nan,
        merged["profit_delta"] / (merged["profit_base"].replace({0: np.nan}))
    )
    return merged
