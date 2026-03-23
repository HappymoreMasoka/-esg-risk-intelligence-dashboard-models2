import numpy as np
import pandas as pd


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["date_year"] = df["Date"].dt.year
        df["date_month"] = df["Date"].dt.month
        df["date_quarter"] = df["Date"].dt.quarter
        df["date_is_year_end"] = df["Date"].dt.is_year_end.astype(float)
        df = df.drop(columns=["Date"])

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6

    if {"CO2_emissions", "Total_assets"}.issubset(df.columns):
        df["emissions_intensity"] = df["CO2_emissions"] / (df["Total_assets"] + eps)

    if {"Energy_use", "Total_assets"}.issubset(df.columns):
        df["energy_intensity"] = df["Energy_use"] / (df["Total_assets"] + eps)

    if {"Water_use", "Total_assets"}.issubset(df.columns):
        df["water_intensity"] = df["Water_use"] / (df["Total_assets"] + eps)

    if {"Water_recycle", "Water_use"}.issubset(df.columns):
        df["water_recycle_ratio"] = df["Water_recycle"] / (df["Water_use"] + eps)

    if {"Scope_1", "Scope_2"}.issubset(df.columns):
        df["total_scope_emissions"] = df["Scope_1"] + df["Scope_2"]

    if {"Net_income", "Total_assets"}.issubset(df.columns):
        df["profitability_ratio"] = df["Net_income"] / (df["Total_assets"] + eps)

    if "Total_assets" in df.columns:
        df["log_total_assets"] = np.log1p(df["Total_assets"].clip(lower=0))

    if "Market_cap" in df.columns:
        df["log_market_cap"] = np.log1p(df["Market_cap"].clip(lower=0))

    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = add_date_features(df)
    df = add_engineered_features(df)
    return df