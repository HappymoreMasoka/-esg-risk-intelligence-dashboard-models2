import pandas as pd


REQUIRED_COLUMNS = [
    "Identifier (RIC)",
    "Company Name",
    "Date",
    "ESG_score",
    "Social_score",
    "Gov_score",
    "Env_score",
    "BVPS",
    "Market_cap",
    "Shares",
    "Industry",
    "Net_income",
    "RETURN_ON_ASSET",
    "QUICK_RATIO",
    "ASSET_GROWTH",
    "FNCL_LVRG",
    "PE_RATIO",
    "Scope_1",
    "Scope_2",
    "CO2_emissions",
    "Energy_use",
    "Water_use",
    "Water_recycle",
    "Toxic_chem_red",
    "Injury_rate",
    "Women_Employees",
    "Human_Rights",
    "Strikes",
    "Turnover_empl",
    "Board_Size",
    "Shareholder_Rights",
    "Board_gen_div",
    "Bribery",
    "Recycling_Initiatives",
    "Total_assets",
]


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")