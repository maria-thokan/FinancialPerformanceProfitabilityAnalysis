
import pandas as pd
import numpy as np
from pathlib import Path

def load_and_clean(path):
    df = pd.read_excel(path)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.drop_duplicates(subset=['Transaction_ID'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Year-Month'] = df['Date'].dt.to_period('M').astype(str)
    mask_rev = (df['Category']=='Revenue') & (df['Margin_Pct'].isnull())
    df.loc[mask_rev, 'Margin_Pct'] = (df.loc[mask_rev, 'Profit_Margin']/df.loc[mask_rev,'Amount']).round(4)
    df.loc[df['Category']=='Expense','Margin_Pct'] = np.nan
    return df

def monthly_summary(df):
    return df.groupby('Year-Month').apply(lambda g: pd.Series({
        'Total_Revenue': g.loc[g['Category']=='Revenue','Amount'].sum(),
        'Total_Expense': g.loc[g['Category']=='Expense','Amount'].sum(),
        'Net_Profit': g['Profit_Margin'].sum()
    })).reset_index()

def forecast_linear(monthly_df, months_ahead=6):
    monthly_df = monthly_df.sort_values('Year-Month').reset_index(drop=True)
    monthly_df['idx'] = np.arange(len(monthly_df))
    coeffs = np.polyfit(monthly_df['idx'].values, monthly_df['Total_Revenue'].values, 1)
    slope, intercept = coeffs[0], coeffs[1]
    future_idx = np.arange(len(monthly_df), len(monthly_df)+months_ahead)
    future_months = pd.period_range(start=pd.Period(monthly_df['Year-Month'].iloc[-1]) + 1, periods=months_ahead, freq='M').astype(str)
    forecast = pd.DataFrame({
        'Year-Month': future_months,
        'Forecast_Revenue': (slope * future_idx + intercept).round(2)
    })
    return forecast, slope, intercept

def scenario_expense_increase(df, increase_pct=0.10):
    df_scenario = df.copy()
    df_scenario.loc[df_scenario['Category']=='Expense','Amount_scenario'] = df_scenario.loc[df_scenario['Category']=='Expense','Amount'] * (1+increase_pct)
    df_scenario.loc[df_scenario['Category']=='Revenue','Amount_scenario'] = df_scenario.loc[df_scenario['Category']=='Revenue','Amount']
    df_scenario['Profit_Margin_scenario'] = df_scenario.apply(lambda r: r['Profit_Margin'] if r['Category']=='Revenue' else -r['Amount_scenario'], axis=1)
    scenario_monthly = df_scenario.groupby('Year-Month').apply(lambda g: pd.Series({
        'Total_Revenue': g.loc[g['Category']=='Revenue','Amount_scenario'].sum(),
        'Total_Expense': g.loc[g['Category']=='Expense','Amount_scenario'].sum(),
        'Net_Profit': g['Profit_Margin_scenario'].sum()
    })).reset_index()
    return scenario_monthly

if __name__ == "__main__":
    
    base = Path(__file__).parent
    raw = base / 'raw_financial_data.xlsx'
    df = load_and_clean(raw)


    monthly = monthly_summary(df)
    forecast, slope, intercept = forecast_linear(monthly, 6)
    scenario = scenario_expense_increase(df, 0.10)
    print("Forecast slope:", slope, "Intercept:", intercept)
    print("Forecast (first few rows):")
    print(forecast.head())
    print("Scenario +10% expenses (first few rows):")
    print(scenario.head())
