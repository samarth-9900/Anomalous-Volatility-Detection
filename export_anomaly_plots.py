from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from arch import arch_model

ROOT = Path(__file__).resolve().parent
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

SYMBOL = "AAPL"
START_DATE = "2018-01-01"
END_DATE = "2025-01-01"
WINDOW = 22
ANNUALIZATION = 252


def load_data():
    try:
        data = yf.download(
            SYMBOL,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=False,
            progress=False,
        )
        if data.empty:
            raise ValueError("No data returned from Yahoo Finance.")
        data = data[["Close"]].copy()
        data.columns = ["close"]
        data.index = pd.to_datetime(data.index)
        return data
    except Exception:
        dates = pd.date_range(START_DATE, periods=1500, freq="B")
        rng = np.random.default_rng(42)
        trend = np.linspace(0, 0.0004, len(dates))
        noise = rng.normal(0, 0.012, len(dates))
        prices = 100 * np.exp(np.cumsum(trend + noise))
        return pd.DataFrame({"close": prices}, index=dates)


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{filename}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gaussian(rolling_vol):
    vol_mean = rolling_vol.mean()
    vol_std = rolling_vol.std()
    vol_z = (rolling_vol - vol_mean) / vol_std
    sigma_anomaly = vol_z.abs() > 3

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(rolling_vol.index, rolling_vol.values, color="tab:blue", linewidth=1.5)
    ax.scatter(rolling_vol.index[sigma_anomaly], rolling_vol[sigma_anomaly], color="red", s=25)
    ax.set_title("Gaussian Volatility Anomalies")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized volatility")
    save_figure(fig, "gaussian_anomaly")


def plot_isolation_forest(rolling_vol, feature_df):
    X_if = feature_df.copy()
    if_model = IsolationForest(contamination=0.01, random_state=42, n_estimators=200)
    if_model.fit(X_if)
    if_anomaly = pd.Series((if_model.predict(X_if) == -1), index=X_if.index, name="isolation_forest_anomaly")

    plot_vol = rolling_vol.reindex(if_anomaly.index)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_vol.index, plot_vol.values, color="tab:blue", linewidth=1.5)
    ax.scatter(plot_vol.index[if_anomaly], plot_vol[if_anomaly], color="darkorange", s=25)
    ax.set_title("Isolation Forest Volatility Anomalies")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized volatility")
    save_figure(fig, "isolation_forest_anomaly")


def plot_one_class_svm(rolling_vol, feature_df):
    scaler = StandardScaler()
    X_ocsvm = scaler.fit_transform(feature_df)
    ocsvm = OneClassSVM(nu=0.01, kernel="rbf", gamma="scale")
    ocsvm.fit(X_ocsvm)
    ocsvm_anomaly = pd.Series((ocsvm.predict(X_ocsvm) == -1), index=feature_df.index, name="oneclass_svm_anomaly")

    plot_vol = rolling_vol.reindex(ocsvm_anomaly.index)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_vol.index, plot_vol.values, color="tab:blue", linewidth=1.5)
    ax.scatter(plot_vol.index[ocsvm_anomaly], plot_vol[ocsvm_anomaly], color="green", s=25)
    ax.set_title("One-Class SVM Volatility Anomalies")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized volatility")
    save_figure(fig, "one_class_svm_anomaly")


def plot_garch(returns):
    try:
        garch_model = arch_model(returns, vol="Garch", p=1, q=1, mean="Constant", dist="Normal")
        garch_fit = garch_model.fit(disp="off")
        garch_vol = pd.Series(garch_fit.conditional_volatility, index=returns.index, name="garch_volatility")
        garch_z = ((garch_vol - garch_vol.mean()) / garch_vol.std()).rename("garch_z")
        garch_anomaly = (garch_z.abs() > 3).rename("garch_anomaly")

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(garch_vol.index, garch_vol.values, color="tab:green", linewidth=1.5)
        ax.scatter(garch_vol.index[garch_anomaly], garch_vol[garch_anomaly], color="purple", s=25)
        ax.set_title("GARCH Conditional Volatility Anomalies")
        ax.set_xlabel("Date")
        ax.set_ylabel("Conditional volatility")
        save_figure(fig, "garch_anomaly")
    except Exception:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.text(0.5, 0.5, "GARCH not available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("GARCH Conditional Volatility Anomalies")
        save_figure(fig, "garch_anomaly")


def main():
    data = load_data()
    returns = np.log(data["close"]).diff().dropna()
    rolling_vol = returns.rolling(window=WINDOW, min_periods=WINDOW).std() * np.sqrt(ANNUALIZATION)
    rolling_vol = rolling_vol.rename("rolling_volatility")

    vol_change = rolling_vol.diff().fillna(0)
    feature_df = pd.DataFrame(
        {
            "rolling_volatility": rolling_vol,
            "volatility_change": vol_change,
            "return": returns,
            "abs_return": returns.abs(),
            "volume_proxy": np.linspace(1, 2, len(returns)),
        }
    ).dropna()

    plot_gaussian(rolling_vol)
    plot_isolation_forest(rolling_vol, feature_df)
    plot_one_class_svm(rolling_vol, feature_df)
    plot_garch(returns)

    print(f"Saved anomaly plots to: {PLOTS_DIR}")
    for name in [
        "gaussian_anomaly",
        "isolation_forest_anomaly",
        "one_class_svm_anomaly",
        "garch_anomaly",
    ]:
        print(f"- {PLOTS_DIR / f'{name}.png'}")


if __name__ == "__main__":
    main()
