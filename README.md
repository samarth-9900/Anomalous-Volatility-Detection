# Anomalous Volatility Detection

This project explores a few practical ways to detect anomalous volatility in financial time series. The goal is to identify unusually large changes in market volatility and highlight them on a time series plot so they are easy to interpret.

The workflow is intentionally simple:

1. Download or simulate price data
2. Compute log returns
3. Estimate rolling volatility
4. Flag abnormal periods using several methods
5. Export the visual outputs as PNG files for presentation or reporting

---

## Why this matters

Volatility is often the main signal behind market stress. In practice, unusually high volatility may reflect:

- earnings surprises or macro news shocks
- sudden liquidity stress
- risk-off sentiment shifts
- structural regime changes

This notebook compares several anomaly-detection approaches on the same volatility series so the reader can see how each model responds to extremes.

---

## Export all anomaly plots to PNG

To generate the saved plot images in the `plots` folder, run:

```bash
python export_anomaly_plots.py
```

This creates four PNG files:

- `plots/gaussian_anomaly.png`
- `plots/isolation_forest_anomaly.png`
- `plots/one_class_svm_anomaly.png`
- `plots/garch_anomaly.png`

These images can then be reused in reports, presentations, or documentation.

---

## Method 1: Gaussian Z-score rule

The simplest approach is to treat volatility as a random variable and compute a Z-score:

$$
Z_t = \frac{\sigma_t - \mu_{\sigma}}{s_{\sigma}}
$$

If $|Z_t| > 3$, the observation is flagged as a volatility anomaly. This is fast, interpretable, and useful as a baseline.

![Gaussian volatility anomalies](plots/gaussian_anomaly.png)

### Interpretation

This method works well when volatility is roughly stable and behaves like a normal distribution around its mean. It flags only very large deviations, which makes it easy to explain to non-technical audiences. However, it can miss anomalies when volatility has structural changes or heavy-tailed behavior.

---

## Method 2: Isolation Forest

Isolation Forest is an unsupervised anomaly detector that tries to isolate unusual observations from the rest of the data. It does not assume a Gaussian distribution. Instead, it builds a feature set from volatility, volatility changes, returns, and related signals, then identifies points that are much easier to isolate than normal observations.

![Isolation Forest volatility anomalies](plots/isolation_forest_anomaly.png)

### Interpretation

This model is useful when the data distribution is not well described by a simple Gaussian rule. It can detect unusual combinations of volatility and return behavior that are not necessarily extreme on one metric alone. The flagged points often capture periods of sudden stress or unusual market structure.

---

## Method 3: One-Class SVM

One-Class SVM learns a boundary around normal behavior and treats observations outside that boundary as anomalies. It is a geometric method rather than a statistical one.

![One-Class SVM volatility anomalies](plots/one_class_svm_anomaly.png)

### Interpretation

This approach is useful for identifying observations that fall far away from the normal region in feature space. It tends to be more flexible than a Z-score-based method and can capture nonlinear patterns in volatility behavior. In practice, it may flag more events because it reacts to the structure of the whole feature set, not just a single distributional threshold.

---

## Method 4: GARCH(1,1)

The GARCH(1,1) model models conditional variance directly:

$$
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
$$

This is a classic time-series model for volatility clustering, where large shocks tend to be followed by periods of elevated volatility.

![GARCH conditional volatility anomalies](plots/garch_anomaly.png)

### Interpretation

GARCH is especially relevant when volatility clusters over time. It is a more economically grounded framework than a simple rolling-window Z-score because it accounts for persistence in variance. In markets, this is often a realistic assumption: volatility tends to remain elevated after large shocks.

---

## Summary

Across the four methods, the goal is the same: highlight periods where volatility becomes unusually large relative to normal behavior. The Gaussian method is the simplest and most transparent; Isolation Forest and One-Class SVM are more flexible unsupervised detectors; and GARCH captures the serial dependence and clustering that are common in financial volatility.

This comparison is valuable because no single anomaly method is universally best. The correct choice depends on the signal you want to isolate, the assumptions you are comfortable making, and how much interpretability you need in the final result.

---

## Project files

- `model_1.ipynb` — main notebook containing the analysis
- `export_anomaly_plots.py` — script to export the anomaly plots as PNG files
- `plots/` — generated chart outputs
