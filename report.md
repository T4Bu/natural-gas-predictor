# Machine Learning App for Commodity Price Prediction

Ben Bosco

Computer Science 311

Study.com

March 28, 2026

---

## 1. Name and Purpose of the App

GasPredict is a machine learning application built with Python aimed at predicting the prices of natural gas. It utilizes and downloads the current and past market data of natural gas futures (NG=F) from Yahoo Finance and builds a set of features using technical indicators. It then trains two models — Random Forest and Support Vector Regression (SVR) — and gives predictions of the closing price 5 days into the future for the next 5 trading days. The application attempts to prove that supervised machine learning techniques can be used for commodity price forecasting. It gives predictions and provides the user with metrics and visuals to evaluate the reliability of the models.

## 2. Algorithms Used

In terms of machine learning algorithms for my application, I opted for two supervised learning algorithms:

**Random Forest Regression** — This is my primary model. Random Forest is an ensemble learning approach that, during training, builds several decision trees, then averages the predictions from all of them (Breiman 2001). I chose this method for a number of reasons: it effectively learns non-linear interactions between features and target variables, is somewhat robust to outliers (and since we are dealing with commodity prices, that is a frequent occurrence, it is important), and has interpretability due to the built-in feature importance rankings that it provides. Additionally, Random Forest is less likely to overfit than a single decision tree, and it also requires less hyperparameter tuning to perform well. I set the model to have 300 estimators, a max depth of 15, and a min samples split of 5 for the best trade-off between model complexity and generalization.

**Support Vector Regression (SVR)** — This is the model I chose for contrasts. SVR, in regard to regression, uses Support Vector Machines, wherein a hyperplane that best fits the data is determined within a certain margin of tolerance (Smola & Scholkopf 2004). To use the RBF (radial basis function) kernel, I applied this method in order to encompass non-linear interactions within the data. I included SVR in order to present a counterpart approach in contrast to the Random Forest that builds an ensemble from decision trees — SVR operates in a transformed feature space via the use of kernel methods, which provides a completely different approach to the same prediction problem.

## 3. Dataset Information

### 3.1 Dataset Source
With the aid of the `yfinance` Python library, I obtained the dataset from Yahoo Finance, using the ticker symbol **NG=F**, which corresponds to the Henry Hub Natural Gas Futures contract.

  - **Source:** Yahoo Finance (https://finance.yahoo.com)

  - **Method of Access:** `yfinance` Python API

### 3.2 Number of Records

The dataset consists of **4,084 trading days** of historical data, from January 2010 to March 2026. My dataset after feature engineering, and after the removal of rows with missing data due to rolling windows, contains **4,030 samples**.

### 3.3 Number of Features

From the raw OHLCV (Open, High, Low, Close, Volume) data, I engineered **28 features**.

### 3.4 Feature Description

| Feature Name | Description | Data Type |

|---|---|---|

| Return_1d | 1-day percentage return | float64 |

| Return_5d | 5-day percentage return | float64 |

| Return_21d | 21-day percentage return | float64 |

| SMA_5 | 5-day SMA | float64 |

| SMA_10 | 10-day SMA | float64 |

| SMA_21 | 21-day SMA | float64 |

| SMA_50 | 50-day SMA | float64 |

| Close_to_SMA_5 | Close price to 5-day SMA ratio | float64 |

| Close_to_SMA_10 | Close price to 10-day SMA ratio | float64  |

| Close_to_SMA_21 | Close price to 21-day SMA ratio | float64 |

| Close_to_SMA_50 | Close price to 50-day SMA ratio | float64 |

| EMA_12 | 12-day EMA | float64 |

| EMA_26 | 26-day EMA | float64 |

| MACD | Moving average convergence divergence | float64 |

| MACD_Signal | MACD 9-day EMA (signal line) | float64 |

| Volatility_21d | 21-day rolling standard deviation of returns | float64 |

| BB_Upper | Upper Bollinger Band (SMA_21 + 2 std ) | float64 |

| BB_Lower | Lower Bollinger Band (SMA_21 - 2 std) | float64 |

| BB_Width | Bollinger Band width / SMA | float64 |

| RSI_14 | 14-day RSI | float64 |

| Volume_SMA_21 | 21-day average volume | float64 |

| Volume_Ratio | Current volume relative to 21-day average | float64 |

| HL_Range | High-low range as proportion of closing price | float64 |

| Month | Calendar month (1-12) for seasonality | int32 |

| Close_Lag_1 | Closing price 1 day prior | float64 |

| Close_Lag_2 | Closing price 2 days prior | float64 |

| Close_Lag_3 | Closing price 3 days prior | float64 |

| Close_Lag_5 | Closing price 5 days prior | float64 |

### 3.5 Preprocessing Steps

To process the raw data, I took the following steps:

1. **Data Cleaning:** I audited the dataset for incomplete records. Yahoo Finance returned records sporadically for dates with market closures, and I dealt with these by using the `dropna()` operation post feature engineering.

2. **Feature Engineering:** I obtained twenty-eight features from the five base OHLCV columns, spanning across technical indicators (e.g. RSI, MACD, and Bollinger Band), rolling stats (e.g. moving average and volatility), and a time-based feature (i.e. month) to account for seasonality in the demand for natural gas.

3. **Construction of Target Variable:** I derived the target variable by shifting the closing price column backward by 5, representing the price 5 trading days ahead.

4. **Feature Scaling:** I standardized (zero mean, unit variance) all the features for the SVR model using `StandardScaler`. For the Random Forest model, no feature scaling was needed as its split mechanism is tree-based.

5. **Temporal Ordering:** I organized the data chronologically and applied `TimeSeriesSplit` for cross-validation to mitigate the risk of future data leakage into the training set.

## 4. Library, Toolkit, and Framework Catalog

| Library | Version | Role |

|---|---|---|

| **yfinance** | >= 0.2.0 | Downloads historical market data from Yahoo Finance. Provides and simple Python interface to access OHLCV price data for natural gas futures ticker (NG=F). |

| **pandas** | >= 2.0.0 | Data manipulation library core. Used for DataFrame creation and manipulation, rolling statistics computation, time series index handling, and feature matrix preparation. |

| **NumPy** | >= 1.24.0 | Library for numerical computing used for array manipulation, mathematical computation by RMSE (square root), and general numerical array computation throughout the pipeline. |

| **scikit-learn** | >= 1.3.0 | Framework for machine learning. Provides implementations of random forest and SVR (support vector regression), `StandardScaler` for feature normalization, `TimeSeriesSplit` for cross-validation, and metrics for evaluating models (`mean_absolute_error`, `mean_squared_error`, `r2_score`). |

| **Matplotlib** | >= 3.7.0 | Library for plotting graphics. Used to generate all six visualisation charts, including time series plots, bar chart, histogram, scatter plots, etc. |

| **seaborn** | >= 0.12.0 | Library for statistical visualization based on Matplotlib. Used for dummy styling plots (whitegrid theme). |

## 5. Application Design and Implementation

I designed a the application as a modular pipeline containing six distinct stages. The overall data flow is illustrated below:

```

Yahoo Finance API

       |

       v

 [1. Data Acquisition]  -->  Raw OHLCV DataFrame (4,084 rows x 5 cols)

       |

       v

 [2. Feature Engineering]  -->  Enriched DataFrame (28 derived features)

       |

       v

 [3. Dataset Preparation]  -->  Feature matrix X, target vector y (4,030 samples)

       |

       v

[4. Train/Test Split] --> TimeSeriesSplit (5 folds, no data leakage)

     |

     v

[5. Model Training]

     |--- Random Forest (300 trees, max_depth=15)

     |--- SVR (RBF kernel, C=100, StandardScaler)

     |

     v

[6. Evaluation & Prediction] --> Metrics, future forecast, 6 charts

```

Descriptions of every stage in detail:

**Stage 1 — Data Acquisition:** Using the `download_data()` function, `yfinance` allows me to obtain historically recorded OHLCV data with regards to the natural gas futures contract (NG=F) that spans from January 1, 2010 to the present day; this gives us a little over 15 years of trading history. Multi-level column indices are then flattened and the data is sorted in chronological order.

**Stage 2 — Feature Engineering:** Using the `create_features()` function, the raw OHLCV data is converted to 28 predictive features, which includes raw price momentum indicators (returns of 1 day, 5 days, and 21 days), trend indicators (simple and exponential moving averages at a couple of different time frames), volatility (standard deviation in a window, width of the Bollinger Band), oscillators (RSI, MACD), volume (ratio of volume to 21 day moving average), and a month feature to capture the seasonality of driving demand for natural gas.

**Stage 3 — Dataset Preparation:** The `build_dataset()` function constructs the supervised learning problem by setting the target variable to the closing price 5 days into the future of the respective trading day. Any row that contained missing values due to rolling window calculations and the target shift are removed. The feature matrix X is separated from the target vector y.

**Stage 4 - Model Training and Evaluation:**  The  `train_models()`  function  executes  model  training  with  time  series  data  consideration.  A  `TimeSeriesSplit`  with  5  folds guarantees training data always precedes testing data in time, so there is no look-ahead bias. The last fold is reserved for evaluation. Each model,  Random  Forest  with  the  raw  features,  and  SVR  with  the  standardized  features, is evaluated using  MAE,  RMSE,  and  R-squared  metrics.

**Stage 5 - Future Prediction:** The `make_prediction()` function looks ahead and generates future price predictions given the latest available data point. Each model generates its own prediction and the ensemble average is also returned.

**Stage 6 - Visualization:** Six graphs will be generated and stored in the `output/` folder, which will include a historical price graph, model predictions vs real graph, model feature importance chart, residual distribution graphs, predicted vs real scatter chart, and a bar graph comparing the models.

## 6. How to Use the App

### Before You Start

- You must have Python 3.9 or later

- You must have access to the internet to fetch market data from Yahoo Finance.

### Detailed Steps

1. **Go to the project folder:**

     ```bash

     cd natural-gas-predictor

     ```

2. **Make a new virtual environment and activate it:**

     ```bash

     python3 -m venv venv

     source venv/bin/activate        # macOS/Linux

     venv\Scripts\activate            # Windows

     ```

3. **Install required packages:**

     ```bash

     pip install -r requirements.txt

     ```

4. **Start the application:**

     ```bash

     python natural_gas_predictor.py

     ```

5. **Check results:** The application will display prediction results and evaluation metrics in the terminal. Six graphs will be created and saved in the `output/` folder in PNG format.

The application will take the following steps:

- Download the historical dataset (can take a few seconds)

- Show the dataset's size and number of features

- Show the MAE, RMSE, and R-squared scores of both models

- Show the predicted the natural gas price for 5 days of trading ahead

- Save 6 charts in the `output/` folder

## 7. Results

The models were assessed in the final time-series cross-validation fold. The following metrics were obtained:

| Metric  | Random Forest | SVR |

| --- | --- | --- |

| Mean Absolute Error (MAE)  | $0.2860 | $0.3775 |

| Root Mean Squared Error (RMSE)  | $0.4624 | $0.5445 |

| R-squared (R²) | 0.6517 | 0.5169 |

The Random Forest model was better than SVR in all three metrics. The R² fig of 0.652 suggests that Random Forest explains 65.2% of the variance in future natural gas prices, and SVR explains 51.7%.

The analysis of the feature importance showed that the most important predictors were 5-day simple moving average (SMA_5), 1-day lagged closing price (Close_Lag_1), and 12-day exponential moving average (EMA_12). This aligns with the short-term trends and price levels being the best predictors of the commodity prices in the near-term.

The application creates and saves to the folder `output/` the following six visualizations:

**Figure 1 — Historical Price Chart** (`1_price_history.png`): It presents the entire price history of natural gas from 2010 to 2026, showing its volatility and cyclical nature along with the exceptional price spike of 2022.

![Price History](output/1_price_history.png)

**Figure 2** — Predicted vs Actual (`2_predictions_vs_actual.png`): Shows the 2 models, Random Forest and SVR, and how their predictions line up with the actual price data on the test set. During off periods, Random Forest follows the actual price data the closest.

![Predicted vs Actual](output/2_predictions_vs_actual.png)

**Figure 3** — Feature Importance (`3_feature_importance.png`): The top 15 features shown through the lens of Random Forest importance. The short and long term moving averages and lagged prices prove there is a positive effect in the pricing of natural gas.

![Feature Importance](output/3_feature_importance.png)

**Figure 4** — Residual Distributions (`4_residuals.png`): The 2 models prediction error histograms. The prediction error is seen on histograms that are each centered around 0. Random Forest is also shown to have less spread.

![Residuals](output/4_residuals.png)

**Figure 5** — Scatter Plots (`5_scatter.png`): Predicted vs actual data with a line of best fit showing the perfect prediction line. Points closer to the diagonal line indicate more accurate predictions.

![Scatter](output/5_scatter.png)

**Figure 6** — Model Comparison (`6_model_comparison.png`): A bar graph showing the MAE, RMSE, and R² of the 2 models, Random Forest exceeding the other model in all 3 of the metrics.

![Model Comparison](output/6_model_comparison.png)

## 8. Discussion and Insights

### Model Performance

In terms of predictive ability, The Random Forest model's performance was more favorable responding to the protocols than SVR's, as shown with a 24% decrease in MAE and 26% increase in R². This confirms what is explained in literature in regards to methods using ensembles of trees working particularly well with the type of tabular financial data being used, particularly in regards to feature crossing and other non-linear relationships (Hastie et al., 2009). The SVR model's less accurate predictions also seem to stabilize less on the price dynamics of the market, and more on the general price structure.

### Model Insights

The predictive leading feature’s short-term moving averages and lagged prices show natural gas prices moving strongly in the short term. However, the predictive signal from the 50-day SMA and 21-day volatility short-term moving average show predictive signals from context beyond short-term as market uncertainty and longer-term trends.

### Caveats

I want to highlight a few caveats:

1. **Trade Features:** Technical analysis based on prices and trade volumes is the trade data analysis basis. Weather events, geo-politics, storage reports, and fundamentals - and other macro-economic fundamentals - are excluded from the natural gas pricing analysis, but have significant impacts.

2. **Market regime shift:** The specific instances of transitory extreme for 2022 are the extreme spikes in the market, unpredictable spikes in the time-series, and the model is based on the history of the given market patterns.

3. **Specific forecasting window:** The model used in this application has strictly a 5-day predictive window. Other time frames likely need a completely new set of trade features and a different model.

4. **Absence of foreseen uncertainty:** Risk management is limited in utility due to the absence of the uncertainty estimates.

### Modeling Future Changes

In future updates, I plan to integrate trade data analysis with weather, EIA natural gas data storage reports, and GDP growth and industrial production as macro-economic trade data analysis. I also plan to integrate LSTM neural networks to reflect and capture the relationships of long-range time-series. Other trade data analysis methodologies like quantile regression and conformal prediction will also assist in predicting uncertainty to reflect the practical use.

## 9. References

Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5-32. doi:10.1023/A:1010933404324

Hastie, T., Tibshirani, R., Friedman, J. (2009). The elements of statistical learning: Data mining, inference, and prediction (2nd ed.). Springer.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825-2830.

Smola, A. J., & Scholkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing*, *14*(3), 199-222. doi:10.1023/B:STCO.0000035301.49549.88

Yahoo Finance. (2026). Natural gas futures historical data (NG=F). Retrieved March 28, 2026, from https://finance.yahoo.com/quote/NG=F/history

