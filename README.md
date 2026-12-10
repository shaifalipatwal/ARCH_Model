# ARCH_Model:
# Stock Market Volatility Analysis Using ARCH Model

## Project Overview
This project applies the Autoregressive Conditional Heteroskedasticity (ARCH) model to analyze and forecast stock market volatility using historical stock price data.

## Project Objective
The objective is to identify volatility patterns in stock price data and estimate future volatility using an ARCH(1) model.

## Dataset
- File: `stock_price_data.csv`
- Columns: Date, Price
- Data frequency: Daily
- Period: April 2023 – October 2023 (based on the supplied sample)

## Tools & Technologies
- Python
- Pandas
- Matplotlib
- ARCH
- Statsmodels

## Methodology
1. Loaded and explored historical stock price data.
2. Visualized stock price movements over time.
3. Divided the data into training and testing sets.
4. Used Partial Autocorrelation Function (PACF) to examine lag relationships.
5. Fitted an ARCH(1) model using the training data.
6. Generated a three-period volatility forecast.
7. Reviewed the model summary and visualized the results.

## Model
ARCH(1) – Autoregressive Conditional Heteroskedasticity Model.

## Key Outputs
- Historical stock price visualization.
- PACF plot.
- ARCH(1) model summary.
- Three-period volatility forecast.
- Model visualization.

## How to Run
1. Clone or download this repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Place `stock_price_data.csv` in the project folder.
4. Open `ARCH_Model.ipynb` in Jupyter Notebook.
5. Run the cells sequentially.

## Conclusion
The project demonstrates how an ARCH model can be applied to examine changing volatility patterns in time-series financial data and generate volatility forecasts.

## Disclaimer
This project is for educational and analytical purposes only. It should not be considered financial or investment advice.
