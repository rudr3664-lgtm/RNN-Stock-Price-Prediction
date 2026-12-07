RNN Stock Price Prediction 📈

About Project

This project uses a Recurrent Neural Network (RNN) to predict stock prices using historical stock market data.

It uses Apple's (AAPL) historical stock prices and learns patterns from the previous 60 days to predict the next day's closing price.

Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- yfinance

Deep Learning Model

The project uses a Simple Recurrent Neural Network (SimpleRNN).

Model Architecture

- SimpleRNN (50 neurons)
- Dropout (0.2)
- SimpleRNN (50 neurons)
- Dropout (0.2)
- Dense (25 neurons)
- Dense (1 neuron)

Dataset

- Source: Yahoo Finance
- Stock Symbol: AAPL (Apple)
- Data: Historical Closing Prices
- Time Period: 2015–2025
- Sequence Length: 60 Days

The dataset is downloaded automatically using the "yfinance" library.

Features

- Automatic stock data downloading
- Data normalization using MinMaxScaler
- Time-series sequence creation
- RNN model training
- Stock price prediction
- Actual vs Predicted price visualization
- Model evaluation using MSE and MAE
- Saving the trained model in ".keras" format

Installation

Install the required libraries:

pip install tensorflow numpy pandas matplotlib scikit-learn yfinance

Run Project

python rnn_stock_prediction.py

Output

The project displays:

- Model training results
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Actual vs Predicted Stock Price Graph

The trained model is saved as:

"rnn_stock_model.keras"

Learning Outcomes

- Understanding Recurrent Neural Networks
- Working with time-series data
- Understanding sequential learning
- Building a Deep Learning model using TensorFlow and Keras
- Stock price prediction using RNN

Disclaimer

This project is created for educational purposes only. Predictions are not financial advice and should not be used for actual trading decisions.

Author

Created as a Deep Learning practice project.