# Lab: Stock price prediction avec RNN - VERSION CORRIGÉE
# Réalisé par: Your Name EMSI 2023/2024
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import SimpleRNN
from keras.layers import Dropout
from keras.layers import Dense

# Step 1: Dataset
url = 'C:\\Users\\PC\\Desktop\\Lab_DL\\ighirouaiour_venv\\Lab1\\dataset\\train_dataset.csv'
dataset_train = pd.read_csv(url)
training_set = dataset_train.iloc[:, 1:2].values
print(dataset_train)

# Data transformation
sc = MinMaxScaler(feature_range=(0,1))
training_set_scaled = sc.fit_transform(training_set)
print(training_set_scaled)

X_train = []
y_train = []
for i in range(60, 2035):
    X_train.append(training_set_scaled[i-60:i, 0])
    y_train.append(training_set_scaled[i, 0])
X_train, y_train = np.array(X_train), np.array(y_train)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# Step 2: Model avec RNN - AMÉLIORÉ
model = Sequential()
model.add(SimpleRNN(units=100, return_sequences=True, input_shape=(X_train.shape[1], 1)))  # Plus d'unités
model.add(Dropout(0.3))  # Plus de dropout
model.add(SimpleRNN(units=100, return_sequences=True))
model.add(Dropout(0.3))
model.add(SimpleRNN(units=50, return_sequences=True))
model.add(Dropout(0.3))
model.add(SimpleRNN(units=50))
model.add(Dropout(0.3))
model.add(Dense(units=1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Step 3: train - PLUS D'EPOCHS
print("\n🎯 Entraînement en cours...")
model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=1)  # 100 epochs au lieu de 20

# Step 4: test
url = 'C:\\Users\\PC\\Desktop\\Lab_DL\\ighirouaiour_venv\\Lab1\\dataset\\test_dataset.csv'
dataset_test = pd.read_csv(url)
real_stock_price = dataset_test.iloc[:, 1:2].values

dataset_total = pd.concat((dataset_train['Open'], dataset_test['Open']), axis=0)
inputs = dataset_total[len(dataset_total) - len(dataset_test) - 60:].values
inputs = inputs.reshape(-1,1)
inputs = sc.transform(inputs)

X_test = []
for i in range(60, 76):
    X_test.append(inputs[i-60:i, 0])
X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# Prediction
predicted_stock_price = model.predict(X_test)
predicted_stock_price = sc.inverse_transform(predicted_stock_price)

# CALCUL DES MÉTRIQUES
from sklearn.metrics import mean_squared_error, mean_absolute_error
mse = mean_squared_error(real_stock_price, predicted_stock_price)
rmse = np.sqrt(mse)
mae = mean_absolute_error(real_stock_price, predicted_stock_price)
mape = np.mean(np.abs((real_stock_price - predicted_stock_price) / real_stock_price)) * 100

print("\n" + "="*60)
print("  MÉTRIQUES DE PERFORMANCE")
print("="*60)
print(f"  RMSE: {rmse:.2f}")
print(f"  MAE:  {mae:.2f}")
print(f"  MAPE: {mape:.2f}%")
print("="*60)

# Graphique
plt.figure(figsize=(12, 6))
plt.plot(real_stock_price, color='black', label='TATA Stock Price', linewidth=2)
plt.plot(predicted_stock_price, color='green', label='Predicted TATA Stock Price', linewidth=2)
plt.title('TATA Stock Price Prediction (RNN)', fontsize=14, fontweight='bold')
plt.xlabel('Time', fontsize=12)
plt.ylabel('TATA Stock Price', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# save the model
model.save('tata_model_rnn.h5')
print("\n✓ Modèle sauvegardé: tata_model_rnn.h5")