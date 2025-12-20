# RNN SIMPLE OPTIMISÉ AU MAXIMUM - Prédictions qui fonctionnent
# Avec SimpleRNN uniquement (pas de LSTM)

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.models import Sequential
from keras.layers import SimpleRNN, Dropout, Dense, BatchNormalization
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
from keras.regularizers import l2
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("  RNN SIMPLE OPTIMISÉ - PRÉDICTIONS AMÉLIORÉES")
print("="*70)

# ============================================
# OPTIMISATIONS APPLIQUÉES POUR SimpleRNN
# ============================================
print("\n✅ OPTIMISATIONS pour SimpleRNN:")
print("  1. ✓ Beaucoup plus de neurones (200+)")
print("  2. ✓ Batch Normalization (stabilise l'apprentissage)")
print("  3. ✓ Gradient Clipping (évite explosion)")
print("  4. ✓ Loss MAE (suit mieux les variations)")
print("  5. ✓ Learning rate adaptatif très bas")
print("  6. ✓ Lookback plus long (90 jours)")
print("  7. ✓ Régularisation L2")
print("  8. ✓ Plus d'epochs avec EarlyStopping")

# ============================================
# Step 1: Télécharger les données
# ============================================
print("\n[1] Téléchargement des données...")

ticker = 'AAPL'
end_date = datetime.now()
start_date = end_date - timedelta(days=5*365)

print(f"  Ticker: {ticker}")
stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)

if len(stock_data) == 0:
    print("❌ Erreur téléchargement")
    exit()

print(f"✓ {len(stock_data)} jours téléchargés")

dataset = stock_data[['Close']].values
train_size = int(len(dataset) * 0.8)
dataset_train = dataset[:train_size]
dataset_test = dataset[train_size:]

print(f"  Train: {len(dataset_train)} | Test: {len(dataset_test)}")

# ============================================
# Step 2: NORMALISATION ROBUSTE
# ============================================
print("\n[2] Normalisation des données...")

# MinMaxScaler pour RNN
sc = MinMaxScaler(feature_range=(0, 1))
training_set_scaled = sc.fit_transform(dataset_train)

# IMPORTANT: Lookback plus long pour RNN
lookback = 90  # Plus long = meilleure capture de tendances

X_train = []
y_train = []

for i in range(lookback, len(training_set_scaled)):
    X_train.append(training_set_scaled[i-lookback:i, 0])
    y_train.append(training_set_scaled[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

print(f"✓ X_train: {X_train.shape} (lookback={lookback})")

# ============================================
# Step 3: MODÈLE RNN OPTIMISÉ AU MAXIMUM
# ============================================
print("\n[3] Construction du modèle RNN optimisé...")

model = Sequential()

# Couche 1: RNN avec BEAUCOUP de neurones + régularisation
model.add(SimpleRNN(
    units=256,  # Beaucoup plus!
    return_sequences=True,
    input_shape=(lookback, 1),
    activation='tanh',
    kernel_regularizer=l2(0.001)
))
model.add(BatchNormalization())  # Stabilise
model.add(Dropout(0.3))

# Couche 2: RNN
model.add(SimpleRNN(
    units=256,
    return_sequences=True,
    activation='tanh',
    kernel_regularizer=l2(0.001)
))
model.add(BatchNormalization())
model.add(Dropout(0.3))

# Couche 3: RNN
model.add(SimpleRNN(
    units=128,
    return_sequences=True,
    activation='tanh',
    kernel_regularizer=l2(0.001)
))
model.add(BatchNormalization())
model.add(Dropout(0.3))

# Couche 4: RNN
model.add(SimpleRNN(
    units=128,
    return_sequences=True,
    activation='tanh',
    kernel_regularizer=l2(0.001)
))
model.add(BatchNormalization())
model.add(Dropout(0.3))

# Couche 5: RNN finale
model.add(SimpleRNN(
    units=64,
    return_sequences=False,
    activation='tanh',
    kernel_regularizer=l2(0.001)
))
model.add(BatchNormalization())
model.add(Dropout(0.3))

# Couches denses
model.add(Dense(units=64, activation='relu', kernel_regularizer=l2(0.001)))
model.add(Dropout(0.3))
model.add(Dense(units=32, activation='relu', kernel_regularizer=l2(0.001)))
model.add(Dropout(0.2))
model.add(Dense(units=1))

# CRUCIAL: Optimiseur avec gradient clipping + learning rate très bas
optimizer = Adam(
    learning_rate=0.0001,  # Très bas pour RNN
    clipnorm=1.0,  # Clip les gradients (évite explosion)
    clipvalue=0.5
)

# Loss MAE (meilleure que MSE pour suivre variations)
model.compile(optimizer=optimizer, loss='mae', metrics=['mse', 'mae'])

print("✓ Modèle RNN optimisé construit")
print(f"  Paramètres: {model.count_params():,}")
model.summary()

# ============================================
# Step 4: CALLBACKS OPTIMISÉS
# ============================================
print("\n[4] Configuration des callbacks...")

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=40,  # Plus patient pour RNN
        restore_best_weights=True,
        verbose=1,
        min_delta=0.000001
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,  # Réduction plus agressive
        patience=20,
        min_lr=0.00001,
        verbose=1
    )
]

# ============================================
# Step 5: ENTRAÎNEMENT LONG
# ============================================
print("\n[5] Entraînement (RNN nécessite plus d'epochs)...")
print("    Patience... Cela peut prendre 10-20 minutes")

history = model.fit(
    X_train, y_train,
    epochs=300,  # RNN a besoin de plus d'epochs
    batch_size=8,  # Plus petit = plus précis pour RNN
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
    shuffle=False  # Important!
)

epochs_trained = len(history.history['loss'])
print(f"\n✓ Entraînement terminé après {epochs_trained} epochs")

# ============================================
# Step 6: PRÉDICTION
# ============================================
print("\n[6] Génération des prédictions...")

dataset_total = np.concatenate((dataset_train, dataset_test), axis=0)
inputs = dataset_total[len(dataset_total) - len(dataset_test) - lookback:]
inputs = sc.transform(inputs)

X_test = []
for i in range(lookback, len(inputs)):
    X_test.append(inputs[i-lookback:i, 0])

X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

predicted_stock_price = model.predict(X_test, verbose=0)
predicted_stock_price = sc.inverse_transform(predicted_stock_price)

# ============================================
# Step 7: MÉTRIQUES
# ============================================
print("\n[7] Calcul des métriques...")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

real_prices = dataset_test
mse = mean_squared_error(real_prices, predicted_stock_price)
rmse = np.sqrt(mse)
mae = mean_absolute_error(real_prices, predicted_stock_price)
mape = np.mean(np.abs((real_prices - predicted_stock_price) / real_prices)) * 100
r2 = r2_score(real_prices, predicted_stock_price)

# Direction accuracy
direction_real = np.diff(real_prices.flatten()) > 0
direction_pred = np.diff(predicted_stock_price.flatten()) > 0
direction_accuracy = np.mean(direction_real == direction_pred) * 100

# Variance
variance_ratio = (np.var(predicted_stock_price) / np.var(real_prices)) * 100

print("\n" + "="*70)
print(f"  RÉSULTATS RNN POUR {ticker}")
print("="*70)
print(f"  RMSE:                ${rmse:.2f}")
print(f"  MAE:                 ${mae:.2f}")
print(f"  MAPE:                {mape:.2f}%")
print(f"  R²:                  {r2:.4f}")
print(f"  Direction Accuracy:  {direction_accuracy:.2f}%")
print(f"  Variance capturée:   {variance_ratio:.2f}%")
print("="*70)

if direction_accuracy > 65 and variance_ratio > 40:
    print("  ✓ BON résultat pour un SimpleRNN!")
elif direction_accuracy > 55:
    print("  ⚠ Résultat acceptable pour RNN")
else:
    print("  ⚠ RNN limité, envisagez LSTM")

# ============================================
# Step 8: PRÉDICTION 30 JOURS
# ============================================
print("\n[8] 🔮 Prédiction des 30 prochains jours...")

def predict_next_30_days(model, last_seq, scaler, days=30):
    predictions = []
    current = last_seq.copy()
    
    for day in range(days):
        pred = model.predict(current.reshape(1, lookback, 1), verbose=0)[0, 0]
        predictions.append(pred)
        current = np.append(current[1:], pred)
        
        if (day + 1) % 10 == 0:
            print(f"  Calcul... {day + 1}/30")
    
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

last_sequence = inputs[-lookback:]
future_predictions = predict_next_30_days(model, last_sequence, sc, 30)

current_price = real_prices[-1][0]
final_price = future_predictions[-1][0]

print("\n" + "="*70)
print(f"  PRÉDICTIONS 30 JOURS - {ticker}")
print("="*70)
print(f"  Prix actuel: ${current_price:.2f}\n")

for i, pred in enumerate(future_predictions, 1):
    change = pred[0] - current_price
    change_pct = (change / current_price) * 100
    trend = "📈" if change > 0 else "📉"
    date = (datetime.now() + timedelta(days=i)).strftime('%d/%m')
    
    if i % 5 == 1:
        print()
    
    print(f"  J+{i:2d} ({date}): ${pred[0]:7.2f} ({change:+6.2f}, {change_pct:+5.2f}%) {trend}")

# Stats du mois
avg = np.mean(future_predictions)
min_p = np.min(future_predictions)
max_p = np.max(future_predictions)

print("\n" + "="*70)
print("  STATISTIQUES MOIS")
print("="*70)
print(f"  Actuel:     ${current_price:.2f}")
print(f"  Final J+30: ${final_price:.2f} ({((final_price-current_price)/current_price*100):+.2f}%)")
print(f"  Moyenne:    ${avg:.2f}")
print(f"  Min:        ${min_p:.2f}")
print(f"  Max:        ${max_p:.2f}")
print("="*70)

# ============================================
# Step 9: VISUALISATION
# ============================================
print("\n[9] Génération des graphiques...")

fig = plt.figure(figsize=(20, 14))

# Graph 1: Test predictions
ax1 = plt.subplot(3, 2, 1)
plt.plot(real_prices, 'o-', color='black', label='Prix Réel', lw=2.5, ms=4)
plt.plot(predicted_stock_price, 's-', color='green', label='Prix Prédit (RNN)', lw=2.5, ms=4, alpha=0.8)
plt.title(f'{ticker} - RNN Prédiction vs Réalité', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graph 2: Zoom 50 derniers jours
ax2 = plt.subplot(3, 2, 2)
n = min(50, len(real_prices))
plt.plot(real_prices[-n:], 'o-', color='black', label='Réel', lw=3, ms=6)
plt.plot(predicted_stock_price[-n:], 's-', color='green', label='Prédit', lw=3, ms=6, alpha=0.8)
plt.title(f'ZOOM - {n} derniers jours', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graph 3: Erreur
ax3 = plt.subplot(3, 2, 3)
errors = real_prices.flatten() - predicted_stock_price.flatten()
plt.plot(errors, color='red', lw=2.5)
plt.axhline(y=0, color='black', linestyle='--', alpha=0.7, lw=2)
plt.fill_between(range(len(errors)), errors, 0, alpha=0.3, color='red')
plt.title('Erreur de Prédiction', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Erreur ($)', fontsize=12)
plt.grid(True, alpha=0.4)

# Graph 4: Prédictions 30j
ax4 = plt.subplot(3, 2, 4)
recent = real_prices[-60:].flatten()
x_h = np.arange(len(recent))
x_f = np.arange(len(recent), len(recent) + 30)
plt.plot(x_h, recent, 'o-', color='black', label='Historique', lw=2.5, ms=5)
plt.plot(x_f, future_predictions.flatten(), 's-', color='blue', label='30 jours', lw=2.5, ms=5)
plt.axvline(x=len(recent), color='red', linestyle='--', lw=2, label='Aujourd\'hui')
plt.title('Prédiction 30 Jours', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graph 5: Distribution erreurs
ax5 = plt.subplot(3, 2, 5)
plt.hist(errors, bins=50, color='blue', alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', lw=2)
plt.axvline(x=errors.mean(), color='green', linestyle='--', lw=2, label=f'Moy: {errors.mean():.2f}')
plt.title('Distribution Erreurs', fontsize=15, fontweight='bold')
plt.xlabel('Erreur ($)', fontsize=12)
plt.ylabel('Fréquence', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graph 6: Loss
ax6 = plt.subplot(3, 2, 6)
plt.plot(history.history['loss'], label='Train Loss', lw=2.5)
plt.plot(history.history['val_loss'], label='Val Loss', lw=2.5)
plt.title('Évolution Loss', fontsize=15, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MAE)', fontsize=12)
plt.yscale('log')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

plt.suptitle(f'{ticker} - RNN Simple | MAPE: {mape:.2f}% | R²: {r2:.4f} | Direction: {direction_accuracy:.1f}%', 
             fontsize=17, fontweight='bold', y=0.997)
plt.tight_layout()
plt.savefig(f'{ticker}_rnn_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✓ Graphiques: {ticker}_rnn_analysis.png")

# ============================================
# Step 10: SAUVEGARDES
# ============================================
print("\n[10] Sauvegarde...")

model.save(f'{ticker}_rnn_optimized.h5')

future_df = pd.DataFrame({
    'Jour': range(1, 31),
    'Date': [(datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(1, 31)],
    'Prix_Predit': future_predictions.flatten(),
    'Variation_$': future_predictions.flatten() - current_price,
    'Variation_%': ((future_predictions.flatten() - current_price) / current_price * 100)
})
future_df.to_csv(f'{ticker}_rnn_predictions_30j.csv', index=False)

import json
info = {
    'ticker': ticker,
    'model': 'SimpleRNN optimisé',
    'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
    'epochs': epochs_trained,
    'lookback': lookback,
    'parameters': int(model.count_params()),
    'rmse': float(rmse),
    'mae': float(mae),
    'mape': float(mape),
    'r2': float(r2),
    'direction_accuracy': float(direction_accuracy),
    'variance_ratio': float(variance_ratio),
    'prix_actuel': float(current_price),
    'prix_j30': float(final_price)
}
with open(f'{ticker}_rnn_info.json', 'w') as f:
    json.dump(info, f, indent=2)

print(f"✓ Modèle: {ticker}_rnn_optimized.h5")
print(f"✓ Prédictions: {ticker}_rnn_predictions_30j.csv")
print(f"✓ Infos: {ticker}_rnn_info.json")

# ============================================
# RÉSUMÉ
# ============================================
print("\n" + "="*70)
print("  ✅ ANALYSE RNN TERMINÉE")
print("="*70)
print(f"\n  Architecture: 5 couches SimpleRNN + BatchNorm")
print(f"  Paramètres: {model.count_params():,}")
print(f"  Lookback: {lookback} jours")
print(f"  Qualité: R²={r2:.4f} | Direction={direction_accuracy:.1f}%")
print(f"  Prévision: ${final_price:.2f} ({((final_price-current_price)/current_price*100):+.2f}%)")
print("\n" + "="*70)
print("\n⚠️  NOTE: SimpleRNN a des limites naturelles")
print("    Pour de MEILLEURES prédictions, utilisez LSTM ou GRU")
print("\n💡 Testez: GOOGL, MSFT, TSLA, BTC-USD")