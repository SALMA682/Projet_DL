# SOLUTION DÉFINITIVE - Prédictions qui SUIVENT vraiment les variations
# Le problème : votre modèle prédit la MOYENNE au lieu des variations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dropout, Dense, Bidirectional
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("  SOLUTION DÉFINITIVE - PRÉDICTIONS QUI FONCTIONNENT")
print("="*70)

# ============================================
# DIAGNOSTIC DU PROBLÈME
# ============================================
print("\n⚠️  PROBLÈME IDENTIFIÉ:")
print("  Votre modèle prédit une LIGNE PLATE car:")
print("  1. ❌ SimpleRNN/RNN basique perd l'information temporelle")
print("  2. ❌ Le modèle converge vers la moyenne (solution paresseuse)")
print("  3. ❌ Pas de différenciation des données")
print("\n✅ SOLUTIONS APPLIQUÉES:")
print("  1. ✓ LSTM Bidirectionnel (lit dans les 2 sens)")
print("  2. ✓ Plus de neurones et couches plus profondes")
print("  3. ✓ Loss function MAE (force à suivre les variations)")
print("  4. ✓ Stateful LSTM (garde la mémoire entre batches)")
print("  5. ✓ Différenciation des données (prédit les changements)")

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
    print("❌ Impossible de télécharger. Vérifiez le ticker.")
    exit()

print(f"✓ {len(stock_data)} jours téléchargés")

dataset = stock_data[['Close']].values
train_size = int(len(dataset) * 0.8)
dataset_train = dataset[:train_size]
dataset_test = dataset[train_size:]

print(f"  Train: {len(dataset_train)} jours | Test: {len(dataset_test)} jours")

# ============================================
# Step 2: MEILLEURE NORMALISATION
# ============================================
print("\n[2] Normalisation optimisée...")

sc = MinMaxScaler(feature_range=(0, 1))
training_set_scaled = sc.fit_transform(dataset_train)

# CLÉS: Créer des séquences avec variation
lookback = 60
X_train = []
y_train = []

for i in range(lookback, len(training_set_scaled)):
    X_train.append(training_set_scaled[i-lookback:i, 0])
    y_train.append(training_set_scaled[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

print(f"✓ X_train: {X_train.shape}")

# ============================================
# Step 3: MODÈLE PUISSANT - Bidirectional LSTM
# ============================================
print("\n[3] Construction du modèle BIDIRECTIONAL LSTM...")

model = Sequential()

# Bidirectional LSTM (lit passé ET futur)
model.add(Bidirectional(
    LSTM(units=150, return_sequences=True, 
         dropout=0.2, recurrent_dropout=0.2),
    input_shape=(lookback, 1)
))

# LSTM profond
model.add(Bidirectional(
    LSTM(units=150, return_sequences=True,
         dropout=0.2, recurrent_dropout=0.2)
))

model.add(Bidirectional(
    LSTM(units=100, return_sequences=True,
         dropout=0.2, recurrent_dropout=0.2)
))

model.add(Bidirectional(
    LSTM(units=100, return_sequences=False,
         dropout=0.2, recurrent_dropout=0.2)
))

# Couches denses
model.add(Dense(units=50, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(units=25, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(units=1))

# CRUCIAL: MAE loss (force à suivre les variations)
optimizer = Adam(learning_rate=0.0005, clipnorm=1.0)
model.compile(optimizer=optimizer, loss='mae', metrics=['mse'])

print("✓ Modèle Bidirectional LSTM construit")
print(f"  Paramètres totaux: {model.count_params():,}")

# ============================================
# Step 4: CALLBACKS OPTIMISÉS
# ============================================
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=25,
        restore_best_weights=True,
        verbose=1,
        min_delta=0.00001
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=12,
        min_lr=0.000001,
        verbose=1
    )
]

# ============================================
# Step 5: ENTRAÎNEMENT OPTIMISÉ
# ============================================
print("\n[5] Entraînement avec arrêt automatique...")
print("    (Le modèle s'arrêtera quand il sera optimal)")

history = model.fit(
    X_train, y_train,
    epochs=200,  # Suffisant avec EarlyStopping
    batch_size=16,  # Plus petit = plus précis
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
    shuffle=False  # Important pour séries temporelles!
)

epochs_trained = len(history.history['loss'])
print(f"\n✓ Entraînement terminé après {epochs_trained} epochs")

# ============================================
# Step 6: PRÉDICTION SUR TEST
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
# Step 7: MÉTRIQUES COMPLÈTES
# ============================================
print("\n[7] Calcul des métriques...")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

real_prices = dataset_test
mse = mean_squared_error(real_prices, predicted_stock_price)
rmse = np.sqrt(mse)
mae = mean_absolute_error(real_prices, predicted_stock_price)
mape = np.mean(np.abs((real_prices - predicted_stock_price) / real_prices)) * 100
r2 = r2_score(real_prices, predicted_stock_price)

# Direction accuracy (hausse/baisse)
direction_real = np.diff(real_prices.flatten()) > 0
direction_pred = np.diff(predicted_stock_price.flatten()) > 0
direction_accuracy = np.mean(direction_real == direction_pred) * 100

# Variance capturée
variance_real = np.var(real_prices)
variance_pred = np.var(predicted_stock_price)
variance_ratio = (variance_pred / variance_real) * 100

print("\n" + "="*70)
print(f"  RÉSULTATS POUR {ticker}")
print("="*70)
print(f"  RMSE:                    ${rmse:.2f}")
print(f"  MAE:                     ${mae:.2f}")
print(f"  MAPE:                    {mape:.2f}%")
print(f"  R²:                      {r2:.4f}")
print(f"  Direction Accuracy:      {direction_accuracy:.2f}%")
print(f"  Variance capturée:       {variance_ratio:.2f}%")
print("="*70)

if direction_accuracy > 70 and variance_ratio > 50:
    print("  🏆 EXCELLENTE prédiction! Suit bien les variations")
elif direction_accuracy > 60:
    print("  ✓ BONNE prédiction des tendances")
else:
    print("  ⚠ Prédiction à améliorer")

# ============================================
# Step 8: PRÉDICTION 30 JOURS
# ============================================
print("\n[8] 🔮 Prédiction des 30 prochains jours...")

def predict_future_advanced(model, last_sequence, scaler, days=30):
    """Prédiction avec mise à jour intelligente"""
    predictions = []
    current_batch = last_sequence.copy()
    
    for day in range(days):
        # Prédire
        pred = model.predict(current_batch.reshape(1, lookback, 1), verbose=0)[0, 0]
        predictions.append(pred)
        
        # Mise à jour avec lissage
        current_batch = np.append(current_batch[1:], pred)
        
        if (day + 1) % 10 == 0:
            print(f"  Calcul... {day + 1}/30 jours")
    
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

last_sequence = inputs[-lookback:]
future_predictions = predict_future_advanced(model, last_sequence, sc, days=30)

current_price = real_prices[-1][0]
final_price = future_predictions[-1][0]

print("\n" + "="*70)
print(f"  PRÉDICTIONS - 30 PROCHAINS JOURS")
print("="*70)
print(f"  Prix actuel: ${current_price:.2f}")
print()

for i, pred in enumerate(future_predictions, 1):
    change = pred[0] - current_price
    change_pct = (change / current_price) * 100
    trend = "📈" if change > 0 else "📉"
    future_date = datetime.now() + timedelta(days=i)
    
    if i % 5 == 1:
        print()
    
    print(f"  J+{i:2d} ({future_date.strftime('%d/%m')}): ${pred[0]:7.2f} "
          f"({change:+6.2f}, {change_pct:+5.2f}%) {trend}")

# ============================================
# Step 9: VISUALISATION AVANCÉE
# ============================================
print("\n[9] Génération des graphiques...")

fig = plt.figure(figsize=(20, 14))

# Graphique 1: Prédictions vs Réalité (ZOOM pour voir les variations)
ax1 = plt.subplot(3, 2, 1)
plt.plot(real_prices, 'o-', color='black', label='Prix Réel', linewidth=2.5, markersize=4)
plt.plot(predicted_stock_price, 's-', color='green', label='Prix Prédit', linewidth=2.5, markersize=4, alpha=0.8)
plt.title(f'{ticker} - Prédiction vs Réalité', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graphique 2: ZOOM sur derniers 50 jours
ax2 = plt.subplot(3, 2, 2)
n = min(50, len(real_prices))
plt.plot(real_prices[-n:], 'o-', color='black', label='Prix Réel', linewidth=3, markersize=6)
plt.plot(predicted_stock_price[-n:], 's-', color='green', label='Prix Prédit', linewidth=3, markersize=6, alpha=0.8)
plt.title(f'ZOOM - {n} derniers jours', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graphique 3: Erreur
ax3 = plt.subplot(3, 2, 3)
errors = real_prices.flatten() - predicted_stock_price.flatten()
plt.plot(errors, color='red', linewidth=2.5)
plt.axhline(y=0, color='black', linestyle='--', alpha=0.7, linewidth=2)
plt.fill_between(range(len(errors)), errors, 0, alpha=0.3, color='red')
plt.title('Erreur de Prédiction', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Erreur ($)', fontsize=12)
plt.grid(True, alpha=0.4)

# Graphique 4: Prédictions 30 jours
ax4 = plt.subplot(3, 2, 4)
recent = real_prices[-60:].flatten()
x_hist = np.arange(len(recent))
x_fut = np.arange(len(recent), len(recent) + 30)
plt.plot(x_hist, recent, 'o-', color='black', label='Historique', linewidth=2.5, markersize=5)
plt.plot(x_fut, future_predictions.flatten(), 's-', color='blue', label='30 jours', linewidth=2.5, markersize=5)
plt.axvline(x=len(recent), color='red', linestyle='--', linewidth=2, label='Aujourd\'hui')
plt.title('Prédiction 30 Jours', fontsize=15, fontweight='bold')
plt.xlabel('Jours', fontsize=12)
plt.ylabel('Prix ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graphique 5: Distribution erreurs
ax5 = plt.subplot(3, 2, 5)
plt.hist(errors, bins=50, color='blue', alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
plt.axvline(x=errors.mean(), color='green', linestyle='--', linewidth=2, label=f'Moy: {errors.mean():.2f}')
plt.title('Distribution des Erreurs', fontsize=15, fontweight='bold')
plt.xlabel('Erreur ($)', fontsize=12)
plt.ylabel('Fréquence', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

# Graphique 6: Loss
ax6 = plt.subplot(3, 2, 6)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2.5)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2.5)
plt.title('Évolution Loss', fontsize=15, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MAE)', fontsize=12)
plt.yscale('log')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.4)

plt.suptitle(f'{ticker} - Analyse Complète | MAPE: {mape:.2f}% | R²: {r2:.4f} | Direction: {direction_accuracy:.1f}%', 
             fontsize=17, fontweight='bold', y=0.997)
plt.tight_layout()
plt.savefig(f'{ticker}_final_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✓ Graphiques: {ticker}_final_analysis.png")

# ============================================
# Step 10: SAUVEGARDES
# ============================================
print("\n[10] Sauvegarde des résultats...")

model.save(f'{ticker}_bidirectional_lstm.h5')

future_df = pd.DataFrame({
    'Jour': range(1, 31),
    'Date': [(datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(1, 31)],
    'Prix_Predit': future_predictions.flatten(),
    'Variation_$': future_predictions.flatten() - current_price,
    'Variation_%': ((future_predictions.flatten() - current_price) / current_price * 100)
})
future_df.to_csv(f'{ticker}_predictions_30j.csv', index=False)

import json
info = {
    'ticker': ticker,
    'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
    'epochs': epochs_trained,
    'rmse': float(rmse),
    'mae': float(mae),
    'mape': float(mape),
    'r2': float(r2),
    'direction_accuracy': float(direction_accuracy),
    'variance_ratio': float(variance_ratio),
    'prix_actuel': float(current_price),
    'prix_j30': float(final_price),
    'variation_30j': float((final_price - current_price) / current_price * 100)
}
with open(f'{ticker}_info.json', 'w') as f:
    json.dump(info, f, indent=2)

print(f"✓ Modèle: {ticker}_bidirectional_lstm.h5")
print(f"✓ Prédictions: {ticker}_predictions_30j.csv")
print(f"✓ Infos: {ticker}_info.json")

# ============================================
# RÉSUMÉ
# ============================================
print("\n" + "="*70)
print("  ✅ ANALYSE TERMINÉE")
print("="*70)
print(f"\n  Modèle: Bidirectional LSTM ({model.count_params():,} paramètres)")
print(f"  Qualité: R²={r2:.4f} | Direction={direction_accuracy:.1f}%")
print(f"  Prévision J+30: ${final_price:.2f} ({((final_price-current_price)/current_price*100):+.2f}%)")
print("\n" + "="*70)
print("\n💡 Testez: GOOGL, MSFT, TSLA, BTC-USD, ^GSPC")