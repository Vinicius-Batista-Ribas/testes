import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.optimizers import Adam

# Carregar o dataset de fake news
data_false = pd.read_csv('./archive/BuzzFeed_fake_news_content.csv')
# Carregar o dataset de true news
data_true = pd.read_csv('./archive/BuzzFeed_real_news_content.csv')

# Adicionar rótulo de 1 para notícias verdadeiras
data_true['label'] = 1
# Adicionar rótulo de 0 para notícias falsas
data_false['label'] = 0

data_complete = pd.concat([data_false, data_true], ignore_index=True)

# Pré-processamento dos dados
X = df[['title', 'text', 'url','top_img','authors','source','publish_date','movies','images','canonical_link','meta_data']]  # Selecione as features
y = df['target']  # Defina a coluna alvo

# Normalizar os dados
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))

# Dividir o dataset em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Reshape para [samples, time steps, features]
X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
X_test_reshaped = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

# Função para construir o modelo LSTM
def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    return model

# Treinar o modelo LSTM
lstm_model = build_lstm_model((X_train_reshaped.shape[1], X_train_reshaped.shape[2]))
lstm_model.fit(X_train_reshaped, y_train, epochs=100, batch_size=32, validation_data=(X_test_reshaped, y_test))

# Predições
lstm_predictions = lstm_model.predict(X_test_reshaped)

# Inverter a normalização das predições
lstm_predictions = scaler_y.inverse_transform(lstm_predictions)

print("Predições LSTM:", lstm_predictions)
