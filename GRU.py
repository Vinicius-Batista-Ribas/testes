import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GRU
from tensorflow.keras.optimizers import Adam

# Carregar o dataset
df = pd.read_csv('./datasets/seu_dataset.csv')  # Substitua pelo caminho do seu dataset

# Pré-processamento dos dados
X = df[['coluna1', 'coluna2', 'coluna3']]  # Selecione as features
y = df['target']  # Defina a coluna alvo

# Normalizar os dados
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))

# Dividir o dataset em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Reshape para [samples, time steps, features]
X_train_reshaped = np.reshape(X_train, (
