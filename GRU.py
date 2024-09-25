import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

# Vetorizar os dados com TextVectorization
vectorizer = TextVectorization(max_tokens=3000, output_sequence_length=100)
vectorizer.adapt(texts)
X = vectorizer(texts).numpy()  # Converta para numpy array

# Parâmetros
vocab_size = 3000
embedding_dim = 16
max_length = 100

# Divisão dos dados em treino e teste
X_train, X_val, y_train, y_val = train_test_split(X, labels, test_size=0.2, random_state=42)

# Certifique-se de que os rótulos estejam em formato numpy
y_train = np.array(y_train)
y_val = np.array(y_val)

# Construção do modelo
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    GRU(16, return_sequences=True, reset_after=True, recurrent_activation='sigmoid'),
    GRU(16, reset_after=True, recurrent_activation='sigmoid'),
    Dense(12, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compilação do modelo
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Parada antecipada para evitar overfitting
#early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)

# Treinamento do modelo com dados de validação
# model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_val, y_val), callbacks=[early_stopping])
model.fit(X_train, y_train, epochs=30, batch_size=64, validation_data=(X_val, y_val))

# Avaliando o modelo no conjunto de validação
loss, accuracy = model.evaluate(X_val, y_val)
print(f'Acurácia final no conjunto de validação: {accuracy * 100:.2f}%')

# Resumo do modelo
model.summary()
