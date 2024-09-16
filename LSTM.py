import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Carregar os datasets de fake e true news
data_false = pd.read_csv('./archive/BuzzFeed_fake_news_content.csv')
data_true = pd.read_csv('./archive/BuzzFeed_real_news_content.csv')

# Adicionar rótulos: 1 para notícias verdadeiras, 0 para falsas
data_true['label'] = 1
data_false['label'] = 0

# Concatenar os dois datasets
data_complete = pd.concat([data_false, data_true], ignore_index=True)

# Pre-processamento
# Para simplificar, usamos apenas a coluna 'text' para análise de conteúdo
texts = data_complete['text'].astype(str).values  # Converter o conteúdo de texto em strings
labels = data_complete['label'].values  # Usar a coluna de rótulo

# Tokenização e padronização
max_words = 5000  # Limitar o número de palavras a serem consideradas no vocabulário
max_sequence_len = 200  # Definir o comprimento máximo da sequência

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")  # Palavra fora do vocabulário
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=max_sequence_len)

# Divisão dos dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Construção do modelo LSTM
embedding_dim = 128

model = Sequential()
model.add(Embedding(max_words, embedding_dim, input_length=max_sequence_len))
model.add(SpatialDropout1D(0.2))  # Evitar overfitting
model.add(LSTM(128, return_sequences=False))  # Camada LSTM
model.add(Dense(64, activation='relu'))  # Camada densa totalmente conectada
model.add(Dense(1, activation='sigmoid'))  # Camada de saída para classificação binária

# Compilar o modelo
model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

# Treinamento
history = model.fit(X_train, y_train, epochs=20, batch_size=64, validation_data=(X_test, y_test), verbose=1)

# Avaliação
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Acurácia no conjunto de teste: {accuracy}')