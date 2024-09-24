import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense
import pandas as pd

# Carregar o dataset
dataset_path = 'dataset/dataset_200_palavras.csv'
df = pd.read_csv(dataset_path)
# print(df)

# Assumindo as colunas
sentences = df['text'].tolist()
labels = df['fake_news'].values

# Parâmetros
vocab_size = 1000
embedding_dim = 16
max_length = 10
trunc_type = 'post'
padding_type = 'post'
oov_tok = "<OOV>"

# Tokenização
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index
sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

# Dados de saída de exemplo (ajustado para corresponder ao número de amostras)
labels = df['fake_news'].values

# Construção do modelo
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    GRU(32, return_sequences=True),
    GRU(32),
    Dense(24, activation='relu'),
    Dense(1, activation='sigmoid')
])
"""
Construção do modelo de rede neural sequencial usando Keras.

O modelo consiste nas seguintes camadas:
1. Embedding: Converte índices de palavras em vetores densos de dimensão fixa, útil para processamento de texto.
2. GRU (32, return_sequences=True): Camada GRU com 32 unidades que retorna a sequência completa de saídas, capturando dependências temporais.
3. GRU (32): Outra camada GRU com 32 unidades, mas retorna apenas a última saída da sequência.
4. Dense (24, activation='relu'): Camada densa com 24 unidades e função de ativação ReLU, introduzindo não-linearidade.
5. Dense (1, activation='sigmoid'): Camada de saída com uma unidade e função de ativação sigmoid, adequada para classificação binária.
"""

# Compilação do modelo
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Treinamento do modelo
model.fit(padded, labels, epochs=10)

# Resumo do modelo
model.summary()