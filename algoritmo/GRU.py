import numpy as np
"""
Este script implementa um modelo de Rede Neural Recorrente (RNN) utilizando a unidade GRU (Gated Recurrent Unit) para processamento de texto.

O script realiza as seguintes etapas:
1. Importação das bibliotecas necessárias.
2. Definição de um conjunto de sentenças de exemplo.
3. Definição dos parâmetros para tokenização e padding.
4. Tokenização das sentenças e conversão para sequências numéricas.
5. Padding das sequências para um comprimento fixo.
6. Definição de rótulos de saída de exemplo.
7. Construção do modelo sequencial com camadas Embedding, GRU e Dense.
8. Compilação do modelo com a função de perda 'binary_crossentropy' e o otimizador 'adam'.
9. Treinamento do modelo com os dados de entrada e rótulos.
10. Exibição do resumo do modelo.

Parâmetros:
- vocab_size (int): Tamanho do vocabulário.
- embedding_dim (int): Dimensão dos embeddings.
- max_length (int): Comprimento máximo das sequências.
- trunc_type (str): Tipo de truncamento das sequências.
- padding_type (str): Tipo de padding das sequências.
- oov_tok (str): Token para palavras fora do vocabulário.

Entradas:
- sentences (list): Lista de sentenças de exemplo.
- labels (numpy array): Array de rótulos de saída de exemplo.

Saídas:
- Resumo do modelo treinado.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense
import pandas as pd

# Dados de exemplo
# Carregar o dataset
dataset_path = 'dataset/dataset.csv'
df = pd.read_csv(dataset_path)
print(df)
# Assumindo que o dataset tem colunas 'sentence' e 'label'
sentences = df['preprocessed_news'].tolist()
labels = df['label'].values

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
labels = df['label'].values

# Construção do modelo
model = Sequential([
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    GRU(32, return_sequences=True),
    GRU(32),
    Dense(24, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compilação do modelo
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Treinamento do modelo
model.fit(padded, labels, epochs=10)

# Resumo do modelo
model.summary()