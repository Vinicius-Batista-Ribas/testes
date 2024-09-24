import numpy as np
import pandas as pd
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import GRU, Dense, Embedding
from keras.wrappers.scikit_learn import KerasClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Carregar os dados
df = pd.read_csv('../dataset/dataset.csv')

# Pré-processamento dos textos e rótulos
texts = df['preprocessed_news'].astype(str).values
labels = df['label'].values.reshape(-1, 1)

# Normalizar os rótulos entre 0 e 1
scaler_y = MinMaxScaler(feature_range=(0, 1))
labels = scaler_y.fit_transform(labels)

# Tokenização
max_words = 5000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(texts)

X = tokenizer.texts_to_sequences(texts)
X = pad_sequences(X, maxlen=max_len)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Definir o modelo GRU
def create_gru_model(embedding_dim=100, units=50):
    model = Sequential()
    model.add(Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_len))
    model.add(GRU(units))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

model = KerasClassifier(build_fn=create_gru_model, verbose=0)

# Configuração para RandomizedSearchCV
param_dist = {
    'units': [32, 64, 128],
    'batch_size': [16, 32, 64],
    'epochs': [10, 20],
    'embedding_dim': [50, 100, 200]
}

random_search = RandomizedSearchCV(estimator=model, param_distributions=param_dist, 
                                   scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=5)

random_search.fit(X_train, y_train)

# Resultados
print("Melhores parâmetros encontrados:", random_search.best_params_)

best_model = random_search.best_estimator_
y_pred = (best_model.predict(X_test) > 0.5).astype(int)

# Avaliação
y_test_inv = scaler_y.inverse_transform(y_test)
y_pred_inv = scaler_y.inverse_transform(y_pred)

print("Acurácia do GRU:", accuracy_score(y_test_inv, y_pred_inv))
print("Relatório de Classificação do GRU:")
print(classification_report(y_test_inv, y_pred_inv))
print("Matriz de Confusão:")
print(confusion_matrix(y_test_inv, y_pred_inv))
