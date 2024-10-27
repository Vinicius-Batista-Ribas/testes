import os
import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns

# Criar diretórios necessários
os.makedirs('algoritmo/lstm/lstm_plots', exist_ok=True)
os.makedirs('algoritmo/lstm/lstm_csv', exist_ok=True)
os.makedirs('algoritmo/lstm/lstm_txt', exist_ok=True)
os.makedirs('algoritmo/lstm/lstm_matriz_confusao', exist_ok=True)

# Carregar o dataset
df = pd.read_csv('./archive/dataset.csv')
texts = df['preprocessed_news'].astype(str).values
labels = df['label'].values

# Tokenização e padding
max_words = 5000
max_sequence_len = 200
tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=max_sequence_len)

# Dividir os dados
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Parâmetros
epochs_list = list(range(5, 60, 5))
testes = 20
saves = 8

accuracy_epochs, precision_epochs, recall_epochs, f1_epochs = [], [], [], []

# Early stopping callback
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# Arquivo CSV para as médias
csv_file_path = f'algoritmo/lstm/lstm_csv/lstm_metrics_{saves}.csv'
with open(csv_file_path, "w") as csv_file:
    csv_file.write('Épocas,Média Acurácia,Média Precisão,Média Recall,Média F1-Score\n')

# Arquivo TXT para salvar resultados detalhados
with open(f"algoritmo/lstm/lstm_txt/lstm_results_{saves}.txt", "a") as file:

    # Loop sobre as épocas
    for epocas in epochs_list:
        accuracy_list, precision_list, recall_list, f1_list = [], [], [], []
        cm_acumulada = np.zeros((2, 2), dtype=int)

        avg_accuracy = avg_precision = avg_recall = avg_f1 = total_time = 0

        # Loop para múltiplos testes
        for i in range(testes):
            # Modelo LSTM
            model = Sequential([
                Embedding(max_words, 128, input_length=max_sequence_len),
                SpatialDropout1D(0.2),
                LSTM(128, return_sequences=False),
                Dense(64, activation='relu'),
                Dense(1, activation='sigmoid')
            ])
            model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

            # Tempo de treinamento
            start_time = time.time()
            history = model.fit(X_train, y_train, epochs=epocas, batch_size=128, validation_data=(X_test, y_test), verbose=1, callbacks=[early_stopping])
            total_time += (time.time() - start_time) / 60

            # Previsões e métricas
            y_pred = (model.predict(X_test) > 0.5).astype("int32")
            accuracy = model.evaluate(X_test, y_test, verbose=0)[1]
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            # Matriz de confusão
            cm = confusion_matrix(y_test, y_pred)
            cm_acumulada += cm

            # Salvar resultados
            accuracy_list.append(accuracy)
            precision_list.append(precision)
            recall_list.append(recall)
            f1_list.append(f1)

            # Salvar no arquivo texto
            file.write(f"Épocas: {epocas}, Repetição: {i+1}\nAcurácia: {accuracy:.3f}\nPrecisão: {precision:.3f}\nRecall: {recall:.3f}\nF1-Score: {f1:.3f}\n\n")

        # Cálculo das médias
        avg_accuracy = np.mean(accuracy_list)
        avg_precision = np.mean(precision_list)
        avg_recall = np.mean(recall_list)
        avg_f1 = np.mean(f1_list)

        # Adicionar às listas de épocas
        accuracy_epochs.append(avg_accuracy)
        precision_epochs.append(avg_precision)
        recall_epochs.append(avg_recall)
        f1_epochs.append(avg_f1)

        # Salvar as médias no CSV
        with open(csv_file_path, "a") as csv_file:
            csv_file.write(f"{epocas},{avg_accuracy:.3f},{avg_precision:.3f},{avg_recall:.3f},{avg_f1:.3f}\n")

        # Salvar as médias no arquivo texto
        file.write(f"Épocas: {epocas}\nMédia Acurácia: {avg_accuracy:.3f}\nMédia Precisão: {avg_precision:.3f}\nMédia Recall: {avg_recall:.3f}\nMédia F1-Score: {avg_f1:.3f}\nTempo total: {total_time:.2f} min\n---------------------------------\n")

        # Plotar matriz de confusão média
        cm_media = cm_acumulada / testes
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_media, annot=True, cmap='Blues', fmt=".0f", cbar=False)
        plt.title(f'Média da Matriz de Confusão - Épocas: {epocas}')
        plt.xlabel('Predito')
        plt.ylabel('Real')
        plt.savefig(f'algoritmo/lstm/lstm_matriz_confusao/confusion_matrix_{epocas}.png')

# Gráfico das métricas por épocas
plt.figure(figsize=(12, 8))
plt.plot(epochs_list, accuracy_epochs, 'b', label='Acurácia')
plt.plot(epochs_list, precision_epochs, 'g', label='Precisão')
plt.plot(epochs_list, recall_epochs, 'r', label='Recall')
plt.plot(epochs_list, f1_epochs, 'm', label='F1-Score')
plt.xlabel('Épocas')
plt.ylabel('Métricas')
plt.title('Métricas vs Épocas')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f'algoritmo/lstm/lstm_plots/metrics_plot_{saves}.png')
plt.show()
