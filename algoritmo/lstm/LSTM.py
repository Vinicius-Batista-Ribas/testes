import os
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Criar o diretório 'lstm' se ele não existir
os.makedirs('algoritmo/lstm/lstm_plots', exist_ok=True)

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pre-processamento
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

# Tokenização e padronização
max_words = 5000  # Limitar o número de palavras a serem consideradas no vocabulário
max_sequence_len = 200  # Definir o comprimento máximo da sequência

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")  # Palavra fora do vocabulário
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
X = pad_sequences(sequences, maxlen=max_sequence_len)

# Divisão dos dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Listas para armazenar as métricas para cada quantidade de épocas
epochs_list = list(range(5, 60, 5))  # Lista com as diferentes quantidades de épocas a serem testadas (5, 10, 15,..., 50)
testes = 5 # Numero de test tanto para o for quanto para a media
saves = 2 # Numero para salvar os valores


accuracy_epochs = []
precision_epochs = []
recall_epochs = []
f1_epochs = []

# Early stopping callback
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

with open(f"algoritmo/lstm/lstm_txt/lstm_results_{saves}.txt", "a") as file:

# Repetir o treinamento e avaliação para diferentes quantidades de épocas
    for epocas in epochs_list:
        # Listas para armazenar as métricas em cada repetição para o número atual de épocas
        accuracy_list = []
        precision_list = []
        recall_list = []
        f1_list = []

        # Acumular precisões e rótulos verdadeiros
        y_true_acumu = []
        y_pred_acumu = []  

        avg_accuracy = 0
        avg_precision = 0
        avg_recall = 0
        avg_f1 = 0
        total_time = 0

        for i in range(testes):  # Reduzir o número de repetições para 5
            # Construção do modelo LSTM (redefinido para cada repetição)
            model = Sequential()
            model.add(Embedding(max_words, 128, input_length=max_sequence_len))
            model.add(SpatialDropout1D(0.2))  # Evitar overfitting
            model.add(LSTM(128, return_sequences=False))  # Camada LSTM
            model.add(Dense(64, activation='relu'))  # Camada densa totalmente conectada
            model.add(Dense(1, activation='sigmoid'))  # Camada de saída para classificação binária
            
            # Compilar o modelo
            model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
            # Calcular o tempo
            start_time = time.time()
            
            # Treinamento
            history = model.fit(X_train, y_train, epochs=epocas, batch_size=128, validation_data=(X_test, y_test), verbose=1, callbacks=[early_stopping])
            
            end_time = time.time()

            # Avaliação no conjunto de teste
            y_pred = (model.predict(X_test) > 0.5).astype("int32")
            accuracy = model.evaluate(X_test, y_test, verbose=0)[1]
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            # Acumular previsoes
            y_true_acumu.extend(y_test)
            y_pred_acumu.extend(y_pred) 

            # Coletar métricas
            accuracy_list.append(accuracy)
            precision_list.append(precision)
            recall_list.append(recall)
            f1_list.append(f1)

            total_time += ((end_time - start_time) / 60)
            avg_accuracy += accuracy
            avg_precision += precision
            avg_recall += recall
            avg_f1 += f1

            # Salvar resultados em arquivo
            
            file.write("Épocas: {}, Repetição: {}\n".format(epocas, i+1))
            file.write("Acurácia: {:.3f}\n".format(accuracy))
            file.write("Precisão: {:.3f}\n".format(precision))
            file.write("Recall: {:.3f}\n".format(recall))
            file.write("F1-Score: {:.3f}\n".format(f1))
            file.write("\n")

        # Média das métricas após todas as repetições para as épocas atuais
        avg_accuracy /= testes
        avg_precision /= testes
        avg_recall /= testes
        avg_f1 /= testes

        # Coletar as médias das métricas para esta quantidade de épocas
        accuracy_epochs.append(avg_accuracy)
        precision_epochs.append(avg_precision)
        recall_epochs.append(avg_recall)
        f1_epochs.append(avg_f1)

        # Gerar matriz de confusão
        cm = confusion_matrix(y_true_acumu,y_pred_acumu)

        # # Plotar matriz confusão
        # plt.figure(figsize=(8,6))
        # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        # plt.title('Matriz confusão - Épocas: {}'.format(epocas))
        # plt.xlabel('Predito')
        # plt.ylabel('Real')
        # plt.savefig('algoritmo/lstm/lstm_matriz_confusao/confusion_matrix_{}.png'.format(epocas))
        # # Mostrar o gráfico na tela (opcional)
        


        # Salvar médias no arquivo de resultados
        file.write("Épocas: {}\n".format(epocas))
        file.write("Média de acurácia: {:.3f}\n".format(avg_accuracy))
        file.write("Média de precisão: {:.3f}\n".format(avg_precision))
        file.write("Média de recall: {:.3f}\n".format(avg_recall))
        file.write("Média de F1-Score: {:.3f}\n".format(avg_f1))
        file.write("Tempo total de treinamento: {:.2f} m\n".format(total_time))
        file.write("---------------------------------\n")



# Plotar gráficos para cada métrica vs. quantidade de épocas
plt.figure(figsize=(12, 8))

# Acurácia vs. Épocas
plt.subplot(2, 2, 1)
plt.plot(epochs_list, accuracy_epochs, 'b', label='Acurácia')
plt.xlabel('Épocas')
plt.ylabel('Acurácia')
plt.title('Acurácia vs Épocas')
plt.grid(True)
plt.legend()

# Precisão vs. Épocas
plt.subplot(2, 2, 2)
plt.plot(epochs_list, precision_epochs, 'g', label='Precisão')
plt.xlabel('Épocas')
plt.ylabel('Precisão')
plt.title('Precisão vs Épocas')
plt.grid(True)
plt.legend()

# Recall vs. Épocas
plt.subplot(2, 2, 3)
plt.plot(epochs_list, recall_epochs, 'r', label='Recall')
plt.xlabel('Épocas')
plt.ylabel('Recall')
plt.title('Recall vs Épocas')
plt.grid(True)
plt.legend()

# F1-Score vs. Épocas
plt.subplot(2, 2, 4)
plt.plot(epochs_list, f1_epochs, 'm', label='F1-Score')
plt.xlabel('Épocas')
plt.ylabel('F1-Score')
plt.title('F1-Score vs Épocas')
plt.grid(True)
plt.legend()

# Ajustar layout
plt.tight_layout()

# Salvar o gráfico em um arquivo PNG
plt.savefig(f'algoritmo/lstm/lstm_plots/metrics_plot_{saves}.png')

# Mostrar o gráfico na tela (opcional)
plt.show()
