import os
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GRU, Embedding, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns

def create_directory(directory):
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)

def load_dataset(filepath):
    """Load dataset from a CSV file."""
    return pd.read_csv(filepath)

def preprocess_data(df, max_words, max_sequence_len):
    """Preprocess text data and tokenize."""
    texts = df['preprocessed_news'].astype(str).values
    labels = df['label'].values
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=max_sequence_len)
    return X, labels, tokenizer

def build_model(max_words, max_sequence_len):
    """Build and compile the GRU model."""
    model = Sequential([
        Embedding(max_words, 128, input_length=max_sequence_len),
        SpatialDropout1D(0.2),
        GRU(128, return_sequences=False),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
    return model

def plot_confusion_matrix(cm, epochs, directory):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Matriz confusão - Épocas: {epochs}')
    plt.xlabel('Predito')
    plt.ylabel('Real')
    plt.savefig(f'{directory}/confusion_matrix_{epochs}.png')
    plt.close()

def plot_metrics(epochs_list, accuracy_epochs, precision_epochs, recall_epochs, f1_epochs, directory):
    """Plot and save metrics vs. epochs."""
    if not (len(epochs_list) == len(accuracy_epochs) == len(precision_epochs) == len(recall_epochs) == len(f1_epochs)):
        raise ValueError("Todas as listas de métricas devem ter o mesmo comprimento que epochs_list.")
    
    plt.figure(figsize=(12, 8))
    metrics = [('Acurácia', accuracy_epochs, 'b'), ('Precisão', precision_epochs, 'g'), 
               ('Recall', recall_epochs, 'r'), ('F1-Score', f1_epochs, 'm')]
    
    for i, (name, values, color) in enumerate(metrics, 1):
        plt.subplot(2, 2, i)
        plt.plot(epochs_list, values, color, label=name)
        plt.xlabel('Épocas')
        plt.ylabel(name)
        plt.title(f'{name} vs Épocas')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{directory}/epochs_metrics_plot.png')
    plt.close()

def calculate_execution_time(start_time, end_time):
    """Calculate and print the execution time of the code."""
    execution_time = end_time - start_time
    hours, rem = divmod(execution_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Tempo de execução: {int(hours):02}:{int(minutes):02}:{seconds:05.2f}")

def save_metrics_to_file(epochs_list, accuracy_epochs, precision_epochs, recall_epochs, f1_epochs, directory):
    """Save average metrics to a text file."""
    avg_accuracy = sum(accuracy_epochs) / len(accuracy_epochs)
    avg_precision = sum(precision_epochs) / len(precision_epochs)
    avg_recall = sum(recall_epochs) / len(recall_epochs)
    avg_f1 = sum(f1_epochs) / len(f1_epochs)
    
    with open(f'{directory}/average_metrics.txt', 'w') as file:
        file.write(f'Média de Acurácia: {avg_accuracy:.4f}\n')
        file.write(f'Média de Precisão: {avg_precision:.4f}\n')
        file.write(f'Média de Recall: {avg_recall:.4f}\n')
        file.write(f'Média de F1-Score: {avg_f1:.4f}\n')

# Exemplo de uso das funções
if __name__ == "__main__":
    start_time = time.time()
    
    # Definir parâmetros
    max_words = 5000
    max_sequence_len = 200
    epochs_list = list(range(5, 60, 5))
    accuracy_epochs = []
    precision_epochs = []
    recall_epochs = []
    f1_epochs = []
    results_dir = 'gru_results'
    
    # Criar diretório para resultados
    create_directory(results_dir)
    
    # Carregar e preprocessar dados
    df = load_dataset('../../archive/dataset.csv')
    X, labels, tokenizer = preprocess_data(df, max_words, max_sequence_len)
    
    # Dividir dados em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
    
    # Treinar e avaliar o modelo para diferentes quantidades de épocas
    for epochs in epochs_list:
        model = build_model(max_words, max_sequence_len)
        history = model.fit(X_train, y_train, epochs=epochs, batch_size=64, validation_data=(X_test, y_test), verbose=1)
        
        y_pred = (model.predict(X_test) > 0.5).astype("int32")
        accuracy = model.evaluate(X_test, y_test, verbose=0)[1]
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        accuracy_epochs.append(accuracy)
        precision_epochs.append(precision)
        recall_epochs.append(recall)
        f1_epochs.append(f1)
        
        cm = confusion_matrix(y_test, y_pred)
        plot_confusion_matrix(cm, epochs, results_dir)
    
    # Plotar métricas
    plot_metrics(epochs_list, accuracy_epochs, precision_epochs, recall_epochs, f1_epochs, results_dir)
    
    # Salvar métricas médias em um arquivo
    save_metrics_to_file(epochs_list, accuracy_epochs, precision_epochs, recall_epochs, f1_epochs, results_dir)
    
    end_time = time.time()
    calculate_execution_time(start_time, end_time)