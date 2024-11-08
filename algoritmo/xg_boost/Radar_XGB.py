import os
import psutil 
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import time

# Criar a pasta XG_results se não existir
if not os.path.exists('XG_results'):
    os.makedirs('XG_results')

# Carregar o dataset de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento
texts = df['preprocessed_news'].astype(str).values
labels = df['label'].values

# Vetorizar/Tokenizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts)

# Definir o modelo XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=62, tree_method='hist')

# Definir a grid de parâmetros para o RandomizedSearchCV
param_dist = {
    'n_estimators': [50, 100, 150, 200, 250, 300],
    'learning_rate': [0.01, 0.1],
    'max_depth': [3, 4],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9]
}

# Lista para armazenar os resultados
results = []

# Loop para rodar o treinamento e avaliação 1 vez
for i in range(1):
    print(f"Rodada {i + 1}")

    # Divisão dos dados em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=i)

    # Medir o tempo
    start_time = time.time()

    # Configurar o RandomizedSearchCV
    random_search = RandomizedSearchCV(estimator=xgb_model, 
                                       param_distributions=param_dist, 
                                       scoring='accuracy', cv=3, verbose=0, n_jobs=-1, n_iter=10)

    # Treinar o modelo com RandomizedSearchCV
    random_search.fit(X_train, y_train)

    # Melhor combinação de hiperparâmetros
    best_model = random_search.best_estimator_

    # Prever com o melhor modelo
    y_pred = best_model.predict(X_test)

    # Calcular a acurácia
    accuracy = accuracy_score(y_test, y_pred)

    # Medir o tempo de treinamento
    training_time = time.time() - start_time

    # Tempo de detecção de fake news
    start_detection_time = time.time()
    
    # Executar a previsão várias vezes para obter a média do tempo de detecção
    num_repeats = 100 # Número de vezes para repetir a previsão
    for _ in range(num_repeats):
        best_model.predict(X_test)
    
    detection_time = (time.time() - start_detection_time) / num_repeats

    # Obter o uso de memória em MB usando psutil
    process = psutil.Process(os.getpid())
    memory_used = process.memory_info().rss / (1024 * 1024)  # Convertendo de bytes para MB

    # Estimar a complexidade (exemplo fixo)
    complexity = 7

    # Adicionar os resultados à lista
    results.append({
        'Acurácia': accuracy,
        'Tempo de Treinamento': training_time,
        'Tempo de Detecção': detection_time,
        'Memória Usada': memory_used,
        'Complexidade': complexity
    })

# Calcular a média dos resultados
final_result = pd.DataFrame(results).mean().to_dict()

# Normalizar os valores para o gráfico de radar
max_values = {
    'Acurácia': 1,  # Acurácia já é uma proporção 
    'Tempo de Treinamento': max(final_result['Tempo de Treinamento'], 100),
    'Tempo de Detecção': max(final_result['Tempo de Detecção'], 0.007),
    'Memória Usada': max(final_result['Memória Usada'], 400),
    'Complexidade': 10  # Complexidade de 0 a 10
}
normalized_values = {k: v / max_values[k] for k, v in final_result.items()}

# Criar o gráfico de radar
labels = list(normalized_values.keys())
values = list(normalized_values.values())

# Preparar o gráfico de radar
num_vars = len(labels)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

# Completar o círculo
values += values[:1]
angles += angles[:1]

# Criar o gráfico
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
ax.fill(angles, values, color='blue', alpha=0.25)
ax.plot(angles, values, color='blue', linewidth=2)

# Adicionar os rótulos
ax.set_yticklabels([])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)

print(detection_time)
print(training_time)
plt.title('Gráfico de Radar dos Parâmetros Normalizados do Modelo', size=15)
plt.savefig('XG_results/grafico_radar_normalizado.png')  # Salvar o gráfico
plt.show()
