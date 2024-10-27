import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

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

# DataFrame para armazenar os resultados
results = pd.DataFrame(columns=['n_estimators', 'Acurácia', 'Recall', 'Precisão', 'F1-Score'])

# Loop para rodar o treinamento e avaliação 10 vezes para cada n_estimators
for i in range(10):
    print(f"Rodada {i + 1}")

    for n in param_dist['n_estimators']:
        # Divisão dos dados em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=i)

        # Configurar o RandomizedSearchCV
        random_search = RandomizedSearchCV(estimator=xgb_model, 
                                           param_distributions={**param_dist, 'n_estimators': [n]}, 
                                           scoring='accuracy', cv=3, verbose=0, n_jobs=-1, n_iter=1)

        # Treinar o modelo com RandomizedSearchCV
        random_search.fit(X_train, y_train)

        # Melhor combinação de hiperparâmetros
        best_model = random_search.best_estimator_

        # Prever com o melhor modelo
        y_pred = best_model.predict(X_test)

        # Calcular as métricas
        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Adicionar os resultados ao DataFrame
        results = results.append({
            'n_estimators': n,
            'Acurácia': accuracy,
            'Recall': recall,
            'Precisão': precision,
            'F1-Score': f1
        }, ignore_index=True)

# Calcular a média das métricas para cada n_estimators
mean_results = results.groupby('n_estimators').mean().reset_index()

# Salvar o DataFrame em um arquivo CSV
mean_results.to_csv('xgboost_results.csv', index=False)

# Plotar as métricas em um gráfico
plt.figure(figsize=(10, 5))
metrics = ['Acurácia', 'F1-Score', 'Precisão', 'Recall']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Cores diferentes para cada métrica

for metric, color in zip(metrics, colors):
    plt.plot(mean_results['n_estimators'], mean_results[metric], marker='o', color=color, label=metric)

    # Adicionar os valores acima de cada ponto com um pequeno deslocamento
    for x, y in zip(mean_results['n_estimators'], mean_results[metric]):
        plt.text(x, y + 0.01, f"{y:.2f}", ha='center', va='bottom')  # Aumente ou diminua o valor do deslocamento conforme necessário

plt.title('Métricas Médias do Modelo XGBoost por n_estimators')
plt.xlabel('n_estimators')
plt.ylabel('Valor')
plt.ylim(0.9, 1)  # Ajustar o intervalo do eixo y
plt.legend()
plt.grid()
plt.savefig('xgboost_metrics.png')  # Salvar o gráfico
plt.show()  # Mostrar o gráfico
