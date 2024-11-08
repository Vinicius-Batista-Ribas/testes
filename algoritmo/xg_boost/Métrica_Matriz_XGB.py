import os
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Criar a pasta XG_results se não existir
if not os.path.exists('XG_results'):
    os.makedirs('XG_results')

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento (garante que o modelo receba dados limpos)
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

# Lista para armazenar os resultados
results = []

# Loop para rodar o treinamento e avaliação
for i in range(2):
    print(f"Rodada {i + 1}")

    # Lista temporária para armazenar as métricas de cada valor de n_estimators
    metrics_for_estimators = {n: {'Acurácia': [], 'Recall': [], 'Precisão': [], 'F1-Score': []} for n in param_dist['n_estimators']}

    for n in param_dist['n_estimators']:
        # Divisão dos dados em treino e teste (variar a seed para ter splits diferentes)
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=i)

        # Configurar o RandomizedSearchCV
        random_search = RandomizedSearchCV(estimator=xgb_model, 
                                           param_distributions={**param_dist, 'n_estimators': [n]}, 
                                           scoring='accuracy', cv=3, verbose=0, n_jobs=-1, n_iter=10)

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
        f1 = f1_score(y_test, y_pred)  # Calcular F1-score

        # Adicionar os resultados à lista temporária
        metrics_for_estimators[n]['Acurácia'].append(accuracy)
        metrics_for_estimators[n]['Recall'].append(recall)
        metrics_for_estimators[n]['Precisão'].append(precision)
        metrics_for_estimators[n]['F1-Score'].append(f1)

    # Calcular a média das métricas para cada n_estimators
    averaged_metrics = {'Rodada': i + 1}
    for n in param_dist['n_estimators']:
        averaged_metrics[n] = {
            'Acurácia': sum(metrics_for_estimators[n]['Acurácia']) / len(metrics_for_estimators[n]['Acurácia']),
            'Recall': sum(metrics_for_estimators[n]['Recall']) / len(metrics_for_estimators[n]['Recall']),
            'Precisão': sum(metrics_for_estimators[n]['Precisão']) / len(metrics_for_estimators[n]['Precisão']),
            'F1-Score': sum(metrics_for_estimators[n]['F1-Score']) / len(metrics_for_estimators[n]['F1-Score'])
        }

    results.append(averaged_metrics)

# Calcular a média das métricas de todas as rodadas
final_metrics = {n: {'Acurácia': [], 'Recall': [], 'Precisão': [], 'F1-Score': []} for n in param_dist['n_estimators']}
for res in results:
    for n in param_dist['n_estimators']:
        final_metrics[n]['Acurácia'].append(res[n]['Acurácia'])
        final_metrics[n]['Recall'].append(res[n]['Recall'])
        final_metrics[n]['Precisão'].append(res[n]['Precisão'])
        final_metrics[n]['F1-Score'].append(res[n]['F1-Score'])

# Média das métricas por n_estimators
averaged_final_metrics = []
best_n_estimators = None  # Para armazenar o melhor n_estimators com base na métrica desejada
best_accuracy = 0  # Para acompanhar a melhor acurácia

for n in param_dist['n_estimators']:
    avg_accuracy = sum(final_metrics[n]['Acurácia']) / len(final_metrics[n]['Acurácia'])
    
    # Identificar o melhor n_estimators com base na acurácia média
    if avg_accuracy > best_accuracy:
        best_accuracy = avg_accuracy
        best_n_estimators = n

    averaged_final_metrics.append({
        'n_estimators': n,
        'Acurácia': avg_accuracy,
        'Recall': sum(final_metrics[n]['Recall']) / len(final_metrics[n]['Recall']),
        'Precisão': sum(final_metrics[n]['Precisão']) / len(final_metrics[n]['Precisão']),
        'F1-Score': sum(final_metrics[n]['F1-Score']) / len(final_metrics[n]['F1-Score'])
    })

results_df = pd.DataFrame(averaged_final_metrics)
results_df.to_csv('XG_results/Métricas_XGB.csv', index=False)

print("Resultados salvos em 'XG_results/Métricas_XGB.csv.csv'")

# Calcular e plotar a matriz de confusão para o melhor n_estimators
# Divisão dos dados em treino e teste (usando uma seed fixa para consistência)
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Configurar o modelo com o melhor n_estimators
best_model = xgb.XGBClassifier(eval_metric='logloss', random_state=62, n_estimators=best_n_estimators, tree_method='hist')
best_model.fit(X_train, y_train)

# Prever com o melhor modelo
y_pred_final = best_model.predict(X_test)

# Calcular a matriz de confusão
cm_final = confusion_matrix(y_test, y_pred_final)
disp_final = ConfusionMatrixDisplay(confusion_matrix=cm_final, display_labels=['Falso', 'Verdadeiro'])
disp_final.plot(cmap=plt.cm.Blues)
plt.title(f'Matriz de Confusão')
plt.savefig(f'XG_results/Matriz-Confusão_XGB.png')  # Salvar a matriz de confusão
plt.show()  # Mostrar a matriz de confusão

# Plotar todas as métricas em um único gráfico de linhas
plt.figure(figsize=(12, 6))
for metric in ['Acurácia', 'Recall', 'Precisão', 'F1-Score']:
    plt.plot(results_df['n_estimators'], results_df[metric], marker='o', label=metric)

plt.title('Média das Métricas de Avaliação do Modelo XGBoost por n_estimators')
plt.xlabel('Número de Estimadores (n_estimators)')
plt.ylabel('Valor das Métricas')
plt.xticks(param_dist['n_estimators'])  # Definir ticks do eixo x
plt.legend(title='Métricas', title_fontsize='13', fontsize='11', loc='best')  # Legenda em português
plt.grid()
plt.tight_layout()
plt.savefig('XG_results/Métricas_XGB.png')  # Salvar o gráfico
plt.show()  # Mostrar o gráfico