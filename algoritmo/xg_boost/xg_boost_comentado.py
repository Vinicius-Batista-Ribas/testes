import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_score, recall_score

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento (garante que o modelo receba dados limpos)
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo
#df['preprocessed_news']: Acessa a coluna do DataFrame que contém as notícias já pré-processadas (ou seja, tratadas para remover elementos desnecessários e formatadas de maneira adequada).
#.astype(str): Converte cada entrada dessa coluna em uma string, garantindo que todos os dados sejam do tipo string, o que é importante para as operações de vetorização que virão a seguir.
#.values: Extrai os dados em forma de array NumPy, que será utilizado posteriormente.

# Vetorizar/Tokenizar os dados com TF-IDF (Essa técnica transforma o conjunto de textos em representações numéricas que o modelo pode entender, facilitando a análise e a classificação)
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts)
#Calcula a importância de cada termo em relação ao conjunto de documentos, equilibrando a frequência do termo no documento (TF) e sua raridade no conjunto total (IDF).
# max_features=3000: Limita a matriz resultante aos 3000 termos mais relevantes. Isso reduz a dimensionalidade e pode melhorar o desempenho do modelo.
#fit: Aprende a representação dos termos a partir do conjunto de textos (texts).
#transform: Aplica essa representação e cria uma matriz esparsa X, onde:
    ##Linhas: Correspondem a cada notícia.
    ##Colunas: Correspondem aos 3000 termos mais relevantes.
    ##Valores: Representam a importância de cada termo na respectiva notícia, segundo o cálculo TF-IDF.

# Divisão dos dados em treino e teste (garante que os modelos sejam avaliados de maneira eficaz)
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
#X: Matriz de características (representações numéricas das notícias).
#labels: Vetor de rótulos (verdadeiro ou falso para cada notícia).
#test_size=0.2: 20% dos dados são reservados para teste, 80% para treinamento.
#random_state=42: Garante a reprodutibilidade da divisão.
#X_train: Dados de características para treinamento.
#X_test: Dados de características para teste.
#y_train: Rótulos para o conjunto de treinamento.
#y_test: Rótulos para o conjunto de teste.


# Definir o modelo XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=62, tree_method='hist')  
#xgb.XGBClassifier(...): Esta função cria uma instância do classificador XGBoost. Aqui estão os parâmetros utilizados:
    ##eval_metric='logloss': Define a métrica de avaliação a ser utilizada durante o treinamento. O "log loss" (ou perda logarítmica) é uma métrica comum para problemas de classificação, que penaliza previsões incorretas, com uma penalidade maior para previsões muito distantes do rótulo verdadeiro.
    ##random_state=62: Garante a reprodutibilidade dos resultados, permitindo que a inicialização do modelo e a divisão dos dados sejam feitas da mesma maneira em cada execução.
    ##tree_method='hist': Este parâmetro especifica o método de construção da árvore. O método 'hist' é uma abordagem eficiente que utiliza histogramas para acelerar a construção das árvores, especialmente útil em conjuntos de dados grandes.

# Definir a grid de parâmetros para o RandomizedSearchCV (facilita a busca por configurações ótimas, aumentando a eficácia e robustez do modelo.)
param_dist = {
    'n_estimators': [50, 100], #Número de árvores a serem construídas no modelo (50 ou 100).
    'learning_rate': [0.01, 0.1], #Taxa de aprendizado que controla a contribuição de cada árvore na previsão (0.01 ou 0.1). 
    'max_depth': [3, 4],  #Profundidade máxima das árvores (3 ou 4), que controla o overfitting.
    'subsample': [0.8, 0.9], #Proporção de amostras a serem utilizadas para treinar cada árvore (0.8 ou 0.9), que ajuda a evitar overfitting.
    'colsample_bytree': [0.8, 0.9] #Proporção de recursos (features) a serem utilizados por árvore (0.8 ou 0.9), que também reduz overfitting.
}

# Configurar o RandomizedSearchCV (para otimizar o desempenho do XGboost)
random_search = RandomizedSearchCV(estimator=xgb_model, param_distributions=param_dist, scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=10)
#stimator=xgb_model: Especifica o modelo que será otimizado, que neste caso é o classificador XGBoost previamente definido.
#param_distributions=param_dist: Indica o dicionário de hiperparâmetros que será utilizado para a busca, onde várias combinações dos hiperparâmetros serão testadas.
#scoring='accuracy': Define a métrica que será usada para avaliar o desempenho do modelo durante a busca. Neste caso, a acurácia é utilizada como critério de avaliação.
#cv=3: Número de divisões (folds) para a validação cruzada. A validação cruzada ajuda a garantir que o modelo seja testado em diferentes subconjuntos dos dados, proporcionando uma avaliação mais robusta.
#verbose=2: Controla a quantidade de informações exibidas durante o processo de busca. O valor 2 significa que mais detalhes sobre o progresso serão mostrados.
#n_jobs=-1: Permite que a busca utilize todos os núcleos disponíveis do processador, acelerando o processo de otimização ao realizar cálculos em paralelo.
#n_iter=10: Especifica o número de combinações de hiperparâmetros a serem testadas. Neste caso, 10 combinações aleatórias de hiperparâmetros serão avaliadas.

# Treinar o modelo com RandomizedSearchCV
random_search.fit(X_train, y_train)
#X_train: Este é o conjunto de características de treinamento, que foi criado a partir dos dados de notícias processados. Ele contém as representações TF-IDF das notícias que serão usadas como entrada para o modelo.
#y_train: Este é o vetor de rótulos correspondente ao conjunto de treinamento, que indica se cada notícia é verdadeira ou falsa.

# Melhor combinação de hiperparâmetros
print("Melhores parâmetros encontrados:", random_search.best_params_)
#random_search.best_params_: Este atributo do objeto random_search contém um dicionário com os hiperparâmetros que resultaram na melhor acurácia durante o treinamento. Esses parâmetros foram otimizados ao longo das diferentes combinações testadas.

# Prever com o melhor modelo
best_model = random_search.best_estimator_
y_pred = best_model.predict(X_test)
#best_model = random_search.best_estimator_:
    ##Este comando extrai o melhor modelo treinado (o estimador com a melhor combinação de hiperparâmetros) do objeto random_search.
    ##O best_estimator_ é o modelo XGBoost que obteve o melhor desempenho em termos de acurácia nos dados de treinamento.
#y_pred = best_model.predict(X_test):
    ##Aqui, o método predict é chamado no best_model para fazer previsões sobre o conjunto de teste (X_test).
    ##X_test contém as representações TF-IDF das notícias não vistas que estão sendo classificadas.
    ##y_pred é um array que armazena as previsões feitas pelo modelo para o conjunto de teste, indicando se cada notícia é classificada como verdadeira ou falsa.


conf_matrix = confusion_matrix(y_test, y_pred)

# Extraindo os valores da matriz de confusão
TN, FP, FN, TP = conf_matrix.ravel()

# Avaliar o modelo
print("Acurácia:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Precisão:", precision_score(y_test, y_pred))
print("Relatório de Classificação do XGBoost:")
print(classification_report(y_test, y_pred))
print("Matriz de Confusão:")
print(conf_matrix)
print("Verdadeiros Positivos (TP):", TP)
print("Falsos Negativos (FN):", FN)
print("Falsos Positivos (FP):", FP)
print("Verdadeiros Negativos (TN):", TN)


