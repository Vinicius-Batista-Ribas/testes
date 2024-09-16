from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

# Carregar o dataset de fake news
data_false = pd.read_csv('archive/BuzzFeed_fake_news_content.csv')
# Carregar o dataset de true news
data_true = pd.read_csv('archive/BuzzFeed_real_news_content.csv')  # Corrigido para carregar o dataset correto

# Adicionar rótulo de 1 para notícias verdadeiras
data_true['label'] = 1
# Adicionar rótulo de 0 para notícias falsas
data_false['label'] = 0

data_complete = pd.concat([data_false, data_true], ignore_index=True)

# Extraindo a coluna 'text'
text_data = data_complete['text']

y = data_complete['label']

# Exemplo de vetorizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(text_data)  # text_data é a sua lista de textos

# Dividir os dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=62)

# Treinar e avaliar o AdaBoost
# Usando um classificador base simples, como um DecisionTreeClassifier
base_classifier = DecisionTreeClassifier(max_depth=1)  # Árvores de decisão rasas como classificadores fracos

# Usar o algoritmo 'SAMME' para evitar o aviso de obsolescência
ada_model = AdaBoostClassifier(base_classifier, n_estimators=100, algorithm='SAMME', random_state=62)
ada_model.fit(X_train, y_train)
y_pred_ada = ada_model.predict(X_test)
print("AdaBoost Accuracy:", accuracy_score(y_test, y_pred_ada))
print("AdaBoost Classification Report:")
print(classification_report(y_test, y_pred_ada))
