from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

# Carregar o dataset de fake news
data_false = pd.read_csv('./archive/BuzzFeed_fake_news_content.csv')
# Carregar o dataset de true news
data_true = pd.read_csv('./archive/BuzzFeed_real_news_content.csv')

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

# Treinar e avaliar o Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)
print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# Treinar e avaliar o SVM
svm_model = SVC()
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))
