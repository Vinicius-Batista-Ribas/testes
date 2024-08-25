from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from datasets import Dataset
import torch
import pandas as pd

# Carregar o tokenizer e o modelo pré-treinado
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased')

# Carregar o dataset de fake news
data_false = pd.read_csv('./archive/BuzzFeed_fake_news_content.csv')
# Carregar o dataset de true news
data_true = pd.read_csv('./archive/BuzzFeed_real_news_content.csv')

# Adicionar rótulo de 1 para notícias verdadeiras
data_true['label'] = 1
# Adicionar rótulo de 0 para notícias falsas
data_false['label'] = 0

# Concatenar os dois dataframes
data_complete = pd.concat([data_false, data_true], ignore_index=True)

# Extraindo a coluna 'text' e a label
text_data = data_complete['text'].tolist()
y = data_complete['label'].tolist()

# Tokenizar os dados
encodings = tokenizer(text_data, truncation=True, padding=True, max_length=512)

# Converter para dataset da Hugging Face
dataset = Dataset.from_dict({
    'input_ids': encodings['input_ids'],
    'attention_mask': encodings['attention_mask'],
    'labels': y
})

# Dividir os dados em treino e teste
train_test_split = dataset.train_test_split(test_size=0.2)
train_dataset = train_test_split['train']
test_dataset = train_test_split['test']

# Configurar o treinamento
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    evaluation_strategy="epoch",  # Adicionado para avaliação a cada epoch
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# Treinar o modelo
trainer.train()

# Avaliar o modelo e obter as predições (logits)
predictions = trainer.predict(test_dataset)

# Converter logits para classes preditas
predicted_labels = torch.argmax(torch.tensor(predictions.predictions), axis=1)

# Calcular a acurácia
accuracy = accuracy_score(predictions.label_ids, predicted_labels)
print(f'Acurácia: {accuracy}')
