import pandas as pd

# Load the CSV file
file_path = 'algoritmo/gru/algoritmo/gru/gru_csv/gru_metrics_8.csv'
df = pd.read_csv(file_path)

# Find the row with the highest F1-Score
best_f1_score_row = df.loc[df['Média F1-Score'].idxmax()]

# Print the best results
print("Best Results based on F1-Score:")
print(best_f1_score_row)
