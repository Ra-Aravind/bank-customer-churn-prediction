import pandas as pd

def preprocess(input_path, output_path):
    df = pd.read_csv(input_path)
    df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
    df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})
    df = pd.get_dummies(df, columns=['Geography'], drop_first=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Data preprocessing completed. Saved to {output_path}")

if __name__ == "__main__":
    preprocess('data/raw/Bank_Churn_Data.csv', 'data/processed/cleaned_featured.csv')
