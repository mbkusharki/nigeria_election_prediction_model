"""
BERT model for news/social sentiment analysis.
Fine-tuned for Nigerian election context.
"""

import os
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

try:
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments
    TRANSFORMERS_AVAILABLE = True
    DatasetBase = torch.utils.data.Dataset
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    DatasetBase = object


class SentimentDataset(DatasetBase):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    return {'accuracy': accuracy_score(labels, preds)}


def encode_sentiment(value):
    numeric_value = float(value)
    if numeric_value <= 0:
        return 0
    if numeric_value >= 1:
        return 2
    return 1


def train_bert_sentiment(data_path):
    """Train BERT model for three-class sentiment classification."""
    if not TRANSFORMERS_AVAILABLE:
        print('Transformers / PyTorch is not installed. Skipping BERT sentiment model training.')
        return None, None

    if not os.path.exists(data_path):
        print(f'Sentiment data not found at {data_path}. Skipping BERT model training.')
        return None, None

    df = pd.read_csv(data_path)
    if 'text' not in df.columns or 'sentiment' not in df.columns:
        raise ValueError("Sentiment data missing required columns: 'text' and 'sentiment'")
    if df.empty:
        raise ValueError('Sentiment data is empty')

    texts = df['text'].tolist()
    labels = df['sentiment'].apply(encode_sentiment).tolist()

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels if len(set(labels)) > 1 and min(labels.count(label) for label in set(labels)) >= 2 else None,
    )

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)

    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=0,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    results = trainer.evaluate()
    print(f"BERT Sentiment Accuracy: {results['eval_accuracy']}")

    model_path = os.path.join('models', 'bert_sentiment')
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    print(f'Model saved to {model_path}')
    return model, tokenizer


if __name__ == '__main__':
    data_path = os.path.join('data', 'raw', 'twitter_sentiment.csv')
    if os.path.exists(data_path):
        train_bert_sentiment(data_path)
    else:
        print(f'Sentiment data not found at {data_path}. Skipping BERT model training.')
