"""
LSTM model for time-series election prediction (economic/polling trends).
Using PyTorch instead of TensorFlow.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, seq_length):
    """Create sequences for LSTM input."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, -1])
    return np.array(X), np.array(y)

def train_lstm_model(data_path):
    """Train LSTM model on time-series data."""
    if not TORCH_AVAILABLE:
        print("PyTorch is not installed. Skipping LSTM model training.")
        return None

    # Load time-series data (e.g., economic indicators over time)
    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print(f"Time-series data not found at {data_path}. Skipping LSTM model training.")
        return None

    # Prepare data
    features = ['gdp_growth', 'inflation', 'unemployment']
    target = 'vote_share'

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[features + [target]])

    # Create sequences
    seq_length = 12  # 12 months
    X, y = create_sequences(scaled_data, seq_length)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create datasets
    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Model
    input_size = len(features) + 1  # +1 for target in sequence
    model = LSTMModel(input_size=input_size)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    # Evaluation
    model.eval()
    with torch.no_grad():
        test_losses = []
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            test_losses.append(loss.item())

        avg_test_loss = np.mean(test_losses)
        print(f"LSTM Test MSE: {avg_test_loss}")

    # Save model
    model_path = os.path.join('models', 'lstm_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    return model

if __name__ == "__main__":
    data_path = os.path.join('data', 'processed', 'time_series_economic.csv')
    if os.path.exists(data_path):
        train_lstm_model(data_path)
    else:
        print(f"Time-series data not found at {data_path}. Skipping LSTM model training.")