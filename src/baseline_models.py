"""
Baseline Models: Random Forest and PyTorch Neural Network.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


class RandomForestDetector:
    """Random Forest malware detector."""
    
    def __init__(self, n_estimators=100, max_depth=20, random_state=42, n_jobs=-1):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=1
        )
        self.feature_importance = None
    
    def train(self, X_train, y_train):
        """Train Random Forest model."""
        print("\n[RandomForest] Training...")
        self.model.fit(X_train, y_train)
        self.feature_importance = self.model.feature_importances_
        print("[RandomForest] Training completed")
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities."""
        return self.model.predict_proba(X)[:, 1]
    
    def save(self, filepath):
        """Save model."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model."""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")


class MalwareDetectorNN(nn.Module):
    """PyTorch neural network for malware detection."""
    
    def __init__(self, input_dim=2351, hidden_sizes=[512, 256, 128], dropout_rate=0.3):
        super(MalwareDetectorNN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass."""
        return torch.sigmoid(self.model(x))


class NeuralNetworkTrainer:
    """Trainer for PyTorch neural network."""
    
    def __init__(self, input_dim=2351, hidden_sizes=[512, 256, 128], dropout_rate=0.3,
                 learning_rate=0.001, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MalwareDetectorNN(input_dim, hidden_sizes, dropout_rate).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = self.criterion(outputs, y_batch)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def train_with_early_stopping(self, train_loader, val_loader, num_epochs=50, 
                                  patience=10, verbose=True):
        """
        Train with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum epochs
            patience: Early stopping patience
            verbose: Print progress
        
        Returns:
            dict: Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"\n[NN] Training with early stopping (max_epochs={num_epochs}, patience={patience})...")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} - Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                if hasattr(self, 'best_model_state'):
                    self.model.load_state_dict(self.best_model_state)
                break
        
        print("[NN] Training completed")
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def predict(self, X):
        """
        Make predictions on numpy array.
        
        Args:
            X: Input features (n_samples, n_features)
        
        Returns:
            ndarray: Predicted labels (0/1)
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
        
        predictions = (outputs.cpu().numpy() > 0.5).astype(int).flatten()
        return predictions
    
    def predict_proba(self, X):
        """
        Predict probabilities.
        
        Args:
            X: Input features (n_samples, n_features)
        
        Returns:
            ndarray: Predicted probabilities for positive class
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
        
        probabilities = outputs.cpu().numpy().flatten()
        return probabilities
    
    def save(self, filepath):
        """Save model state."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model state."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Model loaded from {filepath}")


def prepare_pytorch_data(X_train, y_train, X_test, y_test, batch_size=64, 
                        val_split=0.1):
    """
    Prepare PyTorch data loaders.
    
    Args:
        X_train, y_train, X_test, y_test: Dataset
        batch_size: Batch size
        val_split: Validation split ratio
    
    Returns:
        dict: {
            'train_loader': Training DataLoader,
            'val_loader': Validation DataLoader,
            'test_loader': Test DataLoader
        }
    """
    # Split training into train and validation
    n_val = int(len(X_train) * val_split)
    indices = np.random.permutation(len(X_train))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    X_train_split = X_train[train_indices]
    y_train_split = y_train[train_indices]
    X_val = X_train[val_indices]
    y_val = y_train[val_indices]
    
    # Convert to tensors
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_split),
        torch.FloatTensor(y_train_split.reshape(-1, 1))
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val.reshape(-1, 1))
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(y_test.reshape(-1, 1))
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\n[Data] PyTorch data loaders prepared:")
    print(f"  - Train: {len(train_dataset)} samples, batch_size={batch_size}")
    print(f"  - Validation: {len(val_dataset)} samples")
    print(f"  - Test: {len(test_dataset)} samples")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'X_train': X_train_split,
        'X_val': X_val,
        'X_test': X_test,
        'y_test': y_test
    }
