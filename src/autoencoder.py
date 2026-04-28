"""
Autoencoder for anomaly detection.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os


class Autoencoder(nn.Module):
    """Autoencoder for anomaly detection."""
    
    def __init__(self, input_dim=2351, encoding_dim=64, hidden_dims=[512, 256]):
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        decoder_hidden_dims = list(reversed(hidden_dims))
        prev_dim = encoding_dim
        
        for hidden_dim in decoder_hidden_dims:
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        """Forward pass."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AutoencoderTrainer:
    """Trainer for autoencoder."""
    
    def __init__(self, input_dim=2351, encoding_dim=64, learning_rate=0.001,
                 device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Autoencoder(input_dim, encoding_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for X_batch in train_loader:
            if isinstance(X_batch, (list, tuple)):
                X_batch = X_batch[0]
            
            X_batch = X_batch.to(self.device)
            
            self.optimizer.zero_grad()
            decoded = self.model(X_batch)
            loss = self.criterion(decoded, X_batch)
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
            for X_batch in val_loader:
                if isinstance(X_batch, (list, tuple)):
                    X_batch = X_batch[0]
                
                X_batch = X_batch.to(self.device)
                decoded = self.model(X_batch)
                loss = self.criterion(decoded, X_batch)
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
        
        print(f"\n[Autoencoder] Training with early stopping (max_epochs={num_epochs})...")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} - Train loss: {train_loss:.6f}, Val loss: {val_loss:.6f}")
            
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
        
        print("[Autoencoder] Training completed")
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def compute_reconstruction_error(self, X):
        """
        Compute reconstruction error for samples.
        
        Args:
            X: Input features (n_samples, n_features)
        
        Returns:
            ndarray: Mean squared error per sample
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            decoded = self.model(X_tensor)
        
        mse = torch.mean((X_tensor - decoded)**2, dim=1)
        return mse.cpu().numpy()
    
    def compute_anomaly_scores(self, X, threshold=None):
        """
        Compute anomaly scores (reconstruction error).
        
        Args:
            X: Input features
            threshold: Optional threshold for binary decision
        
        Returns:
            dict: {
                'scores': Reconstruction errors,
                'anomaly_mask': Binary anomaly indicators (if threshold provided)
            }
        """
        errors = self.compute_reconstruction_error(X)
        
        result = {'scores': errors}
        
        if threshold is not None:
            result['anomaly_mask'] = (errors > threshold).astype(int)
        
        return result
    
    def save(self, filepath):
        """Save model state."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)
        print(f"Autoencoder saved to {filepath}")
    
    def load(self, filepath):
        """Load model state."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Autoencoder loaded from {filepath}")


def prepare_autoencoder_data(X_train, batch_size=64, val_split=0.1):
    """
    Prepare data for autoencoder training.
    
    Args:
        X_train: Training features
        batch_size: Batch size
        val_split: Validation split ratio
    
    Returns:
        dict: {
            'train_loader': Training DataLoader,
            'val_loader': Validation DataLoader
        }
    """
    # Split into train and validation
    n_val = int(len(X_train) * val_split)
    indices = np.random.permutation(len(X_train))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    X_train_split = X_train[train_indices]
    X_val = X_train[val_indices]
    
    # Create datasets (no labels needed, unsupervised learning)
    train_dataset = TensorDataset(torch.FloatTensor(X_train_split))
    val_dataset = TensorDataset(torch.FloatTensor(X_val))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\n[Autoencoder Data] Prepared:")
    print(f"  - Train: {len(train_dataset)} samples, batch_size={batch_size}")
    print(f"  - Validation: {len(val_dataset)} samples")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'X_train': X_train_split,
        'X_val': X_val
    }
