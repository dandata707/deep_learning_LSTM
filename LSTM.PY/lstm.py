import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os

# Create directory for saving plots
if not os.path.exists('LSTM_ROA_FUTURE'):
    os.makedirs('LSTM_ROA_FUTURE')

def process_data(file_path, sequence_length=1):
    """Load and preprocess data, return processed data and metadata"""
    df = pd.read_excel(file_path)
    df = df.sort_values(['V1', 'V2']).reset_index(drop=True)
    
    # Define feature columns
    feature_cols = [col for col in df.columns if col not in ['V0', 'V1', 'V2', 'ROA', 'ROE', 'V2_encode']]
    
    # One-hot encoding for bank codes
    bank_dummies = pd.get_dummies(df['V1'], prefix='bank')
    bank_cols = bank_dummies.columns.tolist()
    df = pd.concat([df, bank_dummies], axis=1)

    X_sequences = []
    y_targets = []
    
    for bank in df['V1'].unique():
        bank_data = df[df['V1'] == bank].sort_values('V2').reset_index(drop=True)
        
        if len(bank_data) < sequence_length + 3:
            continue
        for i in range(sequence_length, len(bank_data)):
            seq_features = bank_data[feature_cols].iloc[i-sequence_length:i].values
            seq_roa = bank_data['ROA'].iloc[i-sequence_length:i].values.reshape(-1, 1)
            seq_bank = bank_data[bank_cols].iloc[i-sequence_length:i].values
            
            sequence = np.concatenate([seq_features, seq_roa, seq_bank], axis=1)
            X_sequences.append(sequence)
            y_targets.append(bank_data['ROA'].iloc[i])
    
    X = np.array(X_sequences)
    y = np.array(y_targets)
    
    # Scale features
    scaler_X = StandardScaler()
    n_samples, seq_len, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    X_scaled = scaler_X.fit_transform(X_reshaped).reshape(n_samples, seq_len, n_features)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42
    )
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler_X': scaler_X,
        'feature_cols': feature_cols,
        'bank_cols': bank_cols,
        'n_features': n_features,
        'sequence_length': sequence_length
    }

def build_model(sequence_length, n_features):
    """Build and compile LSTM model"""
    sequence_input = Input(shape=(sequence_length, n_features), name='sequence_input')
    
    lstm_out = LSTM(84, return_sequences=True, dropout=0.3)(sequence_input)
    lstm_out = LSTM(84, return_sequences=True, dropout=0.3)(sequence_input)
    lstm_out = LSTM(64, dropout=0.2, return_sequences=False)(lstm_out)
    dense = Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(lstm_out)
    dense = Dropout(0.3)(dense)
    dense = Dense(42, activation='relu', kernel_regularizer=regularizers.l2(0.01))(dense)
    dense = Dropout(0.2)(dense)
    dense = Dense(42, activation='relu', kernel_regularizer=regularizers.l2(0.01))(dense)
    dense = Dropout(0.2)(dense)
    dense = Dense(12, activation='relu', kernel_regularizer=regularizers.l2(0.01))(dense)
    dense = Dropout(0.2)(dense)
    dense = Dense(12, activation='relu', kernel_regularizer=regularizers.l2(0.01))(dense)
    dense = Dropout(0.2)(dense)
    output = Dense(1, activation='linear', name='roa_output')(dense)
    
    model = Model(inputs=sequence_input, outputs=output)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='mse', metrics=['mae'])
    
    return model

def predict_model(model, X):
    """Make predictions using the trained model"""
    return model.predict(X).flatten()

def evaluate_model(y_true, y_pred):
    """Evaluate model performance"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    return {'mse': mse, 'rmse': rmse, 'r2': r2, 'mape': mape}

def plot_results(history, y_true, y_pred, run_number):
    """Create and save visualization plots"""
    # Scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, color='blue', alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'g--', lw=2)
    plt.xlabel('True ROA')
    plt.ylabel('Predicted ROA')
    plt.title(f'Predicted vs True LSTM ROA Predictions - Run {run_number}')
    plt.text(0.05, 0.95, f'R-squared = {r2_score(y_true, y_pred):.3f}', transform=plt.gca().transAxes)
    plt.text(0.05, 0.90, f'RMSE = {np.sqrt(mean_squared_error(y_true, y_pred)):.2f}', transform=plt.gca().transAxes)
    plt.text(0.05, 0.85, f'MAPE = {np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100:.2f}%', transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(f'LSTM_ROA_FUTURE/scatter_plot_lstm_roa_run_{run_number}.png')
    plt.close()
    
    # Training history plot
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'Model Loss - Run {run_number}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title(f'Model MAE - Run {run_number}')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'LSTM_ROA_FUTURE/loss_mae_plot_lstm_roa_run_{run_number}.png')
    plt.close()

def main():
    rmses, mapes, r2s = [], [], []
    n_runs = 30
    
    for run in range(1, n_runs + 1):
        print(f"\nRun {run}/{n_runs}")
        
        # Process data
        data = process_data('bank_data_encoded.xlsx', sequence_length=1)
        
        # Build and train model
        model = build_model(data['sequence_length'], data['n_features'])
        history = model.fit(
            data['X_train'], data['y_train'],
            validation_data=(data['X_val'], data['y_val']),
            epochs=1500,
            batch_size=64,
            verbose=1,
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001)
            ]
        )
        
        # Make predictions
        y_pred = predict_model(model, data['X_test'])
        
        # Evaluate results
        metrics = evaluate_model(data['y_test'], y_pred)
        
        # Store metrics
        rmses.append(metrics['rmse'])
        mapes.append(metrics['mape'])
        r2s.append(metrics['r2'])
        
        # Plot results
        plot_results(history, data['y_test'], y_pred, run)
    
    # Calculate and save average metrics
    avg_rmse = np.mean(rmses)
    avg_mape = np.mean(mapes)
    avg_r2 = np.mean(r2s)
    
    print("\nAverage Metrics over 30 runs:")
    print(f"Average RMSE: {avg_rmse:.2f}")
    print(f"Average MAPE: {avg_mape:.2f}%")
    print(f"Average R-squared: {avg_r2:.3f}")
    
    with open('LSTM_ROA_FUTURE/average_metrics_lstm_roa_encoded.txt', 'w') as f:
        f.write(f"Average Metrics over 30 runs (LSTM ROA Encoded):\n")
        f.write(f"Average RMSE: {avg_rmse:.2f}\n")
        f.write(f"Average MAPE: {avg_mape:.2f}%\n")
        f.write(f"Average R-squared: {avg_r2:.3f}\n")

if __name__ == "__main__":
    main()