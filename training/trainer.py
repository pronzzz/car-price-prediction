import torch
import copy
import time

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100, patience=20):
    """
    Train the model with early stopping.
    """
    since = time.time()
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')
    early_stopping_counter = 0
    
    train_loss_history = []
    val_loss_history = []

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        train_loss_history.append(epoch_loss)

        # --- Validation Phase ---
        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_running_loss += loss.item() * inputs.size(0)
        
        val_loss = val_running_loss / len(val_loader.dataset)
        val_loss_history.append(val_loss)

        # Print progress every 10 epochs or first/last
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f'Epoch {epoch}/{num_epochs - 1} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}')

        # --- Early Stopping ---
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            early_stopping_counter = 0 # Reset counter
        else:
            early_stopping_counter += 1
            
        if early_stopping_counter >= patience:
            print(f"Early stopping trigger at epoch {epoch}")
            break

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best Val Loss: {best_loss:.4f}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model, train_loss_history, val_loss_history
