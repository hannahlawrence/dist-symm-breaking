import torch

def train_model(model, train_loader, lr=1e-2, n_epochs=100, device='cpu'):
    """
    Train a PyTorch model and return outputs for each input in the dataset.

    Parameters:
    - model: PyTorch model to train
    - train_loader: DataLoader providing batches of (input, target) data
    - lr: Learning rate (default 1e-2)
    - n_epochs: Number of training epochs (default 100)
    - device: Device to train on ('cpu' or 'cuda')

    Returns:
    - outputs_per_input: Model predictions for each input in the dataset
    - best_model: State dictionary of the best model
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    best_loss = float('inf')
    best_model = None
    outputs_per_input = []

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        batch_outputs = []
        for inp, tgt in train_loader:
            inp, tgt = inp.to(device), tgt.to(device)
            
            # Forward pass
            output = model(inp)
            batch_outputs.append(output.detach())
            
            # Compute loss
            loss = (output - tgt).pow(2).mean()
            epoch_loss += loss.item()
            
            # Check for best loss
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_model = model.state_dict()
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch + 1} | MSE: {epoch_loss / len(train_loader):.5f}")
        
        # Store outputs for the epoch
        outputs_per_input = torch.cat(batch_outputs, dim=0).cpu().numpy()

        # Early stopping condition
        if best_loss < 1e-12:
            print("Early stopping triggered")
            break

    return outputs_per_input, best_model

