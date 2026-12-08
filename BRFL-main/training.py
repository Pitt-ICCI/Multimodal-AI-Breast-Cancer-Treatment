import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from torchattacks import PGD

import torch.optim as optim
import torch.nn as nn
from utils import calculate_robustness
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

def train_synthetic_net(model, device, num_epochs, train_loader, val_loader, lr, epsilon, gamma, top_k_feature_indices, freezeflag, percentage, patience=5):
    """
    Train the model using adversarial training with feature swapping.

    :param model: The neural network model to train.
    :param device: The device (CPU or GPU) for training.
    :param num_epochs: Number of epochs for training.
    :param train_loader: DataLoader for the training set.
    :param val_loader: DataLoader for the validation set.
    :param lr: Learning rate for the optimizer.
    :param epsilon: Epsilon value for the adversarial attack.
    :param gamma: Hyperparameter for the adversarial training.
    :param top_k_feature_indices: Indices of the top K robust features.
    :param freezeflag: Flag to freeze certain layers of the model.
    """
    topk = len(top_k_feature_indices)
    wandb.init(project='BRFL_project', name='train_run')

    # Configure W&B with hyperparameters
    wandb.config.update({
        "epochs": num_epochs,
        "learning_rate": lr,
        "epsilon": epsilon,
        "gamma": gamma,
    })

    # Freeze or unfreeze layers based on freezeflag
    if freezeflag:
        for param in model.features.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True 

        print("Freezed training the feature layers' parameters in CNN and will swap features" )
    else:
        for param in model.parameters():
            param.requires_grad = True 
        print("Training full CNN and without swapping features" )
    swapflag = freezeflag #when we freeze, we also swap

    # Early stopping initialization
    best_val_loss = np.inf
    epochs_no_improve = 0
    early_stop = False

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    first_batch = next(iter(train_loader))
    batchsize = first_batch[0].size(0) 
    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        train_loader_with_progress = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', unit='batch')
        for data, target, fnames in train_loader_with_progress:
        #for data, target, fnames in train_loader:
            data, target = data.to(device), target.to(device)
            features = model.extract_features(data)
            if swapflag and topk > 0:
                # Swap features when we topk > 0
                # Assuming features have shape [batch_size, num_features, ...]
                # And top_k_feature_indices contains indices of robust features
                num_features = features.shape[1]
                spurious_feature_indices = [idx for idx in range(num_features) if idx not in top_k_feature_indices]

                for i in range(len(data)):
                    swap_with = torch.randint(len(data), (1,)).item()
                    if swap_with != i:  # Ensure we don't swap with the same instance
                        # Swap robust features
                        features[i, top_k_feature_indices, ...] = features[swap_with, top_k_feature_indices, ...]
                        # Swap spurious features
                        features[i, spurious_feature_indices, ...] = features[swap_with, spurious_feature_indices, ...]

            output = model.classifier(features)
            # Compute loss and update
            optimizer.zero_grad()
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loader_with_progress.set_postfix(loss=loss.item())
            wandb.log({"train_loss": loss.item()})
            train_loader_with_progress.set_postfix(loss=loss.item())
            # Additional training logic

        # Validation step
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target, _ in val_loader:
                data, target = data.to(device), target.to(device)
                features = model.extract_features(data)
                output = model.classifier(features)
                val_loss += criterion(output, target).item()
        
        val_loss /= len(val_loader)

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'Early stopping triggered after {epoch + 1} epochs')
                early_stop = True
                break

        wandb.log({"validation_loss": val_loss})

    # Save the final model
    model_filename = f'checkpoints/model_batchsize{batchsize}_topk{topk}_ep{num_epochs}_lr{lr}_eps{epsilon}_freeze{freezeflag}_percentage{percentage}.pth'
    torch.save(model.state_dict(), model_filename)

    wandb.save(model_filename)
    
    wandb.finish()


def verify_with_real_data(model, device, num_epochs, real_data_loader, lr, k):
    # Freeze the entire neural network
    for param in model.parameters():
        param.requires_grad = False

    for epoch in range(num_epochs):
        # Other training logic...

        # Initialize a dictionary to accumulate robustness scores for each feature
        feature_scores = {}

        # Feature augmentation process
        for real_data, real_labels, fnames in real_data_loader:
            real_data, real_labels = real_data.to(device), real_labels.to(device)
            features = model.extract_features(real_data)  # Extract features
            #print(features.size())#batchsize x 25088

            # Assuming features is of shape [batch_size, num_features, ...]
            robustness_scores = calculate_robustness(real_labels, features)

            # Accumulate scores
            for feature_idx in range(features.size(1)):  # Iterate over each feature
                if feature_idx not in feature_scores:
                    feature_scores[feature_idx] = []
                feature_scores[feature_idx].extend(robustness_scores[:, feature_idx].tolist())

        # Calculate average scores and rank features
        avg_scores = [(feature, np.mean(scores)) for feature, scores in feature_scores.items()]
        avg_scores.sort(key=lambda x: x[1], reverse=True)  # Sort by average score in descending order
        top_k_feature_indices = [feature for feature, _ in avg_scores[:k]]  # Extract the top k feature indices


    return top_k_feature_indices 

def test_adv_net(model, device, test_loader):
    """
    Test the model on a given dataset and calculate accuracy and AUC.

    :param model: The neural network model to test.
    :param device: The device (CPU or GPU) to use for testing.
    :param test_loader: DataLoader for the test set.
    """
    model.eval()
    correct = 0
    total = 0
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for data, target, fnames in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

            # Assuming the positive class is 1 and your model outputs a probability
            # If your model outputs raw scores, apply a sigmoid or softmax as appropriate
            probs = outputs[:, 1] if outputs.shape[1] > 1 else outputs.squeeze()
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    accuracy = 100 * correct / total
    auc = roc_auc_score(all_targets, all_probs)
    print(f'Test Accuracy: {accuracy}%')
    print(f'Test AUC: {auc}')

def test_adv_net_accuracy(model, device, test_loader):
    """
    Test the model on a given dataset.

    :param model: The neural network model to test.
    :param device: The device (CPU or GPU) to use for testing.
    :param test_loader: DataLoader for the test set.
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target, fnames in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy}%')
    #wandb.log({"test_accuracy": accuracy})

    # Additional test logic (e.g., detailed performance analysis) can be added here

