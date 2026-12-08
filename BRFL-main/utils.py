import torch
import torch.nn.functional as F
#We want to measure the correlation of each feature and label
#i.e., let the model learn gamma robustly useful features
#loss = y' * r, where y' = 2*y - 1 ({1,0} -> {1, -1})#so that positive r correlates with 1 and negative r correlates with -1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def calculate_robustness(Y, representation):
    batch_size, num_features = representation.size()[:2]
    device = representation.device  # Assume device is the same for Y and representation

    # Expand Y to match the dimensions of representation
    Y_expanded = Y.view(batch_size, 1).expand(-1, num_features)
    y_matrix2 = (Y_expanded * 2 - 1).to(device)
    representation = representation.to(device)

    # Calculate the feature robustness, but retain the feature dimension
    robustness_matrix = torch.abs(y_matrix2 * representation)
    # Normalize the cost_matrix using the sigmoid function
    normalized_robustness_matrix = F.sigmoid(robustness_matrix) 
    #[batch_size, num_features]
    return normalized_robustness_matrix

def calculate_robustness_old(Y, representation):
    batch_size, n = representation.size()
    device = representation.device  # Assume device is the same for Y and representation
    Y_expanded = Y.view(batch_size, 1).expand_as(representation)
    y_matrix2 = (Y_expanded * 2 - 1).to(device)
    representation = representation.to(device)
    cost_matrix = torch.abs(y_matrix2 * representation)
    cost = torch.sum(cost_matrix) / (n * batch_size)
    return cost
def calculate_robustness_3d(Y, representation):
    batch_size,c,w,h = representation.size()
    cost = torch.tensor(0.0, requires_grad=True).to(device)
    for batchi in range(batch_size):
        y_matrix = torch.full([w,h],Y[batchi])  
        y_matrix2 = torch.mul(y_matrix, 2) - 1
        y_matrix2 = y_matrix2.to(device)
        cost_matrix = torch.mul(y_matrix2, representation[batchi,0,:])  
        cost_matrix = torch.abs(cost_matrix)
        cost_increase = torch.sum(cost_matrix)
        cost += cost_increase
    return cost 
    
