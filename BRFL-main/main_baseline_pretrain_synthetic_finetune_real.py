import time
import argparse
import torch
from models import initialize_model
from data import get_CMMD_dataset_loaders, get_synthetic_dataset_loaders, get_real_dataset_loaders, get_synthetic_dataset_loaders_LIDA
from training import verify_with_real_data, train_synthetic_net, test_adv_net
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#ImageFile.LOAD_TRUNCATED_IMAGES = True

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--fn', type=int, default=1, help='fold number')
    parser.add_argument('--batchsize', type=int, default=8, help='input batch size for training [default: 8]')
    parser.add_argument('--topk', type=int, default=1024, help='Top k robust features out of 25088 features to disentangle [default: 10]')
    parser.add_argument('--epochs', type=int, default=40, help='number of epochs to train [default: 40]')
    parser.add_argument('--epsilon', type=float, default=0.01, help='scale of purturbation [default: 0.01]')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate [default: 1e-4]')
    parser.add_argument('--percentage', type=int, default=100, help='percentage of real data for verification[default: 100, choices include 50,10,1]')
    parser.add_argument('--rfl', type=bool, default=False, help='Whether to use robust feature learning [default: False]')
    parser.add_argument('--gamma', type=float, default=0.1, help='weight of robustness term [default: 0.1]')
    parser.add_argument('--pretrain_data_type', choices=['cmmd', 'synthetic', 'lida'], default='synthetic', help='type of data for model pretraining [choices include cmmd,synthetic, lida, default: synthetic]')
    args = parser.parse_args()
    print("Running with the following configuration:")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")

    # Initialize model
    #model = initialize_model('vgg16', freeze_layers=26)
    model = initialize_model()
    model = model.to(device)

    print("starting the first loop")
    # Get data loaders
    train_loader_synthetic_LIDA, val_loader_synthetic_LIDA, test_loader_synthetic_LIDA = get_synthetic_dataset_loaders_LIDA(args.fn)
    train_loader_synthetic, val_loader_synthetic, test_loader_synthetic = get_synthetic_dataset_loaders(args.fn)
    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, 100)
    train_loader_cmmd, val_loader_cmmd, test_loader_cmmd = get_CMMD_dataset_loaders(args.fn)
    first_batch = next(iter(train_loader_synthetic))
    print(first_batch)

    #Step 1. Trust
    # Perform pretraining on source dataset such as synthetic, LIDA, or CMMD 
    freezeflag = False
    top_k_feature_indices = []
    if args.pretrain_data_type == "cmmd":
        train_synthetic_net(model, device, args.epochs, train_loader_cmmd, val_loader_cmmd, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.pretrain_data_type == "lida":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic_LIDA, val_loader_synthetic_LIDA, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.pretrain_data_type == "synthetic":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic, val_loader_synthetic, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    else:
        print("Unknown pretraining data type")
    

    print("start testing on synthetic dataset")
    test_adv_net(model, device, test_loader_synthetic)

    print("start testing on real dataset")
    test_adv_net(model, device, test_loader)

    print("start testing on LIDA dataset")
    test_adv_net(model, device, test_loader_synthetic_LIDA)

    print("start testing on CMMD dataset")
    test_adv_net(model, device, test_loader_cmmd)

    #Step 3. Finetune on real data 
    # Assuming top_k_feature_indices is a list of indices for top K features
    #swap features and retrain the MLP layer
    print("starting re-training MLP with swapped features")

    freezeflag = False 

    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, 100)
    train_synthetic_net(model, device, args.epochs, train_loader, val_loader, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)

# Now use modified_model for testing 

    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, 100)
    print("start testing on synthetic dataset")
    test_adv_net(model, device, test_loader_synthetic)
    print("start testing on real dataset")
    test_adv_net(model, device, test_loader)
    print("start testing on LIDA dataset")
    test_adv_net(model, device, test_loader_synthetic_LIDA)
    print("start testing on CMMD dataset")
    test_adv_net(model, device, test_loader_cmmd)


    # Calculate and print elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f'Total training and testing time: {elapsed_time:.2f} seconds')

if __name__ == '__main__':
    start_time = time.time()
    main()

