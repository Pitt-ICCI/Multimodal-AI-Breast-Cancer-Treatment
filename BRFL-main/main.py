import time
import argparse
import torch
from models import initialize_model
from data import get_CMMD_dataset_loaders, get_synthetic_dataset_loaders, get_real_dataset_loaders, get_synthetic_dataset_loaders_LIDA, get_dataset_loaders_LIDA_and_real, get_dataset_loaders_synthetic_and_real, get_dataset_loaders_cmmd_and_real
from training import verify_with_real_data, train_synthetic_net, test_adv_net
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#ImageFile.LOAD_TRUNCATED_IMAGES = True

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--fn', type=int, default=1, help='fold number')
    parser.add_argument('--batchsize', type=int, default=16, help='input batch size for training [default: 16]')
    parser.add_argument('--topk', type=int, default=1024, help='Top k robust features out of 25088 features to disentangle [default: 10]')
    parser.add_argument('--epochs', type=int, default=10, help='number of epochs to train [default: 40]')
    parser.add_argument('--epsilon', type=float, default=0.01, help='scale of purturbation [default: 0.01]')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate [default: 1e-4]')
    parser.add_argument('--percentage', type=int, default=100, help='percentage of real data for verification[default: 100, choices include 50,10,1]')
    parser.add_argument('--rfl', type=bool, default=False, help='Whether to use robust feature learning [default: False]')
    parser.add_argument('--gamma', type=float, default=0.1, help='weight of robustness term [default: 0.1]')
    parser.add_argument('--data_type', choices=['real', 'cmmd', 'synthetic', 'lida', 'syntheticthenreal', 'lidathenreal', 'merged_cmmd_with_real','merged_lida_with_real', 'merged_synthetic_with_real'], default='synthetic', help='type of data for model pretraining [choices: real, synthetic, lida, default: synthetic]')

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
    train_loader_cmmd_real, val_loader_cmmd_real, test_loader_cmmd_real = get_dataset_loaders_cmmd_and_real(args.fn)
    train_loader_LIDA_real, val_loader_LIDA_real, test_loader_LIDA_real = get_dataset_loaders_LIDA_and_real(args.fn)
    train_loader_synthetic_real, val_loader_synthetic_real, test_loader_synthetic_real = get_dataset_loaders_synthetic_and_real(args.fn)
    train_loader_synthetic_LIDA, val_loader_synthetic_LIDA, test_loader_synthetic_LIDA = get_synthetic_dataset_loaders_LIDA(args.fn)
    train_loader_synthetic, val_loader_synthetic, test_loader_synthetic = get_synthetic_dataset_loaders(args.fn)
    train_loader_cmmd, val_loader_cmmd, test_loader_cmmd = get_CMMD_dataset_loaders(args.fn)
    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, 100)
    first_batch = next(iter(train_loader_synthetic))
    print(first_batch)

    #Step 1. Trust
    # Perform pre-training on source (such as synthetic or CMMD) dataset 
    freezeflag = False
    top_k_feature_indices = []
    if args.data_type == "real":
        train_synthetic_net(model, device, args.epochs, train_loader, val_loader, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.data_type == "lida":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic_LIDA, val_loader_synthetic_LIDA, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.data_type == "synthetic":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic, val_loader_synthetic, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.data_type == "cmmd":
        train_synthetic_net(model, device, args.epochs, train_loader_cmmd, val_loader_cmmd, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.data_type == "syntheticthenreal":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic, val_loader_synthetic, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
        train_synthetic_net(model, device, args.epochs, train_loader, val_loader, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    #first lida then real 
    elif args.data_type == "lidathenreal":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic_LIDA, val_loader_synthetic_LIDA, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
        train_synthetic_net(model, device, args.epochs, train_loader, val_loader, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    #lida + real as one
    elif args.data_type == "merged_lida_with_real":
        train_synthetic_net(model, device, args.epochs, train_loader_LIDA_real, val_loader_LIDA_real, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    #cmmd + real(barp) as one
    elif args.data_type == "merged_cmmd_with_real":
        train_synthetic_net(model, device, args.epochs, train_loader_cmmd_real, val_loader_cmmd_real, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    elif args.data_type == "merged_synthetic_with_real":
        train_synthetic_net(model, device, args.epochs, train_loader_synthetic_real, val_loader_synthetic_real, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)

    else:
        print("There is no such data type available!!!!!!!!!")
    #The following line serves as a baseline method, i.e., sequentially first train on synthetic and then on real data

    print("start testing on synthetic dataset")
    test_adv_net(model, device, test_loader_synthetic)

    print("start testing on real dataset")
    test_adv_net(model, device, test_loader)

    print("start testing on LIDA dataset")
    test_adv_net(model, device, test_loader_synthetic_LIDA)

    print("start testing on CMMD dataset")
    test_adv_net(model, device, test_loader_cmmd)

    #Step 2. Verify 
    # V1: Perform feature selection on real dataset 
    # Perform feature selection on both BARP and CMMD dataset 
    
    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, args.percentage)
    top_k_feature_indices_barp = verify_with_real_data(model, device, args.epochs, train_loader, args.lr, args.topk)

    train_loader_cmmd, val_loader_cmmd, test_loader_cmmd = get_CMMD_dataset_loaders(args.fn)
    top_k_feature_indices_cmmd = verify_with_real_data(model, device, args.epochs, train_loader_cmmd, args.lr, args.topk)

    top_k_feature_indices = list(set(top_k_feature_indices_barp) & set(top_k_feature_indices_cmmd))

    #Step 3. Retrain with swapped and debiased features on real dataset
    # Assuming top_k_feature_indices is a list of indices for top K features
    #swap features and retrain the MLP layer
    print("starting re-training MLP with swapped features")

    freezeflag = True 

    #train_synthetic_net(model, device, args.epochs, train_loader_cmmd_real, val_loader_cmmd_real, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    #train_synthetic_net(model, device, args.epochs, train_loader, val_loader, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)
    #Finetune on CMMD
    train_synthetic_net(model, device, args.epochs, train_loader_cmmd, val_loader_cmmd, args.lr, args.epsilon, args.gamma, top_k_feature_indices, freezeflag, args.percentage)

# Now use modified_model for testing 

    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, args.percentage)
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

