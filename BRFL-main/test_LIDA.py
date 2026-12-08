import time
import argparse
import torch
from models import initialize_model
from data import get_synthetic_dataset_loaders, get_real_dataset_loaders
from training import verify_with_real_data, train_synthetic_net, test_adv_net

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fn', type=int, default=1, help='fold number')
    args = parser.parse_args()
    print("Running with the following configuration:")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")

    # Initialize and load the model
    model_path = '/ocean/projects/med200004p/deh95/AdversarialDefense/AdversarialTraining/checkpoints/vgg16adv_layer26__lr0.0001_percentage0.5_epsilon0.01_batchsize2_foldnumber1_rflFalse_gamma0.1GANv7.pth'
    model = torch.load(model_path)
    model = model.to(device)

    train_loader_synthetic, val_loader_synthetic, test_loader_synthetic = get_synthetic_dataset_loaders(args.fn)
    train_loader, val_loader, test_loader = get_real_dataset_loaders(args.fn, 100)

    print("start testing on synthetic dataset")
    test_adv_net(model, device, test_loader_synthetic)

    print("start testing on real dataset")
    test_adv_net(model, device, test_loader)

if __name__ == '__main__':
    start_time = time.time()
    main()

