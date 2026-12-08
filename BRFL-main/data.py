from ImageDataset import Dataset
import torch.utils.data

class MergedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset1, dataset2):
        self.dataset1 = dataset1
        self.dataset2 = dataset2

    def __len__(self):
        return len(self.dataset1) + len(self.dataset2)

    def __getitem__(self, idx):
        if idx < len(self.dataset1):
            return self.dataset1[idx]
        else:
            return self.dataset2[idx - len(self.dataset1)]

def _create_data_loaders(train_datapath, val_datapath, test_datapath, labelpath, batch_size, shuffle, normalize_value):
    """
    Internal function to create data loaders.

    :param train_datapath: Path to the training data.
    :param test_datapath: Path to the testing data.
    :param val_datapath: Path to the validation data.
    :param labelpath: Path to the labels.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :param normalize_value: The value to normalize the data.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    train_set = Dataset(train_datapath, labelpath, normalize_value=normalize_value)
    test_set = Dataset(test_datapath, labelpath, normalize_value=normalize_value)
    val_set = Dataset(val_datapath, labelpath, normalize_value=normalize_value)

    train_loader = torch.utils.data.DataLoader(dataset=train_set, batch_size=batch_size, shuffle=shuffle)
    test_loader = torch.utils.data.DataLoader(dataset=test_set, batch_size=batch_size, shuffle=shuffle)
    val_loader = torch.utils.data.DataLoader(dataset=val_set, batch_size=batch_size, shuffle=shuffle)

    return train_loader, val_loader, test_loader

def get_CMMD_dataset_loaders(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the CMMD dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/CMMD_trainvaltest_allv2'
    labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/CMMD/pidside2label.json'

    return _create_data_loaders(
        f'{datapath}/train{foldnumber}/', 
        f'{datapath}/val{foldnumber}/', 
        f'{datapath}/test{foldnumber}/', 
        labelpath, 
        batch_size, 
        shuffle,
        normalize_value=255
    )

def get_synthetic_dataset_loaders(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the synthetic dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/'

    return _create_data_loaders(
        f'{datapath}train_generated_CC/train{foldnumber}/', 
        f'{datapath}val_generated_CC/val{foldnumber}/', 
        f'{datapath}test_generated_CC/test{foldnumber}/', 
        labelpath, 
        batch_size, 
        shuffle,
        normalize_value=65535
    )

def get_synthetic_dataset_loaders_LIDA(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the synthetic dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv4/'

    return _create_data_loaders(
        f'{datapath}train_generated_CC/train{foldnumber}/', 
        f'{datapath}val_generated_CC/val{foldnumber}/', 
        f'{datapath}test_generated_CC/test{foldnumber}/', 
        labelpath, 
        batch_size, 
        shuffle,
        normalize_value=65535
    )

def get_dataset_loaders_synthetic_and_real(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the synthetic dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv8/'

    return _create_data_loaders(
        f'{datapath}train{foldnumber}/', 
        f'{datapath}val{foldnumber}/', 
        f'{datapath}test{foldnumber}/', 
        labelpath, 
        batch_size, 
        shuffle,
        normalize_value=65535
    )


def get_dataset_loaders_cmmd_and_real(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the merged CMMD and real datasets.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the merged training, validation, and test data loaders.
    """
    cmmd_train_loader, cmmd_val_loader, cmmd_test_loader = get_CMMD_dataset_loaders(foldnumber, batch_size, shuffle)
    real_train_loader, real_val_loader, real_test_loader = get_real_dataset_loaders(foldnumber, 100, batch_size, shuffle)  # Assuming 100% real data

    # Merged training dataset
    merged_train_set = MergedDataset(cmmd_train_loader.dataset, real_train_loader.dataset)
    merged_train_loader = torch.utils.data.DataLoader(merged_train_set, batch_size=batch_size, shuffle=shuffle)

    # Merged validation dataset
    merged_val_set = MergedDataset(cmmd_val_loader.dataset, real_val_loader.dataset)
    merged_val_loader = torch.utils.data.DataLoader(merged_val_set, batch_size=batch_size, shuffle=shuffle)

    # Merged test dataset
    merged_test_set = MergedDataset(cmmd_test_loader.dataset, real_test_loader.dataset)
    merged_test_loader = torch.utils.data.DataLoader(merged_test_set, batch_size=batch_size, shuffle=shuffle)

    return merged_train_loader, merged_val_loader, merged_test_loader

def get_dataset_loaders_LIDA_and_real(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the synthetic dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv7/'

    return _create_data_loaders(
        f'{datapath}train{foldnumber}/', 
        f'{datapath}val{foldnumber}/', 
        f'{datapath}test{foldnumber}/', 
        labelpath, 
        batch_size, 
        shuffle,
        normalize_value=65535
    )

def get_real_dataset_loaders_100(foldnumber, batch_size=2, shuffle=False):
    """
    Creates data loaders for the real dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    real_labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    real_datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/'

    return _create_data_loaders(
        f'{real_datapath}/train{foldnumber}/', 
        f'{real_datapath}/val{foldnumber}/', 
        f'{real_datapath}/test{foldnumber}/', 
        real_labelpath, 
        batch_size, 
        shuffle,
        normalize_value=65535
    )

def get_real_dataset_loaders(foldnumber, percentage, batch_size=2, shuffle=False):
    """
    Creates data loaders for the real dataset.

    :param foldnumber: The fold number to use for data partitioning.
    :param percentage: The percentage of real data to use (1, 10, 50, 100).
    :param batch_size: The size of each data batch.
    :param shuffle: Boolean to determine whether to shuffle the dataset.
    :return: A tuple containing the training, validation, and test data loaders.
    """
    real_labelpath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP/allfname2label.json'
    base_real_datapath = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/'

    if percentage == 100:
        real_datapath = base_real_datapath
    else:
        real_datapath = f'{base_real_datapath}/{percentage}_percent/'

    return _create_data_loaders(
        f'{real_datapath}train{foldnumber}/',
        f'{real_datapath}val{foldnumber}/',
        f'{real_datapath}test{foldnumber}/',
        real_labelpath,
        batch_size,
        shuffle,
        normalize_value=65535
    )

