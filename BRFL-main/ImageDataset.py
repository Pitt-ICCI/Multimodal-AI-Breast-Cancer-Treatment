import torch
import torchvision.transforms as transform
import os
import PIL.Image
import json
import numpy as np
import cv2
import copy
import re

class Dataset(torch.utils.data.Dataset):
    'Characterizes a dataset for PyTorch'
    def __init__(self, datapath, labelpath, normalize_value=255, transform=None):
        'Initialization'
        self.datapath = datapath
        #self.list_fnames = os.listdir(datapath) 
        #This change will prevent the loadImage method from attempting to open non-image files, thus avoiding the UnidentifiedImageError.
        self.list_fnames = [f for f in os.listdir(datapath) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.fname2label = json.load(open(labelpath))
        self.transform = transform
        self.normalize_value = normalize_value

    def __len__(self):
        'Denotes the total number of samples'
        return len(self.list_fnames)

    def loadImage(self,path):
        img = PIL.Image.open(path)
        img.load()
        img_array = np.array(img)
        #preprocessing for BARP from QWZ
        #img_array = np.uint8(img_array)
        #print(np.max(img_array))
        #print(np.min(img_array))

        img_array2 = copy.deepcopy(img_array)
        img_array3 = copy.deepcopy(img_array)

        img3d = cv2.merge((img_array, img_array2, img_array3))
        img_tensor = transform.ToTensor()(img3d)
        img_normalized = img_tensor.float()/self.normalize_value#65535 for barp and 255 for cmmd 
        return img_normalized


    def loadImage_FFDM(self,path):
        img = PIL.Image.open(path)
        img.load()
        img_array = np.array(img)
        #print(np.max(img_array))
        #print(np.min(img_array))
        #proprocessing for BARP from Giacomo
        if self.transform:
            img_tensor = self.transform(img_array)
        else:
            img_tensor = transform.ToTensor()(img_array)
        img_normalized = img_tensor.float()/255#65535# commented out on Jan 2023
        return img_normalized


    def __getitem__(self, index):
        'Generates one sample of data'
        # Select sample

        fname = self.list_fnames[index] 
        #print(fname)
        X = self.loadImage(self.datapath + '/' + fname)
        if "fake" in fname:
            #For fake images, the label is based on the looking of the image, for example label=1 if fname contains "fakePos"
            label = 1 if "Pos" in fname else 0
        else:
            label = self.fname2label[fname]#This is the original label
        label = torch.tensor(label, dtype=torch.long)  


        return X, label, fname 


