import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import torchvision.transforms as T
import numpy as np
import re
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

from pmc_clip.model.pmc_clip import PMC_CLIP
from pmc_clip.model.config import CLIPVisionCfg, CLIPTextCfg

CSV_PATH = "/ocean/projects/med200004p/yye2/CLIP/PMC-CLIP/experiments/E2_two.csv"
IMG_DIR = "/ocean/projects/med200004p/yye2/CLIP/CEM/all_images"
CKPT_PATH = "/ocean/projects/med200004p/yye2/CLIP/checkpoint.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
print(f">>> Device set to {DEVICE}")

class MultiModalDataset(Dataset):
    def __init__(self, df, img_dir):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transforms = T.Compose([
            T.Resize((224,224)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711])
        ])
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image_path'].replace("\\", "/"))
        image = Image.open(img_path).convert('RGB')
        image = self.transforms(image)
        label = int(row['label'])
        return image, label

class Args:
    device = DEVICE
    mlm = False

vision_cfg = CLIPVisionCfg(
    backbone='ModifiedRN50',
    layers=(3, 4, 6, 3),
    width=64,
    head_width=64,
    image_size=224
)

text_cfg = CLIPTextCfg(
    bert_model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    width=768
)
embed_dim = 768
args = Args()

print(">>> Loading PMC-CLIP checkpoint...")

try:
    from numpy import core as _np_core
except ImportError:
    import numpy.core as _np_core
torch.serialization.add_safe_globals([np.dtype, _np_core.multiarray.scalar])

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
state_dict = ckpt['state_dict']

model = PMC_CLIP(args, embed_dim, vision_cfg, text_cfg, quick_gelu=True)
model.load_state_dict(state_dict, strict=False)
model = model.to(DEVICE)
model.eval()
for p in model.parameters():
    p.requires_grad = False
print(">>> PMC-CLIP loaded.")

label_texts = [
    "This is a mammography image showing benign breast lesion.",
    "This is a mammography image showing malignant breast lesion."
]

with torch.no_grad():
    dummy_img = torch.zeros(len(label_texts), 3, 224, 224).to(DEVICE)
    dummy_img_feat = model.encode_image(dummy_img)['image_features']

    text_inputs = {
        "bert_input": label_texts,
        "bert_label": label_texts
    }
    text_features = model.encode_text(text_inputs, dummy_img_feat)['text_features']
    text_features = F.normalize(text_features, dim=-1)

df_all = pd.read_csv(CSV_PATH)
df_all['image_path'] = df_all['image_path'].apply(lambda x: re.sub(r'\s+', '', str(x)))
df_all['image_path'] = df_all['image_path'].str.replace("\\", "/", regex=False)

dataset = MultiModalDataset(df_all, IMG_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

all_labels, all_preds, all_probs = [], [], []
total_loss = 0.0
num_batches = 0

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        img_features = model.encode_image(imgs)['image_features']
        img_features = F.normalize(img_features, dim=-1)

        logits = img_features @ text_features.T
        probs = logits.softmax(dim=-1)

        preds = torch.argmax(probs, dim=-1)

        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        num_batches += 1

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_labels = np.array(all_labels)
all_preds = np.array(all_preds)
all_probs = np.array(all_probs)

mean_loss = total_loss / num_batches

print(f"Total samples: {len(all_labels)}")
print(classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant'], digits=4))

print(f"Total samples: {len(all_labels)}")  

report_str = classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant'], digits=4)
print(report_str)

auroc = roc_auc_score(all_labels, all_probs[:, 1])
ap = average_precision_score(all_labels, all_probs[:, 1])

print(f"\nE2 two without")  

print(f"Total samples: {len(all_labels)}")  
print(f"Mean Loss: {mean_loss:.4f}")  

print(f"AUROC: {auroc:.4f}")
print(f"AP:    {ap:.4f}")


