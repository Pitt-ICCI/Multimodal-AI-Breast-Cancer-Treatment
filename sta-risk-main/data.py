import glob
import os

from PIL import Image

import torch
import torchvision.transforms as transforms
from torch.utils.data import ConcatDataset, Dataset


class CancerDataset(Dataset):
    def __init__(self, root_dir, max_seq_len=5, transform=None):
        super().__init__()
        self.root_dir = root_dir
        self.max_seq_len = max_seq_len
        self.transform = transform
        self.is_cancer = "Cancer" in os.path.basename(root_dir)

        self.patient_ids = [
            patient_id
            for patient_id in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, patient_id))
        ]

        self.samples = []
        for patient_id in self.patient_ids:
            patient_dir = os.path.join(root_dir, patient_id)
            visits = []
            for subfolder in os.listdir(patient_dir):
                subfolder_path = os.path.join(patient_dir, subfolder)
                if not os.path.isdir(subfolder_path):
                    continue
                if subfolder.startswith("prior_"):
                    num_str = subfolder.split("_")[1]
                    if num_str.isdigit():
                        visits.append((-12 * int(num_str), subfolder_path))
                elif subfolder == "current":
                    visits.append((0, subfolder_path))

            visits.sort(key=lambda item: item[0])
            if len(visits) < 2:
                continue

            for visit_index, (present_offset, _) in enumerate(visits):
                history_visits = visits[: visit_index + 1]
                if len(history_visits) < 2:
                    continue
                time_to_event = -present_offset if present_offset < 0 else 0.0
                event_indicator = 1 if self.is_cancer else 0
                self.samples.append(
                    {
                        "patient_id": patient_id,
                        "history_visits": history_visits,
                        "time_to_event": float(time_to_event),
                        "event_indicator": event_indicator,
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        visits = sample["history_visits"]
        time_to_event = sample["time_to_event"]
        event_indicator = sample["event_indicator"]

        seq_len = len(visits)
        if seq_len > self.max_seq_len:
            visits = visits[-self.max_seq_len :]
            seq_len = self.max_seq_len

        images_list = []
        raw_times_list = []
        view_names = ["L_CC", "R_CC", "L_MLO", "R_MLO"]

        for offset, visit_dir in visits:
            four_views = []
            for view_name in view_names:
                pattern = os.path.join(visit_dir, f"*{view_name}*.png")
                matches = glob.glob(pattern)
                if matches:
                    image = Image.open(matches[0]).convert("RGB")
                    if self.transform:
                        image = self.transform(image)
                    four_views.append(image)
                else:
                    four_views.append(torch.zeros((3, 256, 256)))
            images_list.append(torch.stack(four_views, dim=0))
            raw_times_list.append(offset)

        if seq_len < self.max_seq_len:
            pad_len = self.max_seq_len - seq_len
            pad_image = torch.zeros_like(images_list[0])
            for _ in range(pad_len):
                images_list.insert(0, pad_image)
                raw_times_list.insert(0, -999.0)
            seq_len = self.max_seq_len

        images = torch.stack(images_list, dim=0)
        first_real_time = next((time for time in raw_times_list if time != -999.0), 0.0)
        visit_times = []
        for time in raw_times_list:
            if time == -999.0:
                visit_times.append(-999.0)
            else:
                visit_times.append(time - first_real_time)

        return (
            images,
            event_indicator,
            torch.tensor(visit_times, dtype=torch.float32),
            seq_len,
            float(time_to_event),
            event_indicator,
        )


def build_default_transform(prob: float, degree: int):
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=prob),
            transforms.RandomRotation(degrees=degree),
            transforms.ToTensor(),
        ]
    )


def build_full_dataset(args):
    transform = build_default_transform(args.prob, args.degree)
    ds_cancer = CancerDataset(args.cancer_dir, max_seq_len=args.max_seq_len, transform=transform)
    ds_control = CancerDataset(args.control_dir, max_seq_len=args.max_seq_len, transform=transform)
    return ConcatDataset([ds_cancer, ds_control])
