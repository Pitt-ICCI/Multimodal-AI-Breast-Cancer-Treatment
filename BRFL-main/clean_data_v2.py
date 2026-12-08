import os
from PIL import Image
import shutil

def detect_truncated_images(directory):
    problematic_images = []
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            try:
                with Image.open(os.path.join(directory, filename)) as img:
                    img.load()
            except (OSError, SyntaxError) as e:
                problematic_images.append((filename, str(e)))
    return problematic_images

def move_problematic_images(directory, destination):
    problematic_images = detect_truncated_images(directory)
    for filename, error in problematic_images:
        source_path = os.path.join(directory, filename)
        destination_path = os.path.join(destination, filename)
        shutil.move(source_path, destination_path)
    return problematic_images

def recycle_bad_data(train_directories, destination):
    for directory in train_directories:
        problematic = move_problematic_images(directory, destination)
        print(f"Processing directory: {directory}")
        print(f"Problematic images: {len(problematic)}")
        for img, error in problematic:
            print(f"{img}: {error}")

if __name__ == "__main__":
    base_path = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/'
    train_directories = [os.path.join(base_path, f'val{i}') for i in range(1, 6)]
    destination = os.path.join(base_path, 'bad_data/')
    recycle_bad_data(train_directories, destination)

