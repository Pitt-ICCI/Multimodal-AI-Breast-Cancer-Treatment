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
    problematic_images = []
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            try:
                with Image.open(os.path.join(directory, filename)) as img:
                    img.load()
            except (OSError, SyntaxError) as e:
                problematic_images.append((filename, str(e)))
                source_path = os.path.join(directory, filename)
                destination_path = os.path.join(destination, filename)
                shutil.move(source_path, destination_path)
    return problematic_images


def detect_bad_data():
    directory = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/train1/'
    truncated = detect_truncated_images(directory)
    print(f"Truncated images: {len(truncated)}")
    for img in truncated:
        print(img)

def recycle_bad_data():
    directory = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/train1/'
    destination = '/ocean/projects/med200004p/deh95/AdversarialDefense/data/BARP_trainvaltest_allv3/bad_data/'
    problematic = move_problematic_images(directory, destination)
    print(f"Problematic images: {len(problematic)}")
    for img, error in problematic:
        print(f"{img}: {error}")

if __name__ == "__main__":
    #detect_bad_data()
    recycle_bad_data()

