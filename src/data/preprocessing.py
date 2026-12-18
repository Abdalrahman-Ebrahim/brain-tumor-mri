from torchvision import transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def to_rgb(img):
    """Convert any PIL image mode (L, RGBA, P, ...) to RGB."""
    return img.convert("RGB")


def get_train_transform():
    """Transform for training: resize, light augmentation, normalize."""
    return transforms.Compose([
        transforms.Lambda(to_rgb),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform():
    """Transform for validation, testing, and the Streamlit app: no augmentation."""
    return transforms.Compose([
        transforms.Lambda(to_rgb),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])