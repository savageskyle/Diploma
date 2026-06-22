# ================================
# НАВЧАННЯ МОДЕЛЕЙ РОЗПІЗНАВАННЯ ЕМОЦІЙ
# ================================

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from tqdm.auto import tqdm

# ================================
# НАЛАШТУВАННЯ
# ================================

DATA_DIR = '/content/images'
MODELS_DIR = '/content/drive/MyDrive/course_work/models'

os.makedirs(MODELS_DIR, exist_ok=True)

# ================================
# АРХІТЕКТУРИ МОДЕЛЕЙ
# ================================

class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels // 8, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        attention = self.conv1(avg_pool)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention

class EmotionRecognitionNet(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(EmotionRecognitionNet, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.block1 = self._make_block(32, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.block2 = self._make_block(64, 128)
        self.attention2 = AttentionBlock(128)
        self.pool2 = nn.MaxPool2d(2)

        self.block3 = self._make_block(128, 256)
        self.attention3 = AttentionBlock(256)
        self.pool3 = nn.MaxPool2d(2)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(dropout_rate * 0.5)
        self.fc2 = nn.Linear(128, num_classes)

        self._initialize_weights()

    def _make_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.attention2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.attention3(x)
        x = self.pool3(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x

    def get_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.attention2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.attention3(x)
        x = self.pool3(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        return x

class EmotionEnsembleNet(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionEnsembleNet, self).__init__()

        self.global_branch = EmotionRecognitionNet(num_classes, dropout_rate=0.3)

        self.region_branch = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Dropout2d(0.1)
        )

        self.fusion_fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(256 + 64, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(192, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        global_features = self.global_branch.get_features(x)
        regional_features = self.region_branch(x)
        regional_features = torch.flatten(regional_features, 1)
        combined = torch.cat([global_features, regional_features], dim=1)
        output = self.fusion_fc(combined)
        return output

# ================================
# ДАТАСЕТ
# ================================

class FERDataset(Dataset):
    def __init__(self, root_dir, phase='train', augment=False):
        self.root_dir = root_dir
        self.phase = phase
        self.augment = augment

        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        self.emotion_to_idx = {emotion: idx for idx, emotion in enumerate(self.emotions)}

        self.image_paths = []
        self.labels = []

        data_dir = os.path.join(root_dir, phase)
        for emotion in self.emotions:
            emotion_dir = os.path.join(data_dir, emotion)
            if os.path.exists(emotion_dir):
                for img_name in os.listdir(emotion_dir):
                    if img_name.endswith(('.jpg', '.jpeg', '.png')):
                        self.image_paths.append(os.path.join(emotion_dir, img_name))
                        self.labels.append(self.emotion_to_idx[emotion])

        if phase == 'train' and augment:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(
                    degrees=5,
                    translate=(0.15, 0.15),
                    scale=(0.85, 1.15),
                    shear=5
                ),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label

# ================================
# НАВЧАННЯ
# ================================

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

def check_dataset_structure(data_dir):
    print(f"Checking dataset structure: {data_dir}")

    if not os.path.exists(data_dir):
        print(f"Error: Path does not exist: {data_dir}")
        return False

    train_dir = os.path.join(data_dir, 'train')
    validation_dir = os.path.join(data_dir, 'validation')

    print(f"Train directory exists: {os.path.exists(train_dir)}")
    print(f"Validation directory exists: {os.path.exists(validation_dir)}")

    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

    train_total = 0
    val_total = 0

    if os.path.exists(train_dir):
        print("TRAIN SET:")
        for emotion in emotions:
            emotion_path = os.path.join(train_dir, emotion)
            if os.path.exists(emotion_path):
                count = len([f for f in os.listdir(emotion_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   {emotion:8s}: {count:5d} images")
                train_total += count
        print(f"   {'TOTAL':8s}: {train_total:5d} images")

    if os.path.exists(validation_dir):
        print("VALIDATION SET:")
        for emotion in emotions:
            emotion_path = os.path.join(validation_dir, emotion)
            if os.path.exists(emotion_path):
                count = len([f for f in os.listdir(emotion_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   {emotion:8s}: {count:5d} images")
                val_total += count
        print(f"   {'TOTAL':8s}: {val_total:5d} images")

    return train_total > 0

def train_model(model, train_loader, val_loader, model_name, num_epochs=35, lr=0.001, weight_decay=2e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=lr/100
    )

    early_stopping = EarlyStopping(patience=15, min_delta=0.001)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        train_pbar = tqdm(train_loader, desc=f'{model_name} Epoch {epoch+1}/{num_epochs}')
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            current_lr = optimizer.param_groups[0]['lr']
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%',
                'LR': f'{current_lr:.6f}'
            })

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        train_acc = 100. * correct / total if total > 0 else 0
        val_acc = 100. * val_correct / val_total if val_total > 0 else train_acc
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0

        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = os.path.join(MODELS_DIR, f'{model_name}_best.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': val_acc,
                'epoch': epoch + 1,
                'model_type': model_name,
                'optimizer_state_dict': optimizer.state_dict()
            }, model_path)
            print(f"New best model saved: {val_acc:.2f}%")

        if early_stopping(avg_val_loss):
            print(f"Early stopping triggered after {epoch+1} epochs")
            break

        scheduler.step()

    final_model_path = os.path.join(MODELS_DIR, f'{model_name}_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'accuracy': val_acc,
        'epoch': epoch + 1,
        'model_type': model_name,
        'history': history
    }, final_model_path)

    print(f"Final model saved: {final_model_path}")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    return history, best_val_acc

def plot_training_comparison(base_history, ensemble_history, base_acc, ensemble_acc):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    epochs_base = range(1, len(base_history['train_loss']) + 1)
    epochs_ensemble = range(1, len(ensemble_history['train_loss']) + 1)

    # Training Loss
    ax1.plot(epochs_base, base_history['train_loss'], label='Base Model', color='#ff6b6b', linewidth=2)
    ax1.plot(epochs_ensemble, ensemble_history['train_loss'], label='Ensemble Model', color='#4ecdc4', linewidth=2)
    ax1.set_title('Training Loss Comparison', fontsize=14, weight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Validation Loss
    ax2.plot(epochs_base, base_history['val_loss'], label='Base Model', color='#ff6b6b', linewidth=2)
    ax2.plot(epochs_ensemble, ensemble_history['val_loss'], label='Ensemble Model', color='#4ecdc4', linewidth=2)
    ax2.set_title('Validation Loss Comparison', fontsize=14, weight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Training Accuracy
    ax3.plot(epochs_base, base_history['train_acc'], label='Base Model', color='#ff6b6b', linewidth=2)
    ax3.plot(epochs_ensemble, ensemble_history['train_acc'], label='Ensemble Model', color='#4ecdc4', linewidth=2)
    ax3.set_title('Training Accuracy Comparison', fontsize=14, weight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy (%)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Validation Accuracy
    ax4.plot(epochs_base, base_history['val_acc'], label='Base Model', color='#ff6b6b', linewidth=2)
    ax4.plot(epochs_ensemble, ensemble_history['val_acc'], label='Ensemble Model', color='#4ecdc4', linewidth=2)
    ax4.set_title('Validation Accuracy Comparison', fontsize=14, weight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Summary table
    print("\n" + "="*70)
    print("TRAINING RESULTS")
    print("="*70)
    print(f"│ {'Model':<20} │ {'Best Val Acc':<12} │ {'Parameters':<10} │ {'Improvement':<12} │")
    print("│" + "-"*66 + "│")

    base_params = sum(p.numel() for p in EmotionRecognitionNet().parameters())
    ensemble_params = sum(p.numel() for p in EmotionEnsembleNet().parameters())
    improvement = ensemble_acc - base_acc

    print(f"│ {'Base Model':<20} │ {base_acc:<11.2f}% │ {base_params:<9,} │ {'-':<12} │")
    print(f"│ {'Ensemble Model':<20} │ {ensemble_acc:<11.2f}% │ {ensemble_params:<9,} │ {improvement:<+11.2f}% │")

def main():
    print("EMOTION RECOGNITION MODEL TRAINING")
    print("="*60)

    if not check_dataset_structure(DATA_DIR):
        print("Error: Incorrect dataset structure!")
        return

    train_dataset = FERDataset(DATA_DIR, phase='train', augment=True)
    val_dataset = FERDataset(DATA_DIR, phase='validation', augment=False)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,
                            num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                          num_workers=0, pin_memory=True)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Training Base Model
    print("\n" + "="*60)
    print("EXPERIMENT 1: BASE MODEL")
    print("="*60)

    base_model = EmotionRecognitionNet(num_classes=7, dropout_rate=0.3)
    base_params = sum(p.numel() for p in base_model.parameters())
    print(f"Base model parameters: {base_params:,}")

    base_history, base_acc = train_model(
        model=base_model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_name='base_model',
        num_epochs=35,
        lr=0.001,
        weight_decay=2e-4
    )

    # Training Ensemble Model
    print("\n" + "="*60)
    print("EXPERIMENT 2: ENSEMBLE MODEL")
    print("="*60)

    ensemble_model = EmotionEnsembleNet(num_classes=7)
    ensemble_params = sum(p.numel() for p in ensemble_model.parameters())
    print(f"Ensemble model parameters: {ensemble_params:,}")

    ensemble_history, ensemble_acc = train_model(
        model=ensemble_model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_name='ensemble_model',
        num_epochs=35,
        lr=0.0005,
        weight_decay=3e-4
    )

    # Results comparison
    plot_training_comparison(base_history, ensemble_history, base_acc, ensemble_acc)

    print(f"\nTRAINING COMPLETED!")
    print(f"Models saved in: {MODELS_DIR}")
    print(f"Base Model Best Accuracy: {base_acc:.2f}%")
    print(f"Ensemble Model Best Accuracy: {ensemble_acc:.2f}%")

    improvement = ensemble_acc - base_acc
    if improvement > 3:
        print("Ensemble model significantly better!")
    elif improvement > 1:
        print("Ensemble model better")
    elif improvement > -1:
        print("Models show similar results")
    else:
        print("Base model still better")

if __name__ == "__main__":
    main()