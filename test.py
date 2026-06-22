# ================================
# ТЕСТУВАННЯ МОДЕЛЕЙ РОЗПІЗНАВАННЯ ЕМОЦІЙ - ВИПРАВЛЕНА ВЕРСІЯ
# ================================

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import pandas as pd
from tqdm.auto import tqdm
import random

# Фіксуємо seed для відтворюваності
random.seed(int(time.time()))
np.random.seed(int(time.time()))
# ================================
# НАЛАШТУВАННЯ ШЛЯХІВ
# ================================

# ВКАЖІТЬ ШЛЯХИ ДО ВАШИХ ФАЙЛІВ:
DATA_DIR = '/content/images'  # Шлях до тестового датасету
MODELS_DIR = '/content/drive/MyDrive/course_work/models'  # Папка з натренованими моделями

# Шляхи до збережених моделей
BASE_MODEL_PATH = os.path.join(MODELS_DIR, 'base_model_best.pth')
ENSEMBLE_MODEL_PATH = os.path.join(MODELS_DIR, 'ensemble_model_best.pth')

# ================================
# АРХІТЕКТУРИ МОДЕЛЕЙ (копії з train_emotions.py)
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

class FERTestDataset(Dataset):
    def __init__(self, root_dir, phase='validation'):
        self.root_dir = root_dir
        self.phase = phase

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

        # Трансформації без аугментації для тестування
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
        return image, label, img_path

# ================================
# ФУНКЦІЇ ТЕСТУВАННЯ
# ================================

def load_model(model_path, model_class):
    """Завантаження натренованої моделі"""
    if not os.path.exists(model_path):
        print(f"❌ Модель не знайдено: {model_path}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Створюємо модель
    model = model_class()

    # Завантажуємо checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.to(device)
    model.eval()

    print(f"✅ Модель завантажено: {model_path}")
    print(f"   Accuracy на валідації: {checkpoint['accuracy']:.2f}%")
    print(f"   Епоха навчання: {checkpoint['epoch']}")

    return model

def select_diverse_samples(all_labels, all_paths, emotions, samples_per_class=2):
    """Вибираємо зразки з різних класів для візуалізації"""
    sample_indices = []

    print(f"\n🔍 Вибираємо зразки для візуалізації:")
    for class_idx, emotion in enumerate(emotions):
        # Знаходимо всі індекси цього класу
        class_indices = np.where(all_labels == class_idx)[0]

        if len(class_indices) > 0:
            # Вибираємо випадково samples_per_class зразків з цього класу
            selected = np.random.choice(
                class_indices,
                size=min(samples_per_class, len(class_indices)),
                replace=False
            )
            sample_indices.extend(selected.tolist())
            print(f"   {emotion}: {len(selected)} зразків з {len(class_indices)} доступних")
        else:
            print(f"   {emotion}: 0 зразків (клас відсутній у даних)")

    # Доповнюємо до 16 зразків якщо потрібно
    while len(sample_indices) < 16:
        remaining_indices = [i for i in range(len(all_labels)) if i not in sample_indices]
        if not remaining_indices:
            break
        sample_indices.append(np.random.choice(remaining_indices))

    print(f"   Всього вибрано: {len(sample_indices[:16])} зразків")
    return sample_indices[:16]

def evaluate_model_detailed(model, test_loader, model_name, fixed_sample_indices=None):
    """Детальна оцінка моделі"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []
    all_paths = []

    print(f"\n🔍 Оцінюємо {model_name}...")

    with torch.no_grad():
        for images, labels, paths in tqdm(test_loader, desc=f'Testing {model_name}'):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

            # Зберігаємо ВСІ зображення та шляхи для можливості вибору
            for i in range(len(images)):
                img_denorm = images[i].cpu() * 0.5 + 0.5
                all_images.append(img_denorm)
                all_paths.append(paths[i])

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Загальна точність
    accuracy = (all_preds == all_labels).mean() * 100

    # Детальні метрики по класах
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=range(len(emotions)), zero_division=0
    )

    # Вибираємо зразки для візуалізації
    if fixed_sample_indices is None:
        sample_indices = select_diverse_samples(all_labels, all_paths, emotions)
    else:
        sample_indices = fixed_sample_indices
        print(f"\n🔄 Використовуємо фіксовані зразки ({len(sample_indices)} шт.)")

    # Отримуємо дані для вибраних зразків
    sample_images = [all_images[i] for i in sample_indices]
    sample_paths = [all_paths[i] for i in sample_indices]
    sample_preds = [all_preds[i] for i in sample_indices]
    sample_labels = [all_labels[i] for i in sample_indices]
    sample_probs = [all_probs[i][all_preds[i]] for i in sample_indices]  # Правильна впевненість

    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'sample_images': sample_images,
        'sample_paths': sample_paths,
        'sample_predictions': sample_preds,
        'sample_labels': sample_labels,
        'sample_probabilities': sample_probs,
        'sample_indices': sample_indices,
        'emotions': emotions
    }

def plot_sample_predictions(results, model_name):
    """Візуалізація зразкових передбачень (виправлена версія)"""
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    fig.suptitle(f'Приклади тестування - {model_name}', fontsize=16, weight='bold')

    emotions = results['emotions']

    for i in range(min(16, len(results['sample_images']))):
        row = i // 4
        col = i % 4

        # Отримуємо дані для цього зразка
        img = results['sample_images'][i].squeeze()
        path = results['sample_paths'][i]
        pred_idx = results['sample_predictions'][i]
        true_idx = results['sample_labels'][i]
        confidence = results['sample_probabilities'][i]

        # Показуємо зображення
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].axis('off')

        # Назва файлу (тільки ім'я, без шляху)
        filename = os.path.basename(path)
        if len(filename) > 20:
            filename = filename[:17] + "..."

        # Передбачення та реальність
        pred_emotion = emotions[pred_idx]
        true_emotion = emotions[true_idx]

        # Колір тексту залежно від правильності
        color = 'green' if pred_idx == true_idx else 'red'

        title = f"{filename}\nTrue: {true_emotion}\nPred: {pred_emotion}\nConf: {confidence:.2f}"
        axes[row, col].set_title(title, fontsize=9, color=color, weight='bold')

        # Додаємо рамку навколо зображення
        for spine in axes[row, col].spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    plt.tight_layout()
    plt.show()

def plot_class_analysis(results, model_name):
    """Аналіз за класами (як у звіті-прикладі)"""
    emotions = results['emotions']

    # Створюємо DataFrame для зручного відображення
    df = pd.DataFrame({
        'Клас': emotions,
        'Precision (Влучність)': [f"{p*100:.2f}%" for p in results['precision']],
        'Recall (Повнота)': [f"{r*100:.2f}%" for r in results['recall']],
        'F1-Score': [f"{f*100:.2f}%" for f in results['f1']],
        'Support': results['support']
    })

    print(f"\n📊 Аналіз за класами - {model_name}:")
    print("="*70)
    print(df.to_string(index=False))

    # Візуалізація метрик
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    # Precision
    bars1 = ax1.bar(emotions, results['precision']*100, color='skyblue', alpha=0.7, edgecolor='navy')
    ax1.set_title('Precision по класах', fontsize=14, weight='bold')
    ax1.set_ylabel('Precision (%)')
    ax1.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars1, results['precision']*100):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

    # Recall
    bars2 = ax2.bar(emotions, results['recall']*100, color='lightcoral', alpha=0.7, edgecolor='darkred')
    ax2.set_title('Recall по класах', fontsize=14, weight='bold')
    ax2.set_ylabel('Recall (%)')
    ax2.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars2, results['recall']*100):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

    # F1-Score
    bars3 = ax3.bar(emotions, results['f1']*100, color='lightgreen', alpha=0.7, edgecolor='darkgreen')
    ax3.set_title('F1-Score по класах', fontsize=14, weight='bold')
    ax3.set_ylabel('F1-Score (%)')
    ax3.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars3, results['f1']*100):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.show()

    return df

def plot_confusion_matrix(results, model_name):
    """Confusion Matrix"""
    emotions = results['emotions']
    cm = confusion_matrix(results['labels'], results['predictions'])

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=emotions, yticklabels=emotions)
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, weight='bold')
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.tight_layout()
    plt.show()

def compare_models_results(base_results, ensemble_results):
    """Порівняння результатів двох моделей"""
    emotions = base_results['emotions']

    print("\n" + "="*80)
    print("🔄 ПОРІВНЯННЯ МОДЕЛЕЙ")
    print("="*80)

    # Загальні результати
    print(f"📈 Загальна точність:")
    print(f"   Base Model:     {base_results['accuracy']:.2f}%")
    print(f"   Ensemble Model: {ensemble_results['accuracy']:.2f}%")
    print(f"   Покращення:     {ensemble_results['accuracy'] - base_results['accuracy']:+.2f}%")

    # Порівняння по класах
    comparison_df = pd.DataFrame({
        'Клас': emotions,
        'Base F1': [f"{f*100:.1f}%" for f in base_results['f1']],
        'Ensemble F1': [f"{f*100:.1f}%" for f in ensemble_results['f1']],
        'Покращення F1': [f"{(e-b)*100:+.1f}%" for b, e in zip(base_results['f1'], ensemble_results['f1'])],
        'Base Acc': [f"{p*100:.1f}%" for p in base_results['precision']],
        'Ensemble Acc': [f"{p*100:.1f}%" for p in ensemble_results['precision']]
    })

    print(f"\n📊 Порівняння по класах:")
    print(comparison_df.to_string(index=False))

    # Візуальне порівняння F1-Score
    fig, ax = plt.subplots(figsize=(12, 8))

    x = np.arange(len(emotions))
    width = 0.35

    bars1 = ax.bar(x - width/2, base_results['f1']*100, width,
                   label='Base Model', color='#ff6b6b', alpha=0.7)
    bars2 = ax.bar(x + width/2, ensemble_results['f1']*100, width,
                   label='Ensemble Model', color='#4ecdc4', alpha=0.7)

    ax.set_title('Порівняння F1-Score по класах', fontsize=16, weight='bold')
    ax.set_ylabel('F1-Score (%)', fontsize=14)
    ax.set_xlabel('Емоції', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(emotions)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Додаємо значення на стовпчики
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()

def main():
    """Головна функція тестування"""
    print("🎯 ТЕСТУВАННЯ МОДЕЛЕЙ РОЗПІЗНАВАННЯ ЕМОЦІЙ - ВИПРАВЛЕНА ВЕРСІЯ")
    print("="*70)

    # Перевірка наявності моделей
    if not os.path.exists(BASE_MODEL_PATH):
        print(f"❌ Base model не знайдено: {BASE_MODEL_PATH}")
        return

    if not os.path.exists(ENSEMBLE_MODEL_PATH):
        print(f"❌ Ensemble model не знайдено: {ENSEMBLE_MODEL_PATH}")
        return

    # Завантаження датасету
    test_dataset = FERTestDataset(DATA_DIR, phase='validation')
    if len(test_dataset) == 0:
        print(f"❌ Тестовий датасет порожній: {DATA_DIR}/validation")
        return

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f"📊 Test samples: {len(test_dataset)}")

    # Завантаження моделей
    print(f"\n📥 Завантажуємо моделі...")
    base_model = load_model(BASE_MODEL_PATH, EmotionRecognitionNet)
    ensemble_model = load_model(ENSEMBLE_MODEL_PATH, EmotionEnsembleNet)

    if base_model is None or ensemble_model is None:
        return

    # Тестування Base Model (створюємо зразки)
    print(f"\n" + "="*50)
    print("🔸 ТЕСТУВАННЯ BASE MODEL")
    print("="*50)

    base_results = evaluate_model_detailed(base_model, test_loader, "Base Model")

    print(f"✅ Base Model Results:")
    print(f"   Overall Accuracy: {base_results['accuracy']:.2f}%")
    print(f"   Avg F1-Score: {np.mean(base_results['f1'])*100:.2f}%")

    # Візуалізація Base Model
    plot_sample_predictions(base_results, "Base Model")
    base_class_df = plot_class_analysis(base_results, "Base Model")
    plot_confusion_matrix(base_results, "Base Model")

    # Тестування Ensemble Model (використовуємо ТІ Ж САМІ зразки!)
    print(f"\n" + "="*50)
    print("🔸 ТЕСТУВАННЯ ENSEMBLE MODEL")
    print("="*50)

    ensemble_results = evaluate_model_detailed(
        ensemble_model,
        test_loader,
        "Ensemble Model",
        fixed_sample_indices=base_results['sample_indices']  # <<<--- КЛЮЧОВЕ!
    )

    print(f"✅ Ensemble Model Results:")
    print(f"   Overall Accuracy: {ensemble_results['accuracy']:.2f}%")
    print(f"   Avg F1-Score: {np.mean(ensemble_results['f1'])*100:.2f}%")

    # Візуалізація Ensemble Model
    plot_sample_predictions(ensemble_results, "Ensemble Model")
    ensemble_class_df = plot_class_analysis(ensemble_results, "Ensemble Model")
    plot_confusion_matrix(ensemble_results, "Ensemble Model")

    # Порівняння моделей
    compare_models_results(base_results, ensemble_results)

    print(f"\n🎉 ТЕСТУВАННЯ ЗАВЕРШЕНО!")

    # Фінальні висновки
    improvement = ensemble_results['accuracy'] - base_results['accuracy']
    if improvement > 2:
        print("🏆 Ensemble модель значно перевершує Base модель!")
    elif improvement > 0:
        print("👍 Ensemble модель трохи кращa за Base модель")
    else:
        print("🤔 Base модель виявилась кращою за Ensemble")

    # Найкращі та найгірші класи
    best_class_base = np.argmax(base_results['f1'])
    worst_class_base = np.argmin(base_results['f1'])

    print(f"\n📈 Аналіз складності класів:")
    print(f"   Найлегший для розпізнавання: {base_results['emotions'][best_class_base]} ({base_results['f1'][best_class_base]*100:.1f}% F1)")
    print(f"   Найскладніший для розпізнавання: {base_results['emotions'][worst_class_base]} ({base_results['f1'][worst_class_base]*100:.1f}% F1)")

if __name__ == "__main__":
    main()