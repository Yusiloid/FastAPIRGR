

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import keras

# Для предобработки
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Для модели
from tensorflow import keras
from tensorflow.keras import layers

# Метрики
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# 1. Загрузка данных
df = pd.read_csv('diabetes.csv')
print(df.head())

# 2. Обработка нулей как пропущенных значений (используем медиану)
cols_with_missing_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols_with_missing_zeros:
    df[col] = df[col].replace(0, np.nan)
    median_val = df[col].median()  # Медиана устойчивее к выбросам
    df[col] = df[col].fillna(median_val)

# 3. Визуализация распределения целевой переменной
plt.figure(figsize=(6, 4))
df['Outcome'].hist()
plt.xlabel('Outcome')
plt.title('Distribution of Diabetes Outcome')
plt.show()

# Матрица корреляции
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Matrix')
plt.show()

# 4. Подготовка данных
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

# Стандартизация
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Разделение на train/test (без SMOTE на всём X!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Построение модели (в стиле Functional API, как в примере с грибами)
inputs = keras.Input(shape=(X_train.shape[1],))
x = layers.Dense(128, activation='relu')(inputs)
x = layers.Dropout(0.3)(x)
x = layers.Dense(64, activation='relu')(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(32, activation='relu')(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)

model = keras.Model(inputs=inputs, outputs=outputs)

# 6. Компиляция и обучение
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=32,
    validation_split=0.2,
    callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)],
    verbose=1
)

# 7. Оценка модели
loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n=== TEST RESULTS ===")
print(f"Test Accuracy: {test_acc:.4f}")

loss_tr, train_acc = model.evaluate(X_train, y_train, verbose=0)
print(f"\n=== TRAIN RESULTS ===")
print(f"Train Accuracy: {train_acc:.4f}")

# 8. Предсказания и метрики
y_pred = (model.predict(X_test) > 0.441).astype("int32")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

# 9. Графики обучения
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

# 10. Матрица ошибок (как в примере с грибами)
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=['No Diabetes', 'Diabetes'],
    cmap='Blues'
)
plt.title('Confusion Matrix')
plt.show()