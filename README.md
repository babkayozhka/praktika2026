
# Распознавание дорожных знаков

## Описание проекта

Проект посвящён исследованию и сравнению различных архитектур сверточных нейронных сетей для классификации дорожных знаков на датасете GTSRB (German Traffic Sign Recognition Benchmark).

В рамках работы были обучены и протестированы следующие модели:

- CustomCNN
- LeNet5
- ResNet18
- MobileNetV2
- EfficientNet-B0

## Результаты

| Модель | Accuracy (%) |
|---------|---------:|
| EfficientNet-B0 | 98.84 |
| MobileNetV2 | 98.76 |
| ResNet18 | 98.74 |
| CustomCNN | 98.71 |
| LeNet5 | 96.29 |

Наилучший результат показала модель EfficientNet-B0.

## Структура проекта

project/
│
├── app/
│   ├── app.py
│   └── class_names.py
│
├── models/
│   └── efficientnet_b0_best.pth
│
├── results/
│   ├── metrics.json
│   └── history.json
│
├── figures/
│   ├── accuracy_comparison.png
│   ├── confusion_matrix.png
│   └── model_size.png
│
├── src/
│   └── models.py
│
├── requirements.txt
└── README.md

## Запуск приложения

streamlit run app/app.py

## Используемые технологии

- Python
- PyTorch
- Torchvision
- Streamlit
- Pandas
- NumPy
- Matplotlib

