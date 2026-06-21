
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

