# MagdanovAutoML

**Студент:** Магданов А.Р.  
**Группа:** ИИНм-1-25  
**Дисциплина:** Практика MLOps

Репозиторий содержит четыре лабораторные работы по построению MLOps-пайплайнов с Apache Airflow, MLflow, Kaggle, AutoML и FastAPI. Структура и общий запуск инфраструктуры повторяют проект `AutoML-main`, дополнительно включены Colab-ноутбуки и четвёртая лабораторная с развёртыванием и мониторингом.

## Структура

```text
MagdanovAutoML/
├── lab1_titanic/               # Базовый DAG: загрузка и предобработка Titanic
├── lab2_model_comparison/      # Параллельное обучение и сравнение моделей
├── lab3_dynamic_pipeline/      # Динамический AutoML для нескольких датасетов
├── lab4_end_to_end_mlops/      # Инференс, мониторинг, переобучение и API
├── docker-compose.yml          # Общая инфраструктура всех работ
├── Dockerfile.airflow
├── requirements.txt
├── .env.example
└── init-kaggle.sh
```

В каждой папке находятся собственные DAG, скрипты, зависимости, Docker Compose и файл `labN_colab.ipynb`.

## Лабораторная 1. Базовый пайплайн для одного датасета

DAG `titanic_basic_pipeline` последовательно выполняет:

1. Загрузку Titanic через Kaggle API.
2. Заполнение пропусков, создание признаков `FamilySize` и `IsAlone`, кодирование категориальных признаков.
3. Логирование параметров датасета, количества строк и столбцов в MLflow.

Учётные данные Kaggle читаются из Airflow Connection `kaggle_default` либо переменных окружения. Промежуточные данные передаются через `/tmp`.

## Лабораторная 2. Сравнительный анализ моделей с MLflow

DAG `titanic_model_comparison` добавляет разбиение train/validation и параллельное обучение четырёх алгоритмов:

- Logistic Regression;
- Random Forest;
- SVM;
- XGBoost.

Для каждого запуска сохраняются гиперпараметры, accuracy, precision, recall, F1, ROC-AUC, матрица ошибок и модель. Лучший алгоритм выбирается по F1. `CreateRegisteredModelOperator` создаёт зарегистрированную модель, после чего её версия переводится в Production. Формируется итоговый отчёт сравнения.

## Лабораторная 3. Динамический пайплайн для нескольких датасетов

DAG `dynamic_ml_pipeline` получает имя датасета из Airflow Variable `current_dataset` или параметра запуска. Конфигурации находятся в `lab3_dynamic_pipeline/config/dataset_configs.json`:

- `titanic` — бинарная классификация;
- `house_prices` — регрессия;
- `iris` — многоклассовая классификация;
- `wine_quality` — в конфигурации задана регрессия; фактический тип определяется автоматически по целевой переменной.

Пайплайн автоматически предобрабатывает данные, определяет тип целевой переменной и на его основе выбирает классификационные или регрессионные модели FEDOT и AutoSklearn. Если настроенная метрика несовместима с обнаруженным типом задачи, выбираются F1, F1-macro или RMSE. Сравнение проводится на отложенной выборке. `MLflowClientHook` используется для получения запусков эксперимента и поиска лучшего результата. DAG `dataset_orchestrator` создаёт независимые запуски для всех датасетов.

## Лабораторная 4. Полный MLOps-пайплайн с развертыванием

Состав работы:

- `mlops_training_pipeline` — обработка данных, мониторинг дрейфа, проверка условий и переобучение;
- `mlops_inference_pipeline` — загрузка Production-модели через `ModelLoadAndPredictOperator`, пакетный прогноз и сохранение в CSV и SQLite;
- `mlops_monitoring_pipeline` — мониторинг дрейфа инференс-данных и proxy-метрик прогнозов;
- `api/fastapi_app.py` — endpoints `/predict`, `/health`, `/reload-model` и `/metrics`.

Переобучение выполняется при дрейфе, высокой доле изменившихся признаков, возрасте модели более 30 дней или отсутствии Production-версии. Новая модель переводится в Production только при улучшении F1. Prometheus собирает метрики API, Grafana предоставляет интерфейс визуализации.

## Настройка Kaggle

Скопируйте пример переменных окружения и укажите свои значения:

```bash
cp .env.example .env
```

Вместо переменных окружения можно использовать `kaggle.json`:

```bash
./init-kaggle.sh
# Заполните .kaggle/kaggle.json своими учётными данными
```

Файлы `.env` и `.kaggle/` исключены из Git и не должны загружаться на GitHub.

## Запуск общей инфраструктуры

```bash
docker compose build
docker compose up -d
```

Доступные интерфейсы:

| Сервис | Адрес | Учётные данные |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5001 | — |
| FastAPI Docs | http://localhost:8000/docs | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | admin / admin |

После запуска включите нужный DAG в Airflow и запустите его вручную. Для четвёртой работы сначала выполните `mlops_training_pipeline`, затем `mlops_inference_pipeline` и `mlops_monitoring_pipeline`.

Остановка инфраструктуры:

```bash
docker compose down
```

## Запуск в Google Colab

1. Откройте нужный `labN_colab.ipynb` в Colab.
2. Скопируйте соответствующую папку лабораторной в `/content/drive/MyDrive/MLOps/` либо измените `PROJECT_DIR` в ноутбуке.
3. Добавьте секреты Colab `KAGGLE_USERNAME` и `KAGGLE_KEY`.
4. Выполните ячейки последовательно. Ячейки установки зависимостей уже добавлены.

В Colab этапы вызываются последовательно без Airflow и Docker. Обучение, MLflow-артефакты и прогнозы создаются только при выполнении соответствующих ячеек; в репозитории нет сохранённых результатов обучения или учётных данных.
