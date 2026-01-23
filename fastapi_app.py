
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
import joblib
import os
from datetime import datetime
import uvicorn
from contextlib import asynccontextmanager

# ================ LIFESPAN MANAGER (вместо on_event) ================
models = {}
scaler = StandardScaler()
encoders = {}
data = None
cluster_names = ["Эконом-класс", "Комфорт-класс", "Бизнес-класс", "Премиум-класс"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения"""
    print("=" * 60)
    print("🚀 ЗАПУСК API САМОЛЁТ")
    print("=" * 60)

    global data
    data = load_data()

    if data is not None and len(data) > 100:
        print(f"📊 Загружено {len(data)} записей")
        print("🎯 Обучение моделей...")
        train_all_models()
        print("✅ API готово к работе!")
        print("\n🌐 Доступные endpoints:")
        print("  http://localhost:8000")
        print("  http://localhost:8000/docs")
        print("  http://localhost:8000/predict")
        print("  http://localhost:8000/clusters")
        print("=" * 60)
    else:
        print("⚠️  Недостаточно данных для обучения")
        print("   Используются тестовые данные...")
        generate_sample_data()
        train_all_models()

    yield

    # Очистка при завершении
    print("\n🛑 Остановка API...")


# ================ ИНИЦИАЛИЗАЦИЯ APP ================
app = FastAPI(
    title="Самолёт - ML API для прогнозирования цен",
    description="API для прогнозирования стоимости недвижимости и кластеризации объектов",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan  # Используем lifespan вместо on_event
)


# ================ МОДЕЛИ ДАННЫХ ================
class FlatFeatures(BaseModel):
    """Характеристики квартиры"""
    area: float = Field(..., gt=0, description="Площадь в м²", example=65.5)
    rooms: int = Field(..., gt=0, description="Количество комнат", example=2)
    metro_distance_km: float = Field(..., ge=0, description="Расстояние до метро в км", example=5.2)
    floor: int = Field(..., gt=0, description="Этаж", example=7)
    total_floors: int = Field(..., gt=0, description="Всего этажей", example=16)
    has_parking: bool = Field(True, description="Наличие парковки", example=True)
    has_finish: str = Field("чистовая", description="Отделка", example="чистовая")
    developer_class: str = Field("комфорт", description="Класс недвижимости", example="комфорт")
    district: Optional[str] = Field(None, description="Округ Москвы", example="САО")

    class Config:
        protected_namespaces = ()  # Решение проблемы с предупреждениями Pydantic


class PredictionResponse(BaseModel):
    """Ответ с прогнозом"""
    predicted_price_per_m2: float = Field(..., description="Предсказанная цена за м²")
    predicted_total_price: float = Field(..., description="Общая стоимость")
    cluster: int = Field(..., description="Номер кластера")
    cluster_name: str = Field(..., description="Название кластера")
    confidence: float = Field(..., description="Доверительная оценка")
    model_metrics: Dict[str, float] = Field(..., description="Метрики модели")
    recommendations: List[str] = Field(..., description="Рекомендации")

    class Config:
        protected_namespaces = ()


class ClusterInfo(BaseModel):
    """Информация о кластере"""
    cluster_id: int = Field(..., description="ID кластера")
    name: str = Field(..., description="Название")
    size: int = Field(..., description="Количество объектов")
    avg_price: float = Field(..., description="Средняя цена за м²")
    avg_area: float = Field(..., description="Средняя площадь")
    avg_metro_distance: float = Field(..., description="Среднее расстояние до метро")
    description: str = Field(..., description="Описание сегмента")

    class Config:
        protected_namespaces = ()


class ModelMetrics(BaseModel):
    """Метрики моделей"""
    model_name: str = Field(..., description="Название модели")
    rmse: float = Field(..., description="RMSE")
    r2: float = Field(..., description="R² score")
    mae: float = Field(..., description="MAE")
    silhouette_score: float = Field(..., description="Silhouette Score")

    class Config:
        protected_namespaces = ()


# ================ ФУНКЦИИ ДЛЯ РАБОТЫ С ДАННЫМИ ================
def generate_sample_data():
    """Генерация тестовых данных, если нет реальных"""
    global data
    print("🔧 Генерация тестовых данных...")

    np.random.seed(42)
    n_samples = 500

    data_dict = {
        'area': np.random.uniform(30, 120, n_samples),
        'rooms': np.random.choice([1, 2, 3, 4], n_samples, p=[0.3, 0.4, 0.2, 0.1]),
        'metro_distance_km': np.random.exponential(5, n_samples),
        'floor': np.random.randint(1, 25, n_samples),
        'total_floors': np.random.randint(5, 25, n_samples),
        'has_parking': np.random.choice([True, False], n_samples, p=[0.7, 0.3]),
        'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], n_samples, p=[0.2, 0.6, 0.2]),
        'developer_class': np.random.choice(['эконом', 'комфорт', 'бизнес'], n_samples, p=[0.4, 0.4, 0.2]),
        'district': np.random.choice(['САО', 'СВАО', 'ВАО', 'ЮВАО', 'ЮАО', 'ЗАО', 'СЗАО', 'НАО'], n_samples)
    }

    # Генерация цены
    base_price = 200000
    data_dict['price_per_m2'] = (
            base_price +
            data_dict['area'] * 1000 +
            data_dict['rooms'] * 20000 +
            (1 / (data_dict['metro_distance_km'] + 1)) * 50000 +
            np.random.normal(0, 30000, n_samples)
    )

    # Коррекция по классу
    class_correction = {
        'эконом': 0.8,
        'комфорт': 1.0,
        'бизнес': 1.3
    }

    for i in range(n_samples):
        data_dict['price_per_m2'][i] *= class_correction[data_dict['developer_class'][i]]

    data_dict['price_per_m2'] = np.maximum(data_dict['price_per_m2'], 100000)

    data = pd.DataFrame(data_dict)
    print(f"✅ Сгенерировано {len(data)} тестовых записей")


def load_data():
    """Загрузка данных"""
    try:
        data_path = "data/samolet/latest_data.csv"
        if os.path.exists(data_path):
            df = pd.read_csv(data_path, encoding='utf-8-sig')
            print(f"📂 Загружено из {data_path}")

            # Предобработка
            df = preprocess_data(df)

            # Проверяем необходимые колонки
            required_cols = ['area', 'rooms', 'metro_distance_km', 'price_per_m2']
            missing = [col for col in required_cols if col not in df.columns]

            if missing:
                print(f"⚠️  Отсутствуют колонки: {missing}")
                return None

            return df
        else:
            print("📂 Файл данных не найден")
            return None

    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return None


def preprocess_data(df):
    """Предобработка данных"""
    df_processed = df.copy()

    # Кодируем категориальные признаки
    categorical_cols = ['has_finish', 'developer_class', 'district']

    for col in categorical_cols:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[f"{col}_encoded"] = le.fit_transform(
                df_processed[col].astype(str).fillna('unknown')
            )
            encoders[col] = le

    # Создаем новые признаки
    if 'floor' in df_processed.columns and 'total_floors' in df_processed.columns:
        df_processed['floor_ratio'] = df_processed['floor'] / df_processed['total_floors']

    return df_processed


def get_feature_columns():
    """Получение списка признаков"""
    base_features = [
        'area', 'rooms', 'metro_distance_km', 'floor',
        'total_floors', 'floor_ratio'
    ]

    # Добавляем закодированные признаки
    encoded_features = [f"{col}_encoded" for col in ['has_finish', 'developer_class', 'district']]

    return [f for f in base_features + encoded_features if f in (data.columns if data is not None else [])]


def train_all_models():
    """Обучение всех моделей"""
    global models, scaler

    print("📈 Подготовка данных для обучения...")

    # Выбираем признаки
    feature_cols = get_feature_columns()
    X = data[feature_cols].fillna(0)
    y = data['price_per_m2']

    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Нормализация
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"📊 Обучение на {len(X_train)} записях, тест: {len(X_test)}")

    # 1. Baseline - RandomForest
    print("🎯 Обучение baseline модели (RandomForest)...")
    rf_baseline = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_baseline.fit(X_train_scaled, y_train)

    # Оценка baseline
    y_pred_baseline = rf_baseline.predict(X_test_scaled)
    baseline_metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred_baseline)),
        'r2': r2_score(y_test, y_pred_baseline),
        'mae': np.mean(np.abs(y_test - y_pred_baseline))
    }

    # Важность признаков
    feature_importance = dict(zip(feature_cols, rf_baseline.feature_importances_))
    print("📊 Важность признаков (Top 5):")
    for feat, imp in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"   {feat}: {imp:.3f}")

    # 2. Улучшенная модель - Gradient Boosting
    print("🚀 Обучение улучшенной модели (Gradient Boosting)...")
    gb_improved = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    gb_improved.fit(X_train_scaled, y_train)

    # Оценка улучшенной модели
    y_pred_improved = gb_improved.predict(X_test_scaled)
    improved_metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred_improved)),
        'r2': r2_score(y_test, y_pred_improved),
        'mae': np.mean(np.abs(y_test - y_pred_improved))
    }

    # 3. Кластеризация
    print("🏘️  Выполнение кластеризации...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_train_scaled)

    # Оценка кластеризации
    silhouette = silhouette_score(X_train_scaled, clusters)

    # Сохраняем кластеры в данных
    data['cluster'] = kmeans.predict(scaler.transform(X))

    # Сохраняем модели
    models = {
        'baseline': {
            'model': rf_baseline,
            'metrics': baseline_metrics,
            'type': 'RandomForest',
            'feature_importance': feature_importance
        },
        'improved': {
            'model': gb_improved,
            'metrics': improved_metrics,
            'type': 'GradientBoosting'
        },
        'clustering': {
            'model': kmeans,
            'silhouette_score': silhouette
        },
        'current': 'improved'  # По умолчанию используем улучшенную модель
    }

    print(f"✅ Baseline RMSE: {baseline_metrics['rmse']:.0f}, R²: {baseline_metrics['r2']:.3f}")
    print(f"🚀 Improved RMSE: {improved_metrics['rmse']:.0f}, R²: {improved_metrics['r2']:.3f}")
    print(f"🏘️  Silhouette Score: {silhouette:.3f}")

    # Сохраняем модели
    save_models()


def save_models():
    """Сохранение моделей"""
    try:
        os.makedirs("models", exist_ok=True)

        save_data = {
            'models': models,
            'scaler': scaler,
            'encoders': encoders,
            'feature_columns': get_feature_columns(),
            'cluster_names': cluster_names,
            'data_info': {
                'size': len(data),
                'columns': list(data.columns),
                'cluster_distribution': data['cluster'].value_counts().to_dict()
            }
        }

        joblib.dump(save_data, "models/samolet_models.joblib")
        print("💾 Модели сохранены в models/samolet_models.joblib")

    except Exception as e:
        print(f"⚠️  Ошибка сохранения моделей: {e}")


def prepare_input_features(flat: FlatFeatures):
    """Подготовка признаков для предсказания"""
    # Создаем словарь с признаками
    input_dict = flat.dict()

    # Кодируем категориальные признаки
    for col in ['has_finish', 'developer_class', 'district']:
        encoder_key = f"{col}_encoded"
        if col in encoders:
            value = input_dict.get(col)
            if value is not None:
                try:
                    input_dict[encoder_key] = encoders[col].transform([str(value)])[0]
                except:
                    # Если значение не было в обучающих данных
                    input_dict[encoder_key] = -1
        else:
            input_dict[encoder_key] = 0

    # Создаем новые признаки
    input_dict['floor_ratio'] = input_dict['floor'] / input_dict['total_floors']

    # Выбираем нужные признаки в правильном порядке
    feature_cols = get_feature_columns()
    features = []

    for col in feature_cols:
        features.append(input_dict.get(col, 0))

    return np.array(features).reshape(1, -1)


def predict_price(flat: FlatFeatures, model_type="current"):
    """Предсказание цены"""
    if not models:
        raise ValueError("Модели не обучены")

    # Выбираем модель
    if model_type == "current":
        model_type = models.get('current', 'improved')

    model_info = models.get(model_type)
    if not model_info:
        raise ValueError(f"Модель {model_type} не найдена")

    model = model_info['model']

    # Подготовка признаков
    features = prepare_input_features(flat)
    features_scaled = scaler.transform(features)

    # Предсказание
    price_per_m2 = model.predict(features_scaled)[0]
    total_price = price_per_m2 * flat.area

    # Определение кластера
    cluster_model = models['clustering']['model']
    cluster_id = cluster_model.predict(features_scaled)[0]
    cluster_name = cluster_names[min(int(cluster_id), len(cluster_names) - 1)]

    # Рекомендации
    recommendations = generate_recommendations(flat, price_per_m2, cluster_id)

    return {
        "predicted_price_per_m2": float(price_per_m2),
        "predicted_total_price": float(total_price),
        "cluster": int(cluster_id),
        "cluster_name": cluster_name,
        "confidence": 0.85,
        "model_metrics": model_info['metrics'],
        "recommendations": recommendations
    }


def generate_recommendations(flat: FlatFeatures, predicted_price: float, cluster_id: int) -> List[str]:
    """Генерация рекомендаций"""
    recommendations = []

    # Анализируем цену
    cluster_data = data[data['cluster'] == cluster_id]
    if len(cluster_data) > 0:
        cluster_avg_price = cluster_data['price_per_m2'].mean()

        if predicted_price > cluster_avg_price * 1.15:
            recommendations.append(
                "Цена выше среднего по сегменту. Рассмотрите улучшение характеристик или снижение цены.")
        elif predicted_price < cluster_avg_price * 0.85:
            recommendations.append("Цена ниже среднего по сегменту. Возможна недооценка объекта.")

    # Анализируем характеристики
    if flat.metro_distance_km > 15:
        recommendations.append(
            "Большое расстояние до метро может снижать привлекательность. Уделите внимание транспортной доступности.")

    if flat.area < 40 and flat.rooms > 1:
        recommendations.append("Компактная планировка. Рассмотрите варианты перепланировки.")

    if not flat.has_parking:
        recommendations.append("Отсутствие парковки может быть критично. Рассмотрите добавление парковочных мест.")

    # Рекомендации по сегменту
    if cluster_id == 0:  # Эконом
        recommendations.append("Для эконом-класса важны цена и транспортная доступность.")
    elif cluster_id == 1:  # Комфорт
        recommendations.append("Для комфорт-класса важен баланс цены и качества.")
    elif cluster_id >= 2:  # Бизнес и выше
        recommendations.append("Для премиального сегмента важны дополнительные опции и локация.")

    return recommendations


# ================ API ENDPOINTS ================

@app.get("/")
async def root():
    """Главная страница API"""
    return {
        "message": "ML API для компании Самолёт",
        "version": "2.0.0",
        "developer": "Команда ML-анализа",
        "project": "Прогнозирование цен на недвижимость",
        "endpoints": {
            "/predict": "POST - Прогноз цены квартиры",
            "/clusters": "GET - Анализ кластеров",
            "/metrics": "GET - Метрики моделей",
            "/stats": "GET - Статистика данных",
            "/health": "GET - Проверка состояния",
            "/docs": "GET - Документация API",
            "/features": "GET - Важность признаков"
        },
        "models_loaded": bool(models),
        "data_size": len(data) if data is not None else 0,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
async def health_check():
    """Проверка состояния API"""
    status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models": {
            "baseline": models.get('baseline') is not None,
            "improved": models.get('improved') is not None,
            "clustering": models.get('clustering') is not None
        },
        "data": {
            "loaded": data is not None,
            "size": len(data) if data is not None else 0
        }
    }
    return status


@app.get("/stats")
async def get_statistics():
    """Статистика данных"""
    if data is None:
        raise HTTPException(status_code=404, detail="Данные не загружены")

    stats = {
        "total_records": len(data),
        "price_statistics": {
            "mean": float(data['price_per_m2'].mean()),
            "median": float(data['price_per_m2'].median()),
            "min": float(data['price_per_m2'].min()),
            "max": float(data['price_per_m2'].max()),
            "std": float(data['price_per_m2'].std())
        },
        "area_statistics": {
            "mean": float(data['area'].mean()),
            "min": float(data['area'].min()),
            "max": float(data['area'].max())
        },
        "clusters": data['cluster'].value_counts().to_dict() if 'cluster' in data.columns else {},
        "rooms_distribution": data['rooms'].value_counts().to_dict() if 'rooms' in data.columns else {},
        "metro_statistics": {
            "mean": float(data['metro_distance_km'].mean()),
            "min": float(data['metro_distance_km'].min()),
            "max": float(data['metro_distance_km'].max())
        } if 'metro_distance_km' in data.columns else {}
    }

    return stats


@app.get("/metrics")
async def get_model_metrics():
    """Метрики моделей"""
    if not models:
        raise HTTPException(status_code=404, detail="Модели не обучены")

    metrics = []

    for name, model_info in models.items():
        if name in ['baseline', 'improved']:
            metrics.append(ModelMetrics(
                model_name=model_info['type'],
                rmse=model_info['metrics']['rmse'],
                r2=model_info['metrics']['r2'],
                mae=model_info['metrics']['mae'],
                silhouette_score=models['clustering']['silhouette_score'] if models.get('clustering') else 0
            ))

    return metrics


@app.get("/features")
async def get_feature_importance():
    """Важность признаков"""
    if not models or 'baseline' not in models:
        raise HTTPException(status_code=404, detail="Модели не обучены")

    feature_importance = models['baseline'].get('feature_importance', {})

    # Сортировка по важности
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

    return {
        "features": [
            {"feature": feat, "importance": float(imp)}
            for feat, imp in sorted_features
        ],
        "total_features": len(feature_importance)
    }


@app.get("/clusters", response_model=List[ClusterInfo])
async def get_clusters_info():
    """Информация о кластерах"""
    if data is None or 'cluster' not in data.columns:
        raise HTTPException(status_code=404, detail="Кластеры не найдены")

    clusters_info = []

    for cluster_id in sorted(data['cluster'].unique()):
        cluster_data = data[data['cluster'] == cluster_id]

        # Описание кластера
        if cluster_id == 0:
            description = "Эконом-класс: бюджетные варианты, часто на окраинах"
        elif cluster_id == 1:
            description = "Комфорт-класс: баланс цены и качества, хорошая транспортная доступность"
        elif cluster_id == 2:
            description = "Бизнес-класс: премиальное жилье в хороших локациях"
        else:
            description = "Премиум-класс: элитное жилье с дополнительными опциями"

        clusters_info.append(ClusterInfo(
            cluster_id=int(cluster_id),
            name=cluster_names[min(cluster_id, len(cluster_names) - 1)],
            size=int(len(cluster_data)),
            avg_price=float(cluster_data['price_per_m2'].mean()),
            avg_area=float(cluster_data['area'].mean()),
            avg_metro_distance=float(
                cluster_data['metro_distance_km'].mean()) if 'metro_distance_km' in cluster_data.columns else 0,
            description=description
        ))

    return clusters_info


@app.post("/predict", response_model=PredictionResponse)
async def predict(
        flat: FlatFeatures,
        model_type: str = Query("current", description="Тип модели: baseline, improved, current")
):
    """
    Прогнозирование цены за м² для квартиры

    Принимает характеристики квартиры и возвращает:
    - Предсказанную цену за м² и общую стоимость
    - Принадлежность к кластеру (сегменту рынка)
    - Доверительную оценку
    - Рекомендации

    Пример запроса:
    ```json
    {
        "area": 65.5,
        "rooms": 2,
        "metro_distance_km": 5.2,
        "floor": 7,
        "total_floors": 16,
        "has_parking": true,
        "has_finish": "чистовая",
        "developer_class": "комфорт",
        "district": "САО"
    }
    ```
    """
    try:
        if not models:
            raise HTTPException(status_code=503, detail="Модели не обучены")

        result = predict_price(flat, model_type)
        return PredictionResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")


# ================ ЗАПУСК СЕРВЕРА ================
if __name__ == "__main__":
    import uvicorn

    # Создаем папки если их нет
    os.makedirs("data/samolet", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("=" * 60)
    print("🏢 ЗАПУСК ПРОЕКТА 'САМОЛЁТ' - ML API")
    print("=" * 60)
    print("📂 Путь к данным: data/samolet/latest_data.csv")
    print("📂 Путь к моделям: models/samolet_models.joblib")
    print("🌐 API будет доступно по адресу: http://localhost:8000")
    print("📚 Документация: http://localhost:8000/docs")
    print("=" * 60)

    # Вариант 1: Без reload (простой запуск)
    uvicorn.run(
        "fastapi_app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

    # Вариант 2: С reload --> автоматическое обновление)
    # uvicorn.run(
    #     app,  # Передаем объект
    #     host="0.0.0.0",
    #     port=8000,
    #     reload=False,  # Должно быть False при передаче объекта
    #     log_level="info"
    # )