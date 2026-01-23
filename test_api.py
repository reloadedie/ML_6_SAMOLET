
import requests
import json
import time

# Базовый URL API
BASE_URL = "http://localhost:8000"


def wait_for_server(max_attempts=10, delay=2):
    """Ожидание запуска сервера"""
    print("⏳ Ожидание запуска сервера...")
    for attempt in range(max_attempts):
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                print("✅ Сервер запущен и готов!")
                return True
        except requests.exceptions.ConnectionError:
            print(f"   Попытка {attempt + 1}/{max_attempts}...")
            time.sleep(delay)

    print("❌ Сервер не запущен за отведенное время")
    return False


def test_api():
    """Тестирование всех endpoints API"""

    print("🧪 ТЕСТИРОВАНИЕ API САМОЛЁТ")
    print("=" * 60)

    # Ожидаем сервер
    if not wait_for_server():
        return

    # 1. Проверка доступности
    print("\n1. 🔍 ПРОВЕРКА ДОСТУПНОСТИ...")
    try:
        response = requests.get(f"{BASE_URL}/", timeout=10)
        print(f"   Статус: {response.status_code}")
        data = response.json()
        print(f"   Проект: {data['project']}")
        print(f"   Версия: {data['version']}")
        print(f"   Модели загружены: {data['models_loaded']}")
        print(f"   Размер данных: {data['data_size']:,} записей")
    except Exception as e:
        print(f"   ❌ Ошибка: {e}")
        return

    # 2. Проверка health
    print("\n2. 🩺 ПРОВЕРКА HEALTH...")
    response = requests.get(f"{BASE_URL}/health", timeout=10)
    health_data = response.json()
    print(f"   Статус: {health_data['status']}")
    print(f"   Время: {health_data['timestamp']}")
    print(f"   Модели: baseline={health_data['models']['baseline']}, "
          f"improved={health_data['models']['improved']}, "
          f"clustering={health_data['models']['clustering']}")

    # 3. Получение статистики
    print("\n3. 📊 ПОЛУЧЕНИЕ СТАТИСТИКИ...")
    response = requests.get(f"{BASE_URL}/stats", timeout=10)
    if response.status_code == 200:
        stats = response.json()
        print(f"   Всего записей: {stats['total_records']:,}")
        print(f"   Средняя цена: {stats['price_statistics']['mean']:,.0f} руб/м²")
        print(f"   Диапазон: {stats['price_statistics']['min']:,.0f} - {stats['price_statistics']['max']:,.0f} руб/м²")
        print(f"   Кластеры: {stats['clusters']}")
    else:
        print(f"   ❌ Ошибка: {response.status_code}")

    # 4. Получение метрик моделей
    print("\n4. 📈 ПОЛУЧЕНИЕ МЕТРИК МОДЕЛЕЙ...")
    response = requests.get(f"{BASE_URL}/metrics", timeout=10)
    if response.status_code == 200:
        metrics = response.json()
        for metric in metrics:
            print(f"   Модель: {metric['model_name']}")
            print(f"     RMSE: {metric['rmse']:.0f} руб.")
            print(f"     R²:   {metric['r2']:.3f}")
            print(f"     MAE:  {metric['mae']:.0f} руб.")
            print(f"     Silhouette: {metric['silhouette_score']:.3f}")
    else:
        print(f"   ❌ Ошибка: {response.status_code}")

    # 5. Получение информации о кластерах
    print("\n5. 🏘️  ПОЛУЧЕНИЕ ИНФОРМАЦИИ О КЛАСТЕРАХ...")
    response = requests.get(f"{BASE_URL}/clusters", timeout=10)
    if response.status_code == 200:
        clusters = response.json()
        print(f"   Найдено кластеров: {len(clusters)}")
        for cluster in clusters:
            print(f"   ├─ {cluster['name']} (ID: {cluster['cluster_id']})")
            print(f"   │  Размер: {cluster['size']} объектов")
            print(f"   │  Средняя цена: {cluster['avg_price']:,.0f} руб/м²")
            print(f"   │  Средняя площадь: {cluster['avg_area']:.1f} м²")
            print(f"   └─ {cluster['description']}")
    else:
        print(f"   ❌ Ошибка: {response.status_code}")

    # 6. Тестирование предсказания (несколько тестовых случаев)
    print("\n6. 🔮 ТЕСТИРОВАНИЕ ПРЕДСКАЗАНИЙ...")
    print("-" * 40)

    test_cases = [
        {
            "name": "Эконом-класс (1-комнатная)",
            "data": {
                "area": 35.5,
                "rooms": 1,
                "metro_distance_km": 12.5,
                "floor": 3,
                "total_floors": 9,
                "has_parking": False,
                "has_finish": "черновая",
                "developer_class": "эконом",
                "district": "НАО"
            }
        },
        {
            "name": "Комфорт-класс (2-комнатная)",
            "data": {
                "area": 65.5,
                "rooms": 2,
                "metro_distance_km": 5.2,
                "floor": 7,
                "total_floors": 16,
                "has_parking": True,
                "has_finish": "чистовая",
                "developer_class": "комфорт",
                "district": "САО"
            }
        },
        {
            "name": "Бизнес-класс (3-комнатная)",
            "data": {
                "area": 95.0,
                "rooms": 3,
                "metro_distance_km": 2.5,
                "floor": 12,
                "total_floors": 20,
                "has_parking": True,
                "has_finish": "под ключ",
                "developer_class": "бизнес",
                "district": "ЦАО"
            }
        }
    ]

    for test_case in test_cases:
        print(f"\n   📌 Тестовый случай: {test_case['name']}")
        print(f"   Данные: Площадь={test_case['data']['area']}м², "
              f"{test_case['data']['rooms']}к, "
              f"до метро={test_case['data']['metro_distance_km']}км")

        response = requests.post(
            f"{BASE_URL}/predict",
            json=test_case['data'],
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Результат:")
            print(f"   - Цена за м²: {result['predicted_price_per_m2']:,.0f} руб.")
            print(f"   - Общая стоимость: {result['predicted_total_price']:,.0f} руб.")
            print(f"   - Кластер: {result['cluster_name']}")
            print(f"   - Доверие: {result['confidence']:.2f}")
            print(f"   - Рекомендации: {len(result['recommendations'])} шт.")
        else:
            print(f"   ❌ Ошибка: {response.status_code}")
            print(f"   Сообщение: {response.text[:100]}...")

    print("\n" + "=" * 60)
    print("🎯 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")
    print("=" * 60)

    # 7. Ссылки для быстрого доступа
    print("\n🔗 ССЫЛКИ ДЛЯ БЫСТРОГО ДОСТУПА:")
    print(f"   📚 Документация: http://localhost:8000/docs")
    print(f"   🌐 Интерфейс API: http://localhost:8000")
    print(f"   📊 Статистика: http://localhost:8000/stats")
    print(f"   🏘️  Кластеры: http://localhost:8000/clusters")


if __name__ == "__main__":
    test_api()