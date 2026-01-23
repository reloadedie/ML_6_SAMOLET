
import os
import pandas as pd
import numpy as np


def check_project_structure():
    """Проверяем структуру проекта и данные"""
    print("🔍 ПРОВЕРКА СТРУКТУРЫ ПРОЕКТА")
    print("=" * 60)

    # Проверяем папки
    folders = ['data/samolet', 'models']
    for folder in folders:
        if os.path.exists(folder):
            print(f"✅ Папка существует: {folder}")
            files = os.listdir(folder)
            if files:
                print(f"   Файлы: {', '.join(files[:5])}{'...' if len(files) > 5 else ''}")
            else:
                print(f"   ⚠️  Папка пуста")
        else:
            print(f"❌ Папка отсутствует: {folder}")

    print("\n📊 ПРОВЕРКА ДАННЫХ:")
    print("-" * 60)

    # Проверяем данные
    data_path = "data/samolet/latest_data.csv"
    if os.path.exists(data_path):
        try:
            df = pd.read_csv(data_path, encoding='utf-8-sig')
            print(f"✅ Файл данных найден: {data_path}")
            print(f"   Записей: {len(df):,}")
            print(f"   Колонок: {len(df.columns)}")

            # Показываем первые 5 колонок
            print(f"   Колонки: {', '.join(df.columns.tolist()[:5])}{'...' if len(df.columns) > 5 else ''}")

            # Проверяем необходимые колонки
            required_cols = ['area', 'rooms', 'metro_distance_km', 'price_per_m2']
            missing = [col for col in required_cols if col not in df.columns]

            if missing:
                print(f"   ⚠️  Отсутствуют колонки: {missing}")
            else:
                print(f"   ✅ Все необходимые колонки присутствуют")

                # Статистика
                print(f"\n   📈 СТАТИСТИКА ДАННЫХ:")
                print(f"   - Цена за м²: {df['price_per_m2'].mean():,.0f} ± {df['price_per_m2'].std():,.0f} руб.")
                print(f"   - Площадь: {df['area'].mean():.1f} ± {df['area'].std():.1f} м²")
                print(f"   - Комнат: {df['rooms'].mean():.1f} в среднем")
                print(f"   - До метро: {df['metro_distance_km'].mean():.1f} ± {df['metro_distance_km'].std():.1f} км")

        except Exception as e:
            print(f"❌ Ошибка чтения файла: {e}")
    else:
        print(f"❌ Файл данных не найден: {data_path}")
        print("   Запустите сбор данных: python SamoletParser_irl.py")

    print("\n🤖 ПРОВЕРКА МОДЕЛЕЙ:")
    print("-" * 60)

    # Проверяем модели
    model_path = "models/samolet_models.joblib"
    if os.path.exists(model_path):
        print(f"✅ Модели найдены: {model_path}")
        print("   Модели будут загружены при запуске API")
    else:
        print(f"⚠️  Модели не найдены: {model_path}")
        print("   Модели будут обучены при запуске API")

    print("\n🚀 РЕКОМЕНДАЦИИ ПО ЗАПУСКУ:")
    print("-" * 60)

    if os.path.exists(data_path):
        print("1. ✅ Данные уже собраны")
        print("2. ▶️  Запустите API: python fastapi_app.py")
    else:
        print("1. 📥 Соберите данные: python SamoletParser_irl.py")
        print("2. ▶️  Запустите API: python fastapi_app.py")

    print("3. 🌐 Откройте: http://localhost:8000/docs")
    print("4. 🧪 Протестируйте: python test_api.py")

    print("\n" + "=" * 60)
    print("🎯 ПРОВЕРКА ЗАВЕРШЕНА!")
    print("=" * 60)


if __name__ == "__main__":
    check_project_structure()