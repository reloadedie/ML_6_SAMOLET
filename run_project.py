#!/usr/bin/env python3
"""
Запуск проекта Самолёт
Порядок выполнения:
1. Сбор данных (если нужно)
2. Запуск FastAPI сервера
"""

import subprocess
import sys
import os
import time


def main():
    print("=" * 60)
    print("🏢 ЗАПУСК ПРОЕКТА 'САМОЛЁТ' - ML АНАЛИЗ")
    print("=" * 60)

    # Создаем папки если их нет
    os.makedirs("data/samolet", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Проверяем данные
    data_path = "data/samolet/latest_data.csv"

    if not os.path.exists(data_path):
        print("\n1. 📊 ДАННЫЕ НЕ НАЙДЕНЫ - ЗАПУСК СБОРА...")
        print("-" * 60)
        try:
            # Запускаем сбор данных
            print("Запуск SamoletParser_irl.py...")
            from SamoletParser_irl import SamoletDataCollector
            collector = SamoletDataCollector()
            data = collector.collect_data_from_multiple_sources()

            if data is not None:
                print("✅ Данные успешно собраны и сохранены")
            else:
                print("⚠️  Не удалось собрать данные, будут использованы тестовые")
        except Exception as e:
            print(f"❌ Ошибка сбора данных: {e}")
            print("⚠️  Будут использованы тестовые данные при запуске API")
    else:
        print("\n1. ✅ ДАННЫЕ УЖЕ СОБРАНЫ")
        print("-" * 60)
        print("Файл данных найден: data/samolet/latest_data.csv")

    # Запуск FastAPI
    print("\n2. 🚀 ЗАПУСК FASTAPI СЕРВЕРА...")
    print("-" * 60)
    print("Сервер будет запущен на http://localhost:8000")
    print("Документация: http://localhost:8000/docs")
    print("Нажмите Ctrl+C для остановки")
    print("=" * 60)
    print("\n🔄 ЗАПУСКАЮ СЕРВЕР...\n")

    # Небольшая задержка для чтения сообщений
    time.sleep(2)

    # Запуск uvicorn
    subprocess.run([sys.executable, "-m", "uvicorn", "fastapi_app:app",
                    "--host", "0.0.0.0", "--port", "8000", "--reload"])


if __name__ == "__main__":
    main()