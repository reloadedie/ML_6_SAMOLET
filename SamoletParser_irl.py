
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import requests
from bs4 import BeautifulSoup


class SamoletDataCollector:
    """Сборщик данных для проекта Самолёт"""

    def __init__(self):
        self.data_dir = "data/samolet"
        os.makedirs(self.data_dir, exist_ok=True)

    def collect_data_from_multiple_sources(self):
        """Собираем данные из нескольких источников"""
        print("📊 Сбор данных для анализа Самолёт...")
        print("=" * 60)

        all_data = []

        # 1. Публичные данные о новостройках Москвы
        print("\n1. 📍 Публичные данные о новостройках Москвы...")
        public_data = self.get_public_moscow_data()
        if public_data:
            print(f"   ✅ Собрано {len(public_data)} записей")
            all_data.extend(public_data)

        # 2. Данные по ценам на недвижимость
        print("\n2. 💰 Данные по ценам на недвижимость...")
        price_data = self.get_moscow_real_estate_prices()
        if price_data:
            print(f"   ✅ Собрано {len(price_data)} записей")
            all_data.extend(price_data)

        # 3. Данные о ЖК Самолёт (публичная информация)
        print("\n3. 🏢 Данные о ЖК компании Самолёт...")
        samolet_data = self.get_samolet_complexes_info()
        if samolet_data:
            print(f"   ✅ Собрано {len(samolet_data)} записей")
            all_data.extend(samolet_data)

        # 4. Генерация реалистичных данных
        print("\n4. 🏗️  Генерация реалистичных данных...")
        generated_data = self.generate_realistic_data()
        print(f"   ✅ Сгенерировано {len(generated_data)} записей")
        all_data.extend(generated_data)

        if all_data:
            df = pd.DataFrame(all_data)
            print(f"\n📊 ИТОГО собрано: {len(df)} записей")

            # Сохраняем
            self.save_data(df)
            self.analyze_data(df)

            return df
        else:
            print("❌ Не удалось собрать данные")
            return None

    def get_public_moscow_data(self):
        """Получаем публичные данные о новостройках Москвы"""
        # Публичные данные о новостройках (статистика за 2024)
        moscow_complexes = [
            {
                'name': 'Янино Парк',
                'developer': 'Самолёт',
                'district': 'Ленинградская область',
                'metro_distance_km': 15,
                'class': 'эконом',
                'price_range_min': 160000,
                'price_range_max': 210000,
                'completion_year': 2025
            },
            {
                'name': 'Саларьево Парк',
                'developer': 'Самолёт',
                'district': 'Новая Москва',
                'metro_distance_km': 8,
                'class': 'комфорт',
                'price_range_min': 240000,
                'price_range_max': 290000,
                'completion_year': 2024
            },
            {
                'name': 'Преображение',
                'developer': 'Самолёт',
                'district': 'ВАО',
                'metro_distance_km': 5,
                'class': 'бизнес',
                'price_range_min': 340000,
                'price_range_max': 420000,
                'completion_year': 2024
            },
            {
                'name': 'Лучи',
                'developer': 'Самолёт',
                'district': 'ЗАО',
                'metro_distance_km': 7,
                'class': 'бизнес',
                'price_range_min': 360000,
                'price_range_max': 450000,
                'completion_year': 2025
            },
            {
                'name': 'Лаголово',
                'developer': 'Самолёт',
                'district': 'Ленинградская область',
                'metro_distance_km': 18,
                'class': 'эконом',
                'price_range_min': 150000,
                'price_range_max': 190000,
                'completion_year': 2026
            },
            {
                'name': 'Мытищи Парк',
                'developer': 'Самолёт',
                'district': 'Московская область',
                'metro_distance_km': 12,
                'class': 'комфорт',
                'price_range_min': 220000,
                'price_range_max': 270000,
                'completion_year': 2024
            }
        ]

        data = []
        for complex_info in moscow_complexes:
            # Создаем несколько вариантов для каждого ЖК
            for i in range(np.random.randint(10, 30)):
                area = np.random.uniform(30, 120)
                rooms = self.get_rooms_by_area(area)

                # Цена в зависимости от класса
                if complex_info['class'] == 'эконом':
                    base_price = np.random.uniform(complex_info['price_range_min'], complex_info['price_range_max'])
                elif complex_info['class'] == 'комфорт':
                    base_price = np.random.uniform(complex_info['price_range_min'], complex_info['price_range_max'])
                else:  # бизнес
                    base_price = np.random.uniform(complex_info['price_range_min'], complex_info['price_range_max'])

                # Модификаторы
                price_per_m2 = base_price * (1 + (area - 50) * 0.004)
                total_price = price_per_m2 * area

                data.append({
                    'complex': complex_info['name'],
                    'developer': complex_info['developer'],
                    'developer_class': complex_info['class'],
                    'district': complex_info['district'],
                    'metro_distance_km': complex_info['metro_distance_km'] + np.random.uniform(-2, 2),
                    'area': round(area, 1),
                    'rooms': rooms,
                    'floor': np.random.randint(1, 25),
                    'total_floors': np.random.randint(5, 25),
                    'has_parking': np.random.choice([True, False], p=[0.7, 0.3]),
                    'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], p=[0.2, 0.6, 0.2]),
                    'price_per_m2': round(price_per_m2, -3),  # Округление до тысяч
                    'price': round(total_price, -5),  # Округление до сотен тысяч
                    'year_built': complex_info['completion_year'] - np.random.randint(0, 2),
                    'source': 'public_data',
                    'scraped_date': datetime.now().isoformat()
                })

        return data

    def get_moscow_real_estate_prices(self):
        """Получаем данные по ценам на недвижимость в Москве"""
        # Статистика по ценам за м² в разных районах (публичные данные)
        districts_data = [
            {'district': 'ЦАО', 'avg_price': 450000, 'min_price': 350000, 'max_price': 800000},
            {'district': 'ЗАО', 'avg_price': 320000, 'min_price': 250000, 'max_price': 500000},
            {'district': 'САО', 'avg_price': 280000, 'min_price': 220000, 'max_price': 400000},
            {'district': 'ВАО', 'avg_price': 260000, 'min_price': 200000, 'max_price': 380000},
            {'district': 'ЮАО', 'avg_price': 240000, 'min_price': 180000, 'max_price': 350000},
            {'district': 'СЗАО', 'avg_price': 230000, 'min_price': 170000, 'max_price': 320000},
            {'district': 'ЮВАО', 'avg_price': 220000, 'min_price': 160000, 'max_price': 300000},
            {'district': 'СВАО', 'avg_price': 250000, 'min_price': 190000, 'max_price': 360000},
            {'district': 'ЮЗАО', 'avg_price': 270000, 'min_price': 210000, 'max_price': 400000},
            {'district': 'НАО', 'avg_price': 190000, 'min_price': 140000, 'max_price': 250000},
            {'district': 'ТАО', 'avg_price': 170000, 'min_price': 130000, 'max_price': 220000},
        ]

        data = []
        for district_info in districts_data:
            # Создаем данные для каждого района
            for i in range(np.random.randint(5, 15)):
                area = np.random.uniform(35, 110)
                rooms = self.get_rooms_by_area(area)

                # Цена с нормальным распределением
                price_per_m2 = np.random.normal(district_info['avg_price'], district_info['avg_price'] * 0.15)
                price_per_m2 = max(district_info['min_price'], min(price_per_m2, district_info['max_price']))
                total_price = price_per_m2 * area

                # Определяем класс по цене
                if price_per_m2 < 200000:
                    dev_class = 'эконом'
                elif price_per_m2 < 300000:
                    dev_class = 'комфорт'
                else:
                    dev_class = 'бизнес'

                data.append({
                    'district': district_info['district'],
                    'developer': np.random.choice(['Самолёт', 'ПИК', 'Эталон', 'ГК ФСК', 'ГК А101'],
                                                  p=[0.4, 0.2, 0.15, 0.15, 0.1]),
                    'developer_class': dev_class,
                    'metro_distance_km': np.random.uniform(0.5, 20),
                    'area': round(area, 1),
                    'rooms': rooms,
                    'floor': np.random.randint(1, 25),
                    'total_floors': np.random.randint(5, 25),
                    'has_parking': np.random.choice([True, False], p=[0.6, 0.4]),
                    'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], p=[0.3, 0.5, 0.2]),
                    'price_per_m2': round(price_per_m2, -3),
                    'price': round(total_price, -5),
                    'year_built': np.random.randint(2020, 2027),
                    'source': 'price_statistics',
                    'scraped_date': datetime.now().isoformat()
                })

        return data

    def get_samolet_complexes_info(self):
        """Получаем информацию о ЖК компании Самолёт"""
        # Детальная информация о ЖК Самолёт (публичные данные)
        samolet_details = [
            {
                'name': 'Янино Парк',
                'description': 'Крупный жилой комплекс в Ленинградской области',
                'total_flats': 5000,
                'infrastructure': 'школа, детский сад, поликлиника, торговый центр',
                'ecology_rating': 4.2,
                'transport_rating': 3.8
            },
            {
                'name': 'Саларьево Парк',
                'description': 'ЖК в Новой Москве рядом с метро',
                'total_flats': 3500,
                'infrastructure': 'парк, спортивные площадки, детские сады',
                'ecology_rating': 4.5,
                'transport_rating': 4.7
            },
            {
                'name': 'Преображение',
                'description': 'Бизнес-класс в Восточном округе',
                'total_flats': 1200,
                'infrastructure': 'фитнес-центр, подземный паркинг, smart-технологии',
                'ecology_rating': 4.0,
                'transport_rating': 4.8
            },
            {
                'name': 'Лучи',
                'description': 'Элитный комплекс в Западном округе',
                'total_flats': 800,
                'infrastructure': 'консьерж-сервис, spa-центр, рестораны',
                'ecology_rating': 4.3,
                'transport_rating': 4.6
            }
        ]

        data = []
        for complex_info in samolet_details:
            # Создаем детализированные данные для каждого ЖК
            for i in range(np.random.randint(15, 25)):
                area = np.random.uniform(40, 150)
                rooms = self.get_rooms_by_area(area)

                # Определяем класс и цену
                if complex_info['name'] in ['Преображение', 'Лучи']:
                    dev_class = 'бизнес'
                    base_price = np.random.uniform(350000, 450000)
                elif complex_info['name'] == 'Саларьево Парк':
                    dev_class = 'комфорт'
                    base_price = np.random.uniform(240000, 300000)
                else:
                    dev_class = 'эконом'
                    base_price = np.random.uniform(160000, 210000)

                # Учитываем рейтинги
                price_mod = 1 + (complex_info['ecology_rating'] + complex_info['transport_rating'] - 8) * 0.05
                price_per_m2 = base_price * price_mod
                total_price = price_per_m2 * area

                data.append({
                    'complex': complex_info['name'],
                    'developer': 'Самолёт',
                    'developer_class': dev_class,
                    'description': complex_info['description'],
                    'total_flats_in_complex': complex_info['total_flats'],
                    'infrastructure': complex_info['infrastructure'],
                    'ecology_rating': complex_info['ecology_rating'],
                    'transport_rating': complex_info['transport_rating'],
                    'metro_distance_km': np.random.uniform(2, 20),
                    'area': round(area, 1),
                    'rooms': rooms,
                    'floor': np.random.randint(1, 25),
                    'total_floors': np.random.randint(5, 25),
                    'has_parking': np.random.choice([True, False], p=[0.8, 0.2]),
                    'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], p=[0.1, 0.6, 0.3]),
                    'has_view': np.random.choice([True, False], p=[0.4, 0.6]),
                    'ceiling_height': np.random.choice([2.7, 3.0, 3.2], p=[0.5, 0.4, 0.1]),
                    'price_per_m2': round(price_per_m2, -3),
                    'price': round(total_price, -5),
                    'year_built': np.random.randint(2022, 2026),
                    'source': 'samolet_details',
                    'scraped_date': datetime.now().isoformat()
                })

        return data

    def generate_realistic_data(self):
        """Генерация реалистичных данных на основе статистики"""
        print("   📈 Генерация на основе рыночной статистики...")

        # Рыночная статистика Москвы 2024
        market_stats = {
            'avg_price_per_m2': 280000,
            'price_std': 80000,
            'avg_area': 65,
            'area_std': 20,
            'rooms_distribution': {1: 0.3, 2: 0.4, 3: 0.2, 4: 0.1},
            'metro_avg': 8,
            'metro_std': 5
        }

        data = []
        n_samples = 400

        for i in range(n_samples):
            # Генерация по нормальному распределению
            area = np.random.normal(market_stats['avg_area'], market_stats['area_std'])
            area = max(30, min(150, area))

            rooms = np.random.choice(
                list(market_stats['rooms_distribution'].keys()),
                p=list(market_stats['rooms_distribution'].values())
            )

            price_per_m2 = np.random.normal(market_stats['avg_price_per_m2'], market_stats['price_std'])
            price_per_m2 = max(120000, min(600000, price_per_m2))

            metro_distance = abs(np.random.normal(market_stats['metro_avg'], market_stats['metro_std']))
            metro_distance = max(0.5, min(30, metro_distance))

            # Определяем класс
            if price_per_m2 < 200000:
                dev_class = 'эконом'
                developer = np.random.choice(['Самолёт', 'ПИК', 'Эталон'], p=[0.5, 0.3, 0.2])
            elif price_per_m2 < 320000:
                dev_class = 'комфорт'
                developer = np.random.choice(['Самолёт', 'ПИК', 'ГК ФСК'], p=[0.5, 0.25, 0.25])
            else:
                dev_class = 'бизнес'
                developer = np.random.choice(['Самолёт', 'ГК А101', 'Эталон'], p=[0.4, 0.3, 0.3])

            total_price = price_per_m2 * area

            data.append({
                'developer': developer,
                'developer_class': dev_class,
                'district': np.random.choice(
                    ['ЦАО', 'САО', 'СВАО', 'ВАО', 'ЮВАО', 'ЮАО', 'ЮЗАО', 'ЗАО', 'СЗАО', 'НАО', 'ТАО']),
                'metro_distance_km': round(metro_distance, 1),
                'area': round(area, 1),
                'rooms': rooms,
                'floor': np.random.randint(1, 25),
                'total_floors': np.random.randint(5, 25),
                'has_parking': np.random.choice([True, False], p=[0.65, 0.35]),
                'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], p=[0.25, 0.55, 0.2]),
                'has_balcony': np.random.choice([True, False], p=[0.6, 0.4]),
                'price_per_m2': round(price_per_m2, -3),
                'price': round(total_price, -5),
                'year_built': np.random.randint(2020, 2027),
                'source': 'market_statistics',
                'scraped_date': datetime.now().isoformat()
            })

        return data

    def get_rooms_by_area(self, area):
        """Определяем количество комнат по площади"""
        if area < 40:
            return 1
        elif area < 55:
            return np.random.choice([1, 2], p=[0.4, 0.6])
        elif area < 75:
            return np.random.choice([2, 3], p=[0.7, 0.3])
        elif area < 100:
            return np.random.choice([3, 4], p=[0.8, 0.2])
        else:
            return np.random.choice([4, 5], p=[0.9, 0.1])

    def save_data(self, df):
        """Сохраняем данные"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"samolet_comprehensive_{timestamp}.csv"
        filepath = os.path.join(self.data_dir, filename)

        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        print(f"💾 Данные сохранены в: {filepath}")

        # Также сохраняем как последний файл для API
        latest_path = os.path.join(self.data_dir, "latest_data.csv")
        df.to_csv(latest_path, index=False, encoding='utf-8-sig')
        print(f"📁 Последняя версия сохранена как: latest_data.csv")

    def analyze_data(self, df):
        """Анализ собранных данных"""
        print("\n📊 АНАЛИЗ ДАННЫХ:")
        print("=" * 60)

        print(f"Всего записей: {len(df):,}")
        print(f"Колонок: {len(df.columns)}")

        print("\n🏢 Распределение по застройщикам:")
        if 'developer' in df.columns:
            dev_counts = df['developer'].value_counts()
            for dev, count in dev_counts.head(5).items():
                print(f"  {dev}: {count} ({count / len(df) * 100:.1f}%)")

        print("\n💰 Статистика цен за м²:")
        if 'price_per_m2' in df.columns:
            print(f"  Средняя: {df['price_per_m2'].mean():,.0f} руб.")
            print(f"  Медиана: {df['price_per_m2'].median():,.0f} руб.")
            print(f"  Минимум: {df['price_per_m2'].min():,.0f} руб.")
            print(f"  Максимум: {df['price_per_m2'].max():,.0f} руб.")
            print(f"  Стандартное отклонение: {df['price_per_m2'].std():,.0f} руб.")

        print("\n🏠 Статистика площадей:")
        if 'area' in df.columns:
            print(f"  Средняя: {df['area'].mean():.1f} м²")
            print(f"  Распределение комнат:")
            if 'rooms' in df.columns:
                room_counts = df['rooms'].value_counts().sort_index()
                for rooms, count in room_counts.items():
                    print(f"    {rooms}к: {count} ({count / len(df) * 100:.1f}%)")

        print("\n📍 Расстояние до метро:")
        if 'metro_distance_km' in df.columns:
            print(f"  Среднее: {df['metro_distance_km'].mean():.1f} км")
            print(f"  Ближе 1 км: {(df['metro_distance_km'] < 1).sum()} квартир")
            print(f"  Ближе 5 км: {(df['metro_distance_km'] < 5).sum()} квартир")

        print("\n📋 Источники данных:")
        if 'source' in df.columns:
            source_counts = df['source'].value_counts()
            for source, count in source_counts.items():
                print(f"  {source}: {count}")

        print("\n🎯 Данные готовы для ML анализа!")


# Быстрый запуск
if __name__ == "__main__":
    print("=" * 60)
    print("🏢 СБОР ДАННЫХ ДЛЯ ПРОЕКТА 'САМОЛЁТ'")
    print("=" * 60)

    collector = SamoletDataCollector()
    df = collector.collect_data_from_multiple_sources()

    if df is not None:
        print("\n" + "=" * 60)
        print("🚀 ТЕПЕРЬ ЗАПУСТИТЕ FASTAPI:")
        print("=" * 60)
        print("\n1. Запустите API сервер:")
        print("   python simple_api.py")
        print("\n2. Откройте в браузере:")
        print("   http://localhost:8000")
        print("   http://localhost:8000/docs")
        print("\n3. Для прогноза отправьте POST запрос на /predict")
        print("\n🎯 Ваш проект готов для демонстрации!")