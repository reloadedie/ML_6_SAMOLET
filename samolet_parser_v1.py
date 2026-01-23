
import pandas as pd
import numpy as np
import os
from datetime import datetime

print("🚀 Создание тестовых данных для Самолёта...")

os.makedirs("data/samolet", exist_ok=True)

np.random.seed(42)
n_samples = 500

data = []
for i in range(n_samples):

    dev_class = np.random.choice(['эконом', 'комфорт', 'бизнес'], # класс недвижимости
                                 p=[0.4, 0.4, 0.2])

    if dev_class == 'эконом':
        metro_avg = np.random.uniform(10, 20)
        price_base = np.random.uniform(150000, 220000)
        area_range = (30, 70)
    elif dev_class == 'комфорт':
        metro_avg = np.random.uniform(5, 12)
        price_base = np.random.uniform(230000, 320000)
        area_range = (40, 90)
    else:  # бизнес
        metro_avg = np.random.uniform(2, 8)
        price_base = np.random.uniform(350000, 500000)
        area_range = (55, 150)

    area = round(np.random.uniform(*area_range), 1)
    rooms = np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1])
    floor = np.random.randint(1, 25)
    total_floors = np.random.randint(5, 25)
    metro_distance = round(np.random.uniform(0.8, 1.2) * metro_avg, 1)
    has_parking = np.random.choice([True, False], p=[0.7, 0.3])
    has_finish = np.random.choice(['черновая', 'чистовая', 'под ключ'], p=[0.1, 0.6, 0.3])

    base_price = price_base
    modifiers = {
        'area': 1 + (area - 50) * 0.004,
        'floor': 1 + (floor / total_floors) * 0.25,
        'rooms': 1 + (rooms - 1) * 0.08,
        'metro': 1 - (metro_distance / 30) * 0.2,
        'parking': 1.1 if has_parking else 1.0,
        'finish': {'черновая': 1.0, 'чистовая': 1.07, 'под ключ': 1.15}[has_finish],
        'random': np.random.uniform(0.95, 1.05)
    }

    price_per_m2 = base_price
    for mod in modifiers.values():
        price_per_m2 *= mod

    price_per_m2 = round(price_per_m2 / 1000) * 1000
    total_price = round(price_per_m2 * area / 100000) * 100000

    data.append({
        'id': i + 1,
        'developer_class': dev_class,
        'area': area,
        'rooms': rooms,
        'metro_distance_km': metro_distance,
        'floor': floor,
        'total_floors': total_floors,
        'has_parking': has_parking,
        'has_finish': has_finish,
        'price': int(total_price),
        'price_per_m2': int(price_per_m2),
        'timestamp': datetime.now().isoformat()
    })

# Создаем DataFrame
df = pd.DataFrame(data)

# Сохраняем
filename = f"data/samolet/flats_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
df.to_csv(filename, index=False, encoding='utf-8-sig')

print(f"\n✅ Создано {len(df)} записей")
print(f"💾 Сохранено в: {filename}")
print(f"💰 Цена за м²: от {df['price_per_m2'].min():,.0f} до {df['price_per_m2'].max():,.0f} руб.")
print(f"📊 Распределение по классам:")
print(df['developer_class'].value_counts())
print("\n📝 Первые 3 записи:")
print(df.head(3).to_string(index=False))

print("\n🎯 Данные готовы для ML!")