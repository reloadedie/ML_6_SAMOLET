import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Tuple


class CorrelationAnalyzer:
    """Анализатор корреляционной матрицы для проекта Самолёт"""

    def __init__(self, data_path="data/samolet/latest_data.csv"):
        self.data_path = data_path
        self.data = None
        self.corr_matrix = None

    def load_and_prepare_data(self):
        """Загрузка и подготовка данных"""
        if os.path.exists(self.data_path):
            self.data = pd.read_csv(self.data_path, encoding='utf-8-sig')
            print(f"✅ Данные загружены: {len(self.data)} записей")

            # Выбираем только числовые колонки
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            self.data_numeric = self.data[numeric_cols]

            return True
        else:
            print(f"❌ Файл не найден: {self.data_path}")
            return False

    def create_correlation_matrix(self):
        """Создание и анализ корреляционной матрицы"""
        if self.data_numeric is None or len(self.data_numeric.columns) < 2:
            print("❌ Недостаточно числовых данных для анализа")
            return None

        # Создаем корреляционную матрицу
        self.corr_matrix = self.data_numeric.corr()

        print("\n📊 КОРРЕЛЯЦИОННАЯ МАТРИЦА СОЗДАНА")
        print("=" * 60)

        return self.corr_matrix

    def analyze_correlations(self, target_column='price_per_m2'):
        """Анализ корреляций с целевой переменной"""
        if self.corr_matrix is None or target_column not in self.corr_matrix.columns:
            print(f"❌ Целевая переменная '{target_column}' не найдена")
            return

        print(f"\n🎯 АНАЛИЗ КОРРЕЛЯЦИЙ С ЦЕЛЕВОЙ ПЕРЕМЕННОЙ: {target_column}")
        print("=" * 60)

        # Получаем корреляции с целевой переменной
        price_correlations = self.corr_matrix[target_column].sort_values(ascending=False)

        # Создаем красивую таблицу
        print(f"\n{'Признак':<25} {'Корреляция':<12} {'Сила связи':<20} {'Интерпретация':<30}")
        print("-" * 90)

        for feature, corr_value in price_correlations.items():
            if feature == target_column:
                continue  # Пропускаем корреляцию с самой собой

            # Определяем силу связи
            strength, direction = self._interpret_correlation(corr_value)

            # Интерпретация для бизнеса
            interpretation = self._get_business_interpretation(feature, corr_value)

            print(f"{feature:<25} {corr_value:>7.3f}     {strength:<20} {interpretation:<30}")

    def _interpret_correlation(self, value: float) -> Tuple[str, str]:
        """Интерпретация значения корреляции"""
        abs_value = abs(value)

        if abs_value >= 0.7:
            strength = "ОЧЕНЬ СИЛЬНАЯ"
        elif abs_value >= 0.5:
            strength = "СИЛЬНАЯ"
        elif abs_value >= 0.3:
            strength = "УМЕРЕННАЯ"
        elif abs_value >= 0.1:
            strength = "СЛАБАЯ"
        else:
            strength = "ОЧЕНЬ СЛАБАЯ"

        direction = "положительная" if value > 0 else "отрицательная"

        return f"{strength} {direction}", direction

    def _get_business_interpretation(self, feature: str, correlation: float) -> str:
        """Интерпретация корреляции для бизнеса"""
        interpretations = {
            'area': "Чем больше площадь → тем дороже квартира",
            'metro_distance_km': "Ближе к метро → значительно дороже",
            'rooms': "Больше комнат → дороже, но зависит от площади",
            'floor': "Этаж почти не влияет на стоимость",
            'total_floors': "Этажность дома слабо влияет",
            'floor_ratio': "Относительный этаж не важен",
            'has_parking_encoded': "Парковка слабо влияет на цену",
            'has_finish_encoded': "Тип отделки влияет умеренно",
            'developer_class_encoded': "Класс недвижимости важен",
            'district_encoded': "Район сильно влияет на цену"
        }

        # Общая интерпретация по силе корреляции
        abs_corr = abs(correlation)
        if abs_corr >= 0.7:
            general = "Ключевой фактор цены!"
        elif abs_corr >= 0.5:
            general = "Важный фактор"
        elif abs_corr >= 0.3:
            general = "Влияет на цену"
        elif abs_corr >= 0.1:
            general = "Слабо влияет"
        else:
            general = "Практически не влияет"

        return interpretations.get(feature, general)

    def find_multicollinearity(self, threshold=0.8):
        """Поиск мультиколлинеарности (сильно коррелирующих признаков)"""
        if self.corr_matrix is None:
            print("❌ Сначала создайте корреляционную матрицу")
            return

        print(f"\n⚠️  ПРОВЕРКА НА МУЛЬТИКОЛЛИНЕАРНОСТЬ (порог: {threshold})")
        print("=" * 60)

        high_corr_pairs = []

        # Ищем пары с высокой корреляцией
        for i in range(len(self.corr_matrix.columns)):
            for j in range(i + 1, len(self.corr_matrix.columns)):
                corr_value = self.corr_matrix.iloc[i, j]
                if abs(corr_value) > threshold:
                    feature1 = self.corr_matrix.columns[i]
                    feature2 = self.corr_matrix.columns[j]
                    high_corr_pairs.append((feature1, feature2, corr_value))

        if high_corr_pairs:
            print("Найдены сильно коррелирующие признаки (мультиколлинеарность):")
            print(f"{'Признак 1':<25} {'Признак 2':<25} {'Корреляция':<10}")
            print("-" * 65)

            for feat1, feat2, corr_val in high_corr_pairs:
                print(f"{feat1:<25} {feat2:<25} {corr_val:>9.3f}")

            print("\n⚠️  РЕКОМЕНДАЦИИ:")
            print("1. Удалите один из сильно коррелирующих признаков")
            print("2. Используйте PCA или feature selection")
            print("3. Оставьте тот признак, который легче интерпретировать")
        else:
            print("✅ Сильной мультиколлинеарности не обнаружено")

    def visualize_correlation_matrix(self, save_path="visualizations/correlation_analysis.png"):
        """Визуализация корреляционной матрицы"""
        if self.corr_matrix is None:
            print("❌ Сначала создайте корреляционную матрицу")
            return

        print("\n🎨 СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ")
        print("-" * 40)

        # Создаем папку если нет
        os.makedirs("visualizations", exist_ok=True)

        # Создаем фигуру с двумя subplots
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # 1. Heatmap корреляционной матрицы
        sns.heatmap(self.corr_matrix,
                    annot=True,
                    fmt=".2f",
                    cmap='coolwarm',
                    center=0,
                    square=True,
                    cbar_kws={"shrink": 0.8},
                    ax=axes[0])

        axes[0].set_title('📊 КОРРЕЛЯЦИОННАЯ МАТРИЦА (Heatmap)',
                          fontsize=14, fontweight='bold', pad=20)
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].tick_params(axis='y', rotation=0)

        # 2. Bar plot корреляций с целевой переменной
        if 'price_per_m2' in self.corr_matrix.columns:
            price_correlations = self.corr_matrix['price_per_m2'].drop('price_per_m2').sort_values()

            colors = []
            for val in price_correlations.values:
                if val > 0.5:
                    colors.append('darkgreen')
                elif val > 0.3:
                    colors.append('lightgreen')
                elif val > 0:
                    colors.append('lightblue')
                elif val > -0.3:
                    colors.append('lightcoral')
                elif val > -0.5:
                    colors.append('red')
                else:
                    colors.append('darkred')

            bars = axes[1].barh(range(len(price_correlations)),
                                price_correlations.values,
                                color=colors,
                                edgecolor='black')

            axes[1].set_yticks(range(len(price_correlations)))
            axes[1].set_yticklabels(price_correlations.index)
            axes[1].set_xlabel('Коэффициент корреляции')
            axes[1].set_title('📈 КОРРЕЛЯЦИЯ С ЦЕНОЙ ЗА М²',
                              fontsize=14, fontweight='bold', pad=20)

            # Добавляем значения на столбцы
            for i, (bar, value) in enumerate(zip(bars, price_correlations.values)):
                axes[1].text(value + (0.01 if value >= 0 else -0.05),
                             bar.get_y() + bar.get_height() / 2,
                             f'{value:.2f}',
                             va='center',
                             fontweight='bold',
                             color='black' if abs(value) < 0.5 else 'white')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Визуализации сохранены в: {save_path}")
        plt.show()

    def generate_correlation_report(self, output_path="visualizations/correlation_report.txt"):
        """Генерация текстового отчета по корреляциям"""
        if self.corr_matrix is None:
            print("❌ Сначала создайте корреляционную матрицу")
            return

        print("\n📄 СОЗДАНИЕ ОТЧЕТА")
        print("-" * 40)

        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("📊 ОТЧЕТ ПО КОРРЕЛЯЦИОННОМУ АНАЛИЗУ")
        report_lines.append("=" * 70)
        report_lines.append(f"Дата анализа: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
        report_lines.append(f"Количество признаков: {len(self.corr_matrix.columns)}")
        report_lines.append(f"Количество объектов: {len(self.data)}")
        report_lines.append("")

        # Анализ корреляций с ценой
        if 'price_per_m2' in self.corr_matrix.columns:
            price_correlations = self.corr_matrix['price_per_m2'].sort_values(ascending=False)

            report_lines.append("🎯 КОРРЕЛЯЦИЯ С ЦЕНОЙ ЗА М²:")
            report_lines.append("-" * 50)

            for feature, corr_value in price_correlations.items():
                if feature == 'price_per_m2':
                    continue

                abs_corr = abs(corr_value)
                if abs_corr >= 0.7:
                    importance = "ОЧЕНЬ ВАЖНЫЙ"
                elif abs_corr >= 0.5:
                    importance = "ВАЖНЫЙ"
                elif abs_corr >= 0.3:
                    importance = "СРЕДНЕЙ ВАЖНОСТИ"
                elif abs_corr >= 0.1:
                    importance = "МАЛОВАЖНЫЙ"
                else:
                    importance = "НЕВАЖНЫЙ"

                direction = "положительная" if corr_value > 0 else "отрицательная"

                report_lines.append(f"{feature:<25} {corr_value:>7.3f}  [{importance:<15}] {direction}")

        # Поиск мультиколлинеарности
        report_lines.append("")
        report_lines.append("⚠️  МУЛЬТИКОЛЛИНЕАРНОСТЬ (корреляция > 0.8):")
        report_lines.append("-" * 50)

        high_corr_count = 0
        for i in range(len(self.corr_matrix.columns)):
            for j in range(i + 1, len(self.corr_matrix.columns)):
                corr_value = self.corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.8:
                    high_corr_count += 1
                    feature1 = self.corr_matrix.columns[i]
                    feature2 = self.corr_matrix.columns[j]
                    report_lines.append(f"{feature1:<25} ↔ {feature2:<25} : {corr_value:.3f}")

        if high_corr_count == 0:
            report_lines.append("Сильной мультиколлинеарности не обнаружено ✓")

        # Рекомендации по признакам
        report_lines.append("")
        report_lines.append("💡 РЕКОМЕНДАЦИИ ДЛЯ МОДЕЛИ:")
        report_lines.append("-" * 50)

        if 'area' in self.corr_matrix.columns and 'rooms' in self.corr_matrix.columns:
            area_rooms_corr = self.corr_matrix.loc['area', 'rooms']
            if abs(area_rooms_corr) > 0.7:
                report_lines.append("1. Площадь и комнаты сильно коррелируют → удалить один признак")

        report_lines.append("2. Признаки с корреляцией < |0.1| можно удалить")
        report_lines.append("3. Использовать Regularization (L1/L2) для борьбы с мультиколлинеарностью")
        report_lines.append("4. Для интерпретации оставить самые понятные признаки")

        # Сохраняем отчет
        report_text = "\n".join(report_lines)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"✅ Отчет сохранен в: {output_path}")

        # Выводим краткий отчет в консоль
        print("\n" + "=" * 60)
        print("📋 КРАТКИЙ ОТЧЕТ:")
        print("=" * 60)
        print(report_text[:500] + "..." if len(report_text) > 500 else report_text)

    def run_full_analysis(self):
        """Запуск полного анализа корреляций"""
        print("🔍 ЗАПУСК ПОЛНОГО АНАЛИЗА КОРРЕЛЯЦИЙ")
        print("=" * 60)

        # 1. Загрузка данных
        if not self.load_and_prepare_data():
            return

        # 2. Создание корреляционной матрицы
        self.create_correlation_matrix()

        # 3. Анализ корреляций с ценой
        self.analyze_correlations()

        # 4. Поиск мультиколлинеарности
        self.find_multicollinearity()

        # 5. Визуализация
        self.visualize_correlation_matrix()

        # 6. Генерация отчета
        self.generate_correlation_report()

        print("\n" + "=" * 60)
        print("✅ АНАЛИЗ КОРРЕЛЯЦИЙ ЗАВЕРШЕН!")
        print("=" * 60)


# Запуск анализа
if __name__ == "__main__":
    analyzer = CorrelationAnalyzer()
    analyzer.run_full_analysis()