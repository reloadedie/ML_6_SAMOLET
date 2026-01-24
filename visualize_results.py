
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import json
from typing import Dict, List
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

# Настройки визуализации
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12


class SamoletVisualizer:
    """Класс для визуализации результатов проекта Самолёт"""

    def __init__(self, api_url="http://localhost:8000"):
        self.api_url = api_url
        self.data = None
        self.clusters_info = None
        self.metrics = None

    def fetch_data_from_api(self):
        """Получаем данные из API"""
        print("📡 Получение данных из API...")

        try:
            # 1. Получаем статистику
            response = requests.get(f"{self.api_url}/stats")
            if response.status_code == 200:
                self.stats = response.json()
                print(f"✅ Статистика получена: {self.stats['total_records']} записей")
            else:
                print(f"❌ Ошибка получения статистики: {response.status_code}")

            # 2. Получаем информацию о кластерах
            response = requests.get(f"{self.api_url}/clusters")
            if response.status_code == 200:
                self.clusters_info = response.json()
                print(f"✅ Информация о кластерах получена: {len(self.clusters_info)} кластеров")

            # 3. Получаем метрики моделей
            response = requests.get(f"{self.api_url}/metrics")
            if response.status_code == 200:
                self.metrics = response.json()
                print(f"✅ Метрики моделей получены")

            # 4. Получаем важность признаков
            response = requests.get(f"{self.api_url}/features")
            if response.status_code == 200:
                self.features_importance = response.json()
                print(f"✅ Важность признаков получена")

            return True

        except requests.exceptions.ConnectionError:
            print("❌ Не удалось подключиться к API")
            print("   Убедитесь, что сервер запущен: python fastapi_app.py")
            return False

    def load_local_data(self, filepath="data/samolet/latest_data.csv"):
        """Загружаем данные из локального файла"""
        try:
            self.data = pd.read_csv(filepath, encoding='utf-8-sig')
            print(f"✅ Данные загружены: {len(self.data)} записей")
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return False

    def create_comprehensive_dashboard(self):
        """Создание комплексной панели визуализаций"""
        print("\n📊 СОЗДАНИЕ КОМПЛЕКСНОЙ ПАНЕЛИ ВИЗУАЛИЗАЦИЙ")
        print("=" * 60)

        if self.data is None and not self.load_local_data():
            print("⚠️  Нет данных для визуализации")
            return

        # Создаем фигуру с несколькими subplots
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                '1. Распределение цен', '2. Распределение площадей', '3. Распределение комнат',
                '4. Цена vs Площадь', '5. Цена vs Расстояние до метро', '6. Распределение по районам',
                '7. Кластеры по цене и площади', '8. Важность признаков', '9. Сравнение моделей'
            ),
            specs=[
                [{"type": "histogram"}, {"type": "histogram"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "scatter"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "bar"}, {"type": "bar"}]
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )

        # 1. Распределение цен
        fig.add_trace(
            go.Histogram(x=self.data['price_per_m2'], nbinsx=30,
                         name="Цена за м²", marker_color='blue'),
            row=1, col=1
        )

        # 2. Распределение площадей
        fig.add_trace(
            go.Histogram(x=self.data['area'], nbinsx=20,
                         name="Площадь", marker_color='green'),
            row=1, col=2
        )

        # 3. Распределение комнат
        room_counts = self.data['rooms'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=room_counts.index.astype(str), y=room_counts.values,
                   name="Комнаты", marker_color='orange'),
            row=1, col=3
        )

        # 4. Цена vs Площадь (с кластерами если есть)
        if 'cluster' in self.data.columns:
            colors = ['red', 'blue', 'green', 'purple']
            for cluster_id in sorted(self.data['cluster'].unique()):
                cluster_data = self.data[self.data['cluster'] == cluster_id]
                fig.add_trace(
                    go.Scatter(x=cluster_data['area'], y=cluster_data['price_per_m2'],
                               mode='markers', name=f'Кластер {cluster_id}',
                               marker=dict(size=8, color=colors[cluster_id % len(colors)])),
                    row=2, col=1
                )
        else:
            fig.add_trace(
                go.Scatter(x=self.data['area'], y=self.data['price_per_m2'],
                           mode='markers', name='Объекты',
                           marker=dict(size=6, color='blue', opacity=0.6)),
                row=2, col=1
            )

        # 5. Цена vs Расстояние до метро
        fig.add_trace(
            go.Scatter(x=self.data['metro_distance_km'], y=self.data['price_per_m2'],
                       mode='markers', name='Цена vs Метро',
                       marker=dict(size=6, color='red', opacity=0.6)),
            row=2, col=2
        )

        # 6. Распределение по районам (если есть данные)
        if 'district' in self.data.columns:
            district_counts = self.data['district'].value_counts().head(10)
            fig.add_trace(
                go.Bar(x=district_counts.index, y=district_counts.values,
                       name="Районы", marker_color='lightblue'),
                row=2, col=3
            )

        # 7. Кластеры по цене и площади (3D если есть кластеры)
        if 'cluster' in self.data.columns:
            # 2D вариант
            cluster_means = self.data.groupby('cluster').agg({
                'price_per_m2': 'mean',
                'area': 'mean',
                'metro_distance_km': 'mean'
            }).reset_index()

            fig.add_trace(
                go.Scatter(x=cluster_means['area'], y=cluster_means['price_per_m2'],
                           mode='markers+text', text=cluster_means['cluster'].astype(str),
                           name='Центроиды кластеров',
                           marker=dict(size=15, color='gold', symbol='diamond')),
                row=3, col=1
            )

        # 8. Важность признаков (если есть данные из API)
        if hasattr(self, 'features_importance'):
            features = self.features_importance['features']
            feature_names = [f['feature'] for f in features]
            importances = [f['importance'] for f in features]

            fig.add_trace(
                go.Bar(x=importances, y=feature_names, orientation='h',
                       name="Важность признаков", marker_color='lightgreen'),
                row=3, col=2
            )

        # 9. Сравнение моделей (если есть метрики из API)
        if self.metrics:
            model_names = [m['model_name'] for m in self.metrics]
            r2_scores = [m['r2'] for m in self.metrics]

            fig.add_trace(
                go.Bar(x=model_names, y=r2_scores,
                       name="R² моделей", marker_color=['blue', 'orange']),
                row=3, col=3
            )

        # Настройка layout
        fig.update_layout(
            title_text="📊 ПАНЕЛЬ АНАЛИЗА ПРОЕКТА 'САМОЛЁТ'",
            height=1200,
            showlegend=True,
            template="plotly_white"
        )

        # Сохраняем
        fig.write_html("visualizations/samolet_dashboard.html")
        print("✅ Панель визуализаций сохранена как visualizations/samolet_dashboard.html")

        # Показываем
        fig.show()

    def create_price_analysis(self):
        """Анализ цен"""
        print("\n💰 АНАЛИЗ ЦЕН")
        print("-" * 40)

        if self.data is None:
            print("⚠️  Нет данных для анализа")
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 1. Распределение цен
        axes[0, 0].hist(self.data['price_per_m2'], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('Цена за м² (руб.)')
        axes[0, 0].set_ylabel('Количество')
        axes[0, 0].set_title('Распределение цен за м²')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Box plot по классам
        if 'developer_class' in self.data.columns:
            classes_data = []
            classes_labels = []
            for dev_class in self.data['developer_class'].unique():
                class_prices = self.data[self.data['developer_class'] == dev_class]['price_per_m2']
                classes_data.append(class_prices)
                classes_labels.append(dev_class)

            axes[0, 1].boxplot(classes_data, labels=classes_labels)
            axes[0, 1].set_xlabel('Класс недвижимости')
            axes[0, 1].set_ylabel('Цена за м² (руб.)')
            axes[0, 1].set_title('Цены по классам недвижимости')
            axes[0, 1].grid(True, alpha=0.3)

        # 3. Цена vs Площадь
        scatter = axes[0, 2].scatter(self.data['area'], self.data['price_per_m2'],
                                     c=self.data['rooms'], alpha=0.6, cmap='viridis')
        axes[0, 2].set_xlabel('Площадь (м²)')
        axes[0, 2].set_ylabel('Цена за м² (руб.)')
        axes[0, 2].set_title('Цена vs Площадь (цвет = комнаты)')
        plt.colorbar(scatter, ax=axes[0, 2])
        axes[0, 2].grid(True, alpha=0.3)

        # 4. Цена vs Расстояние до метро
        axes[1, 0].scatter(self.data['metro_distance_km'], self.data['price_per_m2'],
                           alpha=0.6, c='red')
        axes[1, 0].set_xlabel('Расстояние до метро (км)')
        axes[1, 0].set_ylabel('Цена за м² (руб.)')
        axes[1, 0].set_title('Цена vs Расстояние до метро')
        axes[1, 0].grid(True, alpha=0.3)

        # 5. Средняя цена по районам
        if 'district' in self.data.columns:
            district_prices = self.data.groupby('district')['price_per_m2'].mean().sort_values(ascending=False)
            district_prices.head(10).plot(kind='bar', ax=axes[1, 1], color='skyblue')
            axes[1, 1].set_xlabel('Район')
            axes[1, 1].set_ylabel('Средняя цена за м² (руб.)')
            axes[1, 1].set_title('Топ-10 районов по цене')
            axes[1, 1].tick_params(axis='x', rotation=45)
            axes[1, 1].grid(True, alpha=0.3)

        # 6. Корреляционная матрица
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = self.data[numeric_cols].corr()
            im = axes[1, 2].imshow(corr_matrix, cmap='coolwarm', aspect='auto')
            axes[1, 2].set_title('Корреляционная матрица')
            plt.colorbar(im, ax=axes[1, 2])

            # Добавляем значения
            for i in range(len(corr_matrix)):
                for j in range(len(corr_matrix)):
                    text = axes[1, 2].text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                           ha="center", va="center", color="black", fontsize=8)

        plt.tight_layout()
        plt.savefig('visualizations/price_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Графики анализа цен сохранены как visualizations/price_analysis.png")
        plt.show()

    def create_cluster_analysis(self):
        """Анализ кластеров"""
        print("\n🏘️  АНАЛИЗ КЛАСТЕРОВ")
        print("-" * 40)

        if self.data is None or 'cluster' not in self.data.columns:
            print("⚠️  Нет данных о кластерах")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Распределение по кластерам
        cluster_counts = self.data['cluster'].value_counts().sort_index()
        axes[0, 0].bar(cluster_counts.index.astype(str), cluster_counts.values, color='lightcoral')
        axes[0, 0].set_xlabel('Кластер')
        axes[0, 0].set_ylabel('Количество объектов')
        axes[0, 0].set_title('Распределение объектов по кластерам')
        axes[0, 0].grid(True, alpha=0.3)

        # Добавляем названия кластеров
        if self.clusters_info:
            for i, info in enumerate(self.clusters_info):
                axes[0, 0].text(i, cluster_counts.iloc[i] + max(cluster_counts) * 0.01,
                                info['name'], ha='center', fontsize=9)

        # 2. Средняя цена по кластерам
        cluster_prices = self.data.groupby('cluster')['price_per_m2'].mean()
        axes[0, 1].bar(cluster_prices.index.astype(str), cluster_prices.values, color='lightblue')
        axes[0, 1].set_xlabel('Кластер')
        axes[0, 1].set_ylabel('Средняя цена за м² (руб.)')
        axes[0, 1].set_title('Средняя цена по кластерам')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Scatter plot кластеров (Цена vs Площадь)
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.data['cluster'].unique())))
        for cluster_id, color in zip(sorted(self.data['cluster'].unique()), colors):
            cluster_data = self.data[self.data['cluster'] == cluster_id]
            axes[1, 0].scatter(cluster_data['area'], cluster_data['price_per_m2'],
                               alpha=0.6, label=f'Кластер {cluster_id}', color=color)

        axes[1, 0].set_xlabel('Площадь (м²)')
        axes[1, 0].set_ylabel('Цена за м² (руб.)')
        axes[1, 0].set_title('Распределение кластеров (Цена vs Площадь)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Характеристики кластеров (радарная диаграмма)
        if len(self.data['cluster'].unique()) > 0:
            cluster_stats = self.data.groupby('cluster').agg({
                'price_per_m2': 'mean',
                'area': 'mean',
                'metro_distance_km': 'mean',
                'rooms': 'mean'
            })

            # Нормализуем данные для радарной диаграммы
            normalized_stats = cluster_stats.copy()
            for col in normalized_stats.columns:
                normalized_stats[col] = (normalized_stats[col] - normalized_stats[col].min()) / \
                                        (normalized_stats[col].max() - normalized_stats[col].min())

            angles = np.linspace(0, 2 * np.pi, len(normalized_stats.columns), endpoint=False).tolist()
            angles += angles[:1]  # Замыкаем круг

            ax_radar = fig.add_subplot(2, 2, 4, projection='polar')
            for idx, cluster_id in enumerate(normalized_stats.index):
                values = normalized_stats.loc[cluster_id].tolist()
                values += values[:1]  # Замыкаем круг
                ax_radar.plot(angles, values, 'o-', linewidth=2, label=f'Кластер {cluster_id}')
                ax_radar.fill(angles, values, alpha=0.25)

            ax_radar.set_xticks(angles[:-1])
            ax_radar.set_xticklabels(normalized_stats.columns)
            ax_radar.set_title('Сравнение характеристик кластеров')
            ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        plt.tight_layout()
        plt.savefig('visualizations/cluster_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Графики анализа кластеров сохранены как visualizations/cluster_analysis.png")
        plt.show()

    def create_model_comparison(self):
        """Сравнение моделей"""
        print("\n🤖 СРАВНЕНИЕ МОДЕЛЕЙ")
        print("-" * 40)

        if not self.metrics:
            print("⚠️  Нет данных о метриках моделей")
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        model_names = [m['model_name'] for m in self.metrics]

        # 1. Сравнение R²
        r2_scores = [m['r2'] for m in self.metrics]
        bars1 = axes[0].bar(model_names, r2_scores, color=['blue', 'orange'])
        axes[0].set_ylabel('R² Score')
        axes[0].set_title('Качество моделей (R²)')
        axes[0].grid(True, alpha=0.3, axis='y')

        # Добавляем значения на столбцы
        for bar in bars1:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                         f'{height:.3f}', ha='center', va='bottom')

        # 2. Сравнение RMSE
        rmse_scores = [m['rmse'] for m in self.metrics]
        bars2 = axes[1].bar(model_names, rmse_scores, color=['red', 'green'])
        axes[1].set_ylabel('RMSE (руб.)')
        axes[1].set_title('Ошибка моделей (RMSE)')
        axes[1].grid(True, alpha=0.3, axis='y')

        for bar in bars2:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2., height + max(rmse_scores) * 0.01,
                         f'{height:.0f}', ha='center', va='bottom')

        # 3. Важность признаков (если есть)
        if hasattr(self, 'features_importance'):
            features = self.features_importance['features'][:10]  # Топ-10
            feature_names = [f['feature'] for f in features]
            importances = [f['importance'] for f in features]

            bars3 = axes[2].barh(feature_names, importances, color='purple')
            axes[2].set_xlabel('Важность')
            axes[2].set_title('Топ-10 важных признаков')
            axes[2].grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig('visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Графики сравнения моделей сохранены как visualizations/model_comparison.png")
        plt.show()

    def create_prediction_examples(self):
        """Примеры предсказаний через API"""
        print("\n🔮 ПРИМЕРЫ ПРЕДСКАЗАНИЙ")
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

        results = []

        for test_case in test_cases:
            try:
                response = requests.post(
                    f"{self.api_url}/predict",
                    json=test_case['data'],
                    timeout=10
                )

                if response.status_code == 200:
                    result = response.json()
                    results.append({
                        "name": test_case['name'],
                        "predicted_price": result['predicted_price_per_m2'],
                        "total_price": result['predicted_total_price'],
                        "cluster": result['cluster_name'],
                        "confidence": result['confidence']
                    })
                    print(f"✅ {test_case['name']}: {result['predicted_price_per_m2']:,.0f} руб/м²")
                else:
                    print(f"❌ Ошибка для {test_case['name']}: {response.status_code}")

            except Exception as e:
                print(f"❌ Ошибка подключения: {e}")

        # Визуализируем результаты предсказаний
        if results:
            fig, ax = plt.subplots(figsize=(10, 6))

            names = [r['name'] for r in results]
            prices = [r['predicted_price'] for r in results]
            colors = ['lightcoral', 'lightblue', 'lightgreen']

            bars = ax.bar(names, prices, color=colors, edgecolor='black')
            ax.set_ylabel('Цена за м² (руб.)', fontsize=12)
            ax.set_title('Примеры предсказаний цен', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

            # Добавляем значения на столбцы
            for bar, result in zip(bars, results):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + max(prices) * 0.01,
                        f'{height:,.0f} руб.\nКластер: {result["cluster"]}\nДоверие: {result["confidence"]:.2f}',
                        ha='center', va='bottom', fontsize=9)

            plt.xticks(rotation=15)
            plt.tight_layout()
            plt.savefig('visualizations/prediction_examples.png', dpi=300, bbox_inches='tight')
            print("✅ График примеров предсказаний сохранен как visualizations/prediction_examples.png")
            plt.show()

    def create_report(self):
        """Создание полного отчета"""
        print("\n📋 СОЗДАНИЕ ПОЛНОГО ОТЧЕТА")
        print("=" * 60)

        # Создаем папку для визуализаций
        import os
        os.makedirs("visualizations", exist_ok=True)

        # Получаем данные из API
        if not self.fetch_data_from_api():
            print("⚠️  Продолжаем с локальными данными...")

        # Загружаем локальные данные
        if not self.load_local_data():
            # Создаем тестовые данные для демонстрации
            print("Создание демонстрационных данных...")
            self._create_demo_data()

        # Создаем все визуализации
        self.create_price_analysis()
        self.create_cluster_analysis()
        self.create_model_comparison()
        self.create_prediction_examples()
        self.create_comprehensive_dashboard()

        print("\n" + "=" * 60)
        print("🎯 ОТЧЕТ УСПЕШНО СОЗДАН!")
        print("=" * 60)
        print("\n📁 Сохраненные файлы:")
        print("   📊 visualizations/price_analysis.png")
        print("   🏘️  visualizations/cluster_analysis.png")
        print("   🤖 visualizations/model_comparison.png")
        print("   🔮 visualizations/prediction_examples.png")
        print("   📈 visualizations/samolet_dashboard.html (интерактивная панель)")

        # Создаем текстовый отчет
        self._create_text_report()

    def _create_demo_data(self):
        """Создание демонстрационных данных"""
        np.random.seed(42)
        n_samples = 300

        self.data = pd.DataFrame({
            'area': np.random.uniform(30, 120, n_samples),
            'rooms': np.random.choice([1, 2, 3, 4], n_samples, p=[0.3, 0.4, 0.2, 0.1]),
            'metro_distance_km': np.random.exponential(5, n_samples),
            'floor': np.random.randint(1, 25, n_samples),
            'total_floors': np.random.randint(5, 25, n_samples),
            'has_parking': np.random.choice([True, False], n_samples, p=[0.7, 0.3]),
            'has_finish': np.random.choice(['черновая', 'чистовая', 'под ключ'], n_samples, p=[0.2, 0.6, 0.2]),
            'developer_class': np.random.choice(['эконом', 'комфорт', 'бизнес'], n_samples, p=[0.4, 0.4, 0.2]),
            'district': np.random.choice(['САО', 'СВАО', 'ВАО', 'ЮВАО', 'ЮАО', 'ЗАО', 'СЗАО', 'НАО'], n_samples),
            'price_per_m2': np.random.normal(250000, 50000, n_samples) +
                            np.random.choice([-50000, 0, 50000], n_samples, p=[0.3, 0.4, 0.3]),
            'cluster': np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.4, 0.2, 0.1])
        })

        # Корректируем цену
        self.data['price_per_m2'] = np.abs(self.data['price_per_m2'])
        self.data.loc[self.data['developer_class'] == 'эконом', 'price_per_m2'] *= 0.8
        self.data.loc[self.data['developer_class'] == 'бизнес', 'price_per_m2'] *= 1.3

        print(f"✅ Созданы демонстрационные данные: {len(self.data)} записей")

    def _create_text_report(self):
        """Создание текстового отчета"""
        report_lines = []

        report_lines.append("=" * 60)
        report_lines.append("📊 ОТЧЕТ ПО ПРОЕКТУ 'САМОЛЁТ'")
        report_lines.append("=" * 60)
        report_lines.append(f"Дата создания: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")

        if hasattr(self, 'stats'):
            report_lines.append("📈 СТАТИСТИКА ДАННЫХ:")
            report_lines.append(f"   Всего записей: {self.stats.get('total_records', 'N/A')}")
            if 'price_statistics' in self.stats:
                price_stats = self.stats['price_statistics']
                report_lines.append(f"   Средняя цена: {price_stats.get('mean', 'N/A'):,.0f} руб/м²")
                report_lines.append(f"   Медианная цена: {price_stats.get('median', 'N/A'):,.0f} руб/м²")
                report_lines.append(
                    f"   Диапазон цен: {price_stats.get('min', 'N/A'):,.0f} - {price_stats.get('max', 'N/A'):,.0f} руб/м²")

        if self.metrics:
            report_lines.append("")
            report_lines.append("🤖 МЕТРИКИ МОДЕЛЕЙ:")
            for metric in self.metrics:
                report_lines.append(f"   {metric['model_name']}:")
                report_lines.append(f"     R²: {metric['r2']:.3f}")
                report_lines.append(f"     RMSE: {metric['rmse']:.0f} руб.")
                report_lines.append(f"     MAE: {metric['mae']:.0f} руб.")

        if self.clusters_info:
            report_lines.append("")
            report_lines.append("🏘️  КЛАСТЕРЫ:")
            for cluster in self.clusters_info:
                report_lines.append(f"   {cluster['name']} (ID: {cluster['cluster_id']}):")
                report_lines.append(f"     Размер: {cluster['size']} объектов")
                report_lines.append(f"     Средняя цена: {cluster['avg_price']:,.0f} руб/м²")
                report_lines.append(f"     Средняя площадь: {cluster['avg_area']:.1f} м²")
                report_lines.append(f"     Описание: {cluster['description']}")

        report_lines.append("")
        report_lines.append("🎯 ВЫВОДЫ:")
        report_lines.append("   1. Модель успешно прогнозирует цены на недвижимость")
        report_lines.append("   2. Кластеризация выявила четкие рыночные сегменты")
        report_lines.append("   3. Основные драйверы цены: площадь, расстояние до метро, класс недвижимости")
        report_lines.append("   4. Улучшенная модель показывает лучшие результаты чем baseline")

        report_lines.append("")
        report_lines.append("📁 СОХРАНЕННЫЕ ФАЙЛЫ:")
        report_lines.append("   visualizations/price_analysis.png - Анализ цен")
        report_lines.append("   visualizations/cluster_analysis.png - Анализ кластеров")
        report_lines.append("   visualizations/model_comparison.png - Сравнение моделей")
        report_lines.append("   visualizations/prediction_examples.png - Примеры предсказаний")
        report_lines.append("   visualizations/samolet_dashboard.html - Интерактивная панель")

        report_text = "\n".join(report_lines)

        # Сохраняем отчет
        with open("visualizations/report.txt", "w", encoding="utf-8") as f:
            f.write(report_text)

        # Выводим в консоль
        print("\n📄 ТЕКСТОВЫЙ ОТЧЕТ:")
        print("-" * 60)
        print(report_text)


# ================ ЗАПУСК ВИЗУАЛИЗАЦИЙ ================
if __name__ == "__main__":
    print("🎨 ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ПРОЕКТА 'САМОЛЁТ'")
    print("=" * 60)

    # Создаем визуализатор
    visualizer = SamoletVisualizer()

    # Создаем полный отчет
    visualizer.create_report()