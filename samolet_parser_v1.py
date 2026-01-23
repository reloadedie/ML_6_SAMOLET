# первый вариант самолёт

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import json
import re
from urllib.parse import urljoin, urlparse
import os
from datetime import datetime

class SamoletParser:
    """Парсер сайта застройщика 'Самолёт'"""

    def __init__(self):
        self.base_url = "https://www.samolet.ru"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })
        self.data_dir = "data/samolet"
        os.makedirs(self.data_dir, exist_ok=True)

    def fetch_page(self, url, retries=3):
        """Безопасная загрузка страницы с повторными попытками"""
        for attempt in range(retries):
            try:
                response = self.session.get(url, timeout=15)
                response.raise_for_status()
                return response.text
            except Exception as e:
                print(f"Попытка {attempt+1}/{retries} не удалась: {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)  # Экспоненциальная задержка
                else:
                    print(f"Не удалось загрузить: {url}")
                    return None
        return None

    def extract_json_ld(self, html):
        """Извлечение структурированных данных из JSON-LD"""
        soup = BeautifulSoup(html, 'html.parser')
        json_ld_scripts = soup.find_all('script', type='application/ld+json')

        data = []
        for script in json_ld_scripts:
            try:
                json_data = json.loads(script.string)
                data.append(json_data)
            except:
                continue
        return data

    def parse_main_catalog(self):
        """Парсинг главной страницы каталога ЖК"""
        print("=== Парсинг главного каталога ЖК ===")
        url = f"{self.base_url}/estate/"
        html = self.fetch_page(url)

        if not html:
            return []

        soup = BeautifulSoup(html, 'html.parser')
        zhk_list = []

        # Способ 1: Ищем карточки по классам (адаптируйте под реальную структуру)
        # Откройте сайт в браузере, найдите класс карточек через DevTools
        project_cards = soup.find_all('div', class_=lambda x: x and ('project-card' in x or 'estate-card' in x or 'card' in x))

        if not project_cards:
            # Способ 2: Ищем все ссылки на ЖК
            all_links = soup.find_all('a', href=True)
            zhk_links = []
            for link in all_links:
                href = link['href']
                if '/estate/' in href and href != '/estate/':
                    full_url = urljoin(self.base_url, href)
                    if full_url not in zhk_links:
                        zhk_links.append(full_url)

            print(f"Найдено ссылок на ЖК: {len(zhk_links)}")
            return zhk_links[:20]  # Ограничим для теста

        print(f"Найдено карточек ЖК: {len(project_cards)}")

        for i, card in enumerate(project_cards[:15]):  # Первые 15 для теста
            try:
                # Извлекаем данные из карточки
                name_elem = card.find(['h3', 'h2', 'h1', 'div'], class_=lambda x: x and ('title' in x or 'name' in x))
                name = name_elem.text.strip() if name_elem else f"ЖК_{i}"

                # Ищем ссылку
                link_elem = card.find('a', href=True)
                link = urljoin(self.base_url, link_elem['href']) if link_elem else ""

                # Ищем цену
                price_elem = card.find('div', class_=lambda x: x and ('price' in x.lower()))
                price_text = price_elem.text.strip() if price_elem else ""

                # Ищем локацию
                location_elem = card.find('div', class_=lambda x: x and ('location' in x.lower() or 'address' in x.lower()))
                location = location_elem.text.strip() if location_elem else ""

                zhk_list.append({
                    'zhk_id': f"samolet_{i}",
                    'name': name,
                    'url': link,
                    'price_text': price_text,
                    'location': location,
                    'scraped_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                })

                print(f"  {i+1}. {name[:30]}... - {price_text}")

            except Exception as e:
                print(f"Ошибка при парсинге карточки {i}: {e}")
                continue

        return zhk_list

    def parse_zhk_details(self, zhk_url):
        """Парсинг детальной страницы ЖК"""
        print(f"Парсим ЖК: {zhk_url}")
        html = self.fetch_page(zhk_url)

        if not html:
            return None

        soup = BeautifulSoup(html, 'html.parser')
        details = {
            'zhk_url': zhk_url,
            'parsed_date': datetime.now().isoformat()
        }

        # Извлекаем мета-информацию
        title_tag = soup.find('title')
        if title_tag:
            details['title'] = title_tag.text.strip()

        # Ищем описание
        description_tag = soup.find('meta', attrs={'name': 'description'})
        if description_tag and description_tag.get('content'):
            details['description'] = description_tag['content'].strip()

        # Пробуем найти JSON-LD структурированные данные
        json_ld_data = self.extract_json_ld(html)
        if json_ld_data:
            details['json_ld'] = json_ld_data

        # Ищем специфичные для Самолёта блоки
        # 1. Цены
        price_selectors = [
            'div[class*="price"]',
            'span[class*="price"]',
            'div[class*="cost"]',
            'div[class*="стоимость"]'
        ]

        for selector in price_selectors:
            price_elements = soup.select(selector)
            for elem in price_elements[:5]:  # Первые 5
                text = elem.text.strip()
                if any(word in text.lower() for word in ['руб', '₽', 'цена', 'от']):
                    details['price_info'] = text
                    break
            if 'price_info' in details:
                break

        # 2. Характеристики
        feature_selectors = [
            'div[class*="feature"]',
            'div[class*="characteristic"]',
            'div[class*="param"]',
            'ul[class*="spec"]',
            'table[class*="spec"]'
        ]

        all_features = []
        for selector in feature_selectors:
            elements = soup.select(selector)
            for elem in elements:
                text = elem.text.strip().replace('\n', ' ').replace('\r', '')
                if text and len(text) > 10:
                    all_features.append(text)

        if all_features:
            details['features'] = ' | '.join(all_features[:10])  # Ограничим

        # 3. Извлекаем текст страницы для анализа
        main_content = soup.find('main') or soup.find('div', class_=lambda x: x and ('content' in x or 'main' in x))
        if main_content:
            text = main_content.get_text(separator=' ', strip=True)
            # Ищем ключевые слова
            keywords = ['площадь', 'квартир', 'этаж', 'метро', 'сдача', 'отделка']
            for keyword in keywords:
                if keyword in text.lower():
                    # Находим контекст вокруг ключевого слова
                    idx = text.lower().find(keyword)
                    if idx != -1:
                        context = text[max(0, idx-50):min(len(text), idx+50)]
                        details[f'context_{keyword}'] = context

        # Сохраняем HTML для отладки
        zhk_id = urlparse(zhk_url).path.strip('/').split('/')[-1] or 'unknown'
        html_path = os.path.join(self.data_dir, f"zhk_{zhk_id}.html")
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html)

        return details

    def intelligent_zhk_discovery(self):
        """Умный поиск всех ЖК на сайте"""
        print("=== Умный поиск всех ЖК ===")

        # Страницы, которые могут содержать списки ЖК
        discovery_urls = [
            f"{self.base_url}/estate/",
            f"{self.base_url}/estate/#all",
            f"{self.base_url}/estate/projects/",
            f"{self.base_url}/estate/apartments/",
            f"{self.base_url}/projects/",
        ]

        all_zhk_links = set()

        for url in discovery_urls:
            print(f"Ищем ЖК на: {url}")
            html = self.fetch_page(url)
            if not html:
                continue

            soup = BeautifulSoup(html, 'html.parser')

            # Ищем все ссылки, которые могут вести на ЖК
            all_links = soup.find_all('a', href=True)

            for link in all_links:
                href = link['href']
                # Фильтруем ссылки на ЖК
                if any(pattern in href for pattern in ['/estate/', '/project/', '/zhk', '/novostrojka']):
                    if not any(ext in href for ext in ['.css', '.js', '.png', '.jpg']):
                        full_url = urljoin(self.base_url, href)
                        # Проверяем, что это действительно страница ЖК, а не раздел
                        if full_url.count('/') >= 4:  # Эвристика: у ЖК больше уровней вложенности
                            all_zhk_links.add(full_url)

            time.sleep(1)  # Вежливая пауза

        print(f"Всего найдено уникальных ссылок на ЖК: {len(all_zhk_links)}")
        return list(all_zhk_links)[:30]  # Ограничим для теста

    def save_to_csv(self, data, filename):
        """Сохранение данных в CSV"""
        if not data:
            print("Нет данных для сохранения")
            return

        df = pd.DataFrame(data)
        filepath = os.path.join(self.data_dir, filename)
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        print(f"Сохранено {len(df)} записей в {filepath}")
        return df

    def run_basic_parser(self):
        """Запуск базового парсера"""
        print("=" * 50)
        print("ЗАПУСК ПАРСЕРА 'САМОЛЁТ'")
        print("=" * 50)

        # 1. Находим ЖК
        zhk_links = self.intelligent_zhk_discovery()

        if not zhk_links:
            print("Не удалось найти ЖК. Пробуем альтернативный метод...")
            catalog_data = self.parse_main_catalog()
            zhk_links = [item['url'] for item in catalog_data if item['url']]

        print(f"Будет спаршено ЖК: {len(zhk_links)}")

        # 2. Парсим каждый ЖК
        all_zhk_details = []
        for i, zhk_url in enumerate(zhk_links[:10]):  # Парсим первые 10 для теста
            print(f"[{i+1}/{min(10, len(zhk_links))}] ", end="")
            details = self.parse_zhk_details(zhk_url)
            if details:
                all_zhk_details.append(details)
            time.sleep(1.5)  # Вежливая пауза между запросами

        # 3. Сохраняем результаты
        if all_zhk_details:
            df = self.save_to_csv(all_zhk_details, "samolet_zhk_details.csv")

            # 4. Быстрый анализ собранного
            print("\n=== БЫСТРЫЙ АНАЛИЗ РЕЗУЛЬТАТОВ ===")
            print(f"Спаршено ЖК: {len(df)}")

            if 'price_info' in df.columns:
                price_count = df['price_info'].notna().sum()
                print(f"Из них с информацией о цене: {price_count}")

                # Покажем несколько цен
                print("\nПримеры цен:")
                for price in df['price_info'].dropna().head(5):
                    print(f"  - {price}")

            # Сохраняем список URL для последующего парсинга квартир
            url_list = [{'url': url} for url in zhk_links]
            self.save_to_csv(url_list, "samolet_zhk_urls.csv")

        return all_zhk_details

# Запуск парсера
if __name__ == "__main__":
    parser = SamoletParser()
    results = parser.run_basic_parser()

    print("\n" + "="*50)
    print("ПАРСИНГ ЗАВЕРШЁН!")
    print("="*50)