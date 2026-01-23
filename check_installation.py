
print("🔍 Проверка установленных пакетов...")
print("=" * 50)

# Список критически важных пакетов
required_packages = [
    ('fastapi', '0.104.1'),
    ('pydantic', '2.5.0'),
    ('pandas', '2.1.3'),
    ('numpy', '1.24.3'),
    ('scikit-learn', '1.3.2'),
    ('aiohttp', '3.9.1'),
    ('uvicorn', '0.24.0')
]

import importlib.metadata

print("Установленные пакеты:")
print("-" * 30)

for pkg, expected_version in required_packages:
    try:
        version = importlib.metadata.version(pkg)
        status = "✅" if version == expected_version else f"⚠️  (есть {version}, нужна {expected_version})"
        print(f"{pkg:20} {version:15} {status}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{pkg:20} {'НЕ УСТАНОВЛЕН':15} ❌")

print("\n" + "=" * 50)
print("🎯 Проверка импортов...")
print("-" * 30)

# Проверяем импорты
test_imports = [
    'fastapi', 'pydantic', 'pandas', 'numpy',
    'sklearn.ensemble', 'sklearn.cluster',
    'aiohttp', 'asyncio', 'uvicorn'
]

for import_path in test_imports:
    try:
        if '.' in import_path:
            module_name, attr_name = import_path.split('.', 1)
            module = __import__(module_name)
            # Проверяем что атрибут существует
            if hasattr(module, attr_name):
                print(f"✅ {import_path}")
            else:
                print(f"❌ {import_path} - атрибут не найден")
        else:
            __import__(import_path)
            print(f"✅ {import_path}")
    except ImportError as e:
        print(f"❌ {import_path} - Ошибка: {e}")

print("\n" + "=" * 50)
print("🏁 Проверка завершена!")
print("Если все ✅ - можно работать дальше")
print("Если есть ❌ - установите недостающие пакеты")

def check_skykit():
    print("🔍 Проверка импортов scikit-learn...")

    try:
        from sklearn.ensemble import RandomForestRegressor
        print("✅ sklearn.ensemble - RandomForestRegressor")
    except ImportError as e:
        print(f"❌ sklearn.ensemble - {e}")

    try:
        from sklearn.cluster import KMeans
        print("✅ sklearn.cluster - KMeans")
    except ImportError as e:
        print(f"❌ sklearn.cluster - {e}")

    try:
        from sklearn.model_selection import train_test_split
        print("✅ sklearn.model_selection - train_test_split")
    except ImportError as e:
        print(f"❌ sklearn.model_selection - {e}")

    try:
        from sklearn.preprocessing import StandardScaler
        print("✅ sklearn.preprocessing - StandardScaler")
    except ImportError as e:
        print(f"❌ sklearn.preprocessing - {e}")

    print("\n✅ scikit-learn готов к работе!")