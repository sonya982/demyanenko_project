# Просим ввести температуру, например 12C или 100F
value = input("Введите температуру (например, 12C или 100F): ").strip().upper()

# Проверяем, что в конце указана шкала C или F
if len(value) < 2 or value[-1] not in ("C", "F"):
    print("Ошибка: введите температуру в формате 12C или 100F.")
else:
    try:
        # Преобразуем часть до последнего символа в число
        temperature = float(value[:-1])
        scale = value[-1]

        # Переводим температуру в другую шкалу
        if scale == "C":
            converted = temperature * 9 / 5 + 32
            print(f"{converted:g}F")
        else:
            converted = (temperature - 32) * 5 / 9
            print(f"{converted:g}C")

    except ValueError:
        print("Ошибка: перед обозначением шкалы должно быть число.")