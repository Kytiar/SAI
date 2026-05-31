import numpy as np
import matplotlib.pyplot as plt

def triangular_membership(x, a, b, c):
    """
    Треугольная функция принадлежности.
    a - левое основание (степень 0)
    b - вершина (степень 1)
    c - правое основание (степень 0)
    """
    return np.maximum(0, np.minimum((x - a) / (b - a) if b != a else 0,
                                    (c - x) / (c - b) if c != b else 0))

def main():
    print("=== Операция объединения нечётких множеств ===")
    print("Каждое множество задаётся треугольной функцией принадлежности.")
    n = int(input("Введите количество нечётких множеств: "))

    sets = []
    for i in range(n):
        print(f"\nМножество {i+1}:")
        a = float(input("  a (левое основание): "))
        b = float(input("  b (вершина, степень 1): "))
        c = float(input("  c (правое основание): "))
        sets.append((a, b, c))

    # Универсум – набор чётких объектов (значений x)
    print("\nВвод чётких объектов (значений x):")
    mode = input("Ввести диапазон? (y/n): ").lower()
    if mode == 'y':
        start = float(input("  Начало диапазона: "))
        end = float(input("  Конец диапазона: "))
        step = float(input("  Шаг: "))
        x_vals = np.arange(start, end + step/2, step)  # с защитой от погрешности
    else:
        x_str = input("Введите значения x через пробел: ")
        x_vals = np.array([float(v) for v in x_str.split()])

    # Вычисляем степени принадлежности для каждого x к каждому множеству
    membership_matrix = np.zeros((len(x_vals), n))
    for i, (a, b, c) in enumerate(sets):
        membership_matrix[:, i] = triangular_membership(x_vals, a, b, c)

    # Объединение = поэлементный максимум
    union = np.max(membership_matrix, axis=1)

    # Вывод результатов
    print("\nРезультаты объединения (для каждого чёткого объекта):")
    print(" x\t| Принадлежность к объединению")
    print("-" * 35)
    for x, val in zip(x_vals, union):
        print(f"{x:.2f}\t| {val:.4f}")

    # Визуализация
    plt.figure(figsize=(10, 6))
    # Рисуем каждое множество
    for i, (a, b, c) in enumerate(sets):
        y = triangular_membership(x_vals, a, b, c)
        plt.plot(x_vals, y, label=f'Множество {i+1}')
    # Рисуем объединение жирной линией
    plt.plot(x_vals, union, 'k--', linewidth=2.5, label='Объединение (max)')
    plt.title("Объединение нечётких множеств с треугольными функциями")
    plt.xlabel("x (чёткий объект)")
    plt.ylabel("Степень принадлежности")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()