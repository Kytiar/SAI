import random
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# -----------------------------------------------------------------------------------------------------------------------
# Данные
# -----------------------------------------------------------------------------------------------------------------------
# (название, цена руб/т, урожайность т/га, затраты на семена руб/га, полив м³/га, агрохимия руб/га, риск)
crops = [
    ("Пшеница озимая",    14500, 5.2, 5200, 2800, 4800, 0.10),
    ("Кукуруза на зерно", 15000, 7.1, 7800, 4500, 8500, 0.15),
    ("Подсолнечник",      22000, 2.8, 6500, 2200, 6200, 0.12),
    ("Соя",               28000, 2.4, 9500, 3200, 7800, 0.18),
    ("Ячмень яровой",     14000, 4.5, 4800, 2400, 4200, 0.08),
    ("Овёс",              13000, 4.0, 4000, 2600, 3800, 0.07),
    ("Рапс озимый",       32000, 2.3, 8500, 3000, 9200, 0.20),
    ("Гречиха",           24000, 2.0, 5500, 1800, 4500, 0.22),
    ("Просо",             12000, 3.0, 3800, 1600, 3200, 0.09),
    ("Лён масличный",     29000, 1.7, 7200, 2000, 6800, 0.17),
]

N_CROPS = len(crops)
WATER_PRICE  = 8.0   # руб/м³
HARVEST_COST = 3500  # руб/га

# 12 полей со случайными площадями и коэффициентами плодородия
random.seed(2024); np.random.seed(2024)
N_FIELDS = 12
fields = []
for i in range(N_FIELDS):
    area = random.randint(50, 200) # площадь поля
    fert = list(np.random.uniform(0.4, 1.2, N_CROPS)) # коэффициент плодородия для каждой культуры
    fav  = random.randint(0, N_CROPS - 1) # индекс лучшей культуры для этого поля
    fert[fav] = random.uniform(1.6, 2.0) # для неё коэффициент вдвое выше нормы
    if random.random() > 0.45:
        fav2 = random.choice([j for j in range(N_CROPS) if j != fav])
        fert[fav2] = random.uniform(1.3, 1.7)
    fields.append({"name": f"Поле {i+1}", "area": area, "fert": fert})
    # сохраняем поле: название, площадь, вектор плодородия
# -----------------------------------------------------------------------------------------------------------------------
# Фитнес-функция: максимум ожидаемой чистой прибыли
# -----------------------------------------------------------------------------------------------------------------------
def evaluate(individual):
    total = 0.0
    for i, ci in enumerate(individual):
        c = crops[ci]; area = fields[i]["area"]; fert = fields[i]["fert"][ci]
        revenue = area * c[2] * fert * c[1]
        # Выручка = площадь × урожайность × плодородие × цена
        costs   = area * (c[3] + c[4] * WATER_PRICE + c[5] + HARVEST_COST)
        # Затраты = площадь × (семена + полив×цена_воды + агрохимия + уборка)
        total  += (revenue - costs) * (1 - c[6])
        # Ожидаемая прибыль с учётом риска
    return -total,   # минимизируем отрицательную прибыль

# -----------------------------------------------------------------------------------------------------------------------
# Настройка DEAP
# -----------------------------------------------------------------------------------------------------------------------
random.seed(42); np.random.seed(42) # новый seed для воспроизводимости работы ГА

# Удаляем классы если скрипт запускается повторно
for cls in ("FitnessMin", "Individual"):
    if cls in creator.__dict__: delattr(creator, cls)

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("attr_crop",  random.randint, 0, N_CROPS - 1)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_crop, n=N_FIELDS)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate",   evaluate)
toolbox.register("select",     tools.selTournament, tournsize=3)

POPULATION_SIZE = 120
GEN_COUNT = 60
P_CROSS = 0.80
P_MUT   = 0.20

# -----------------------------------------------------------------------------------------------------------------------
# Операторы скрещивания и мутации
# -----------------------------------------------------------------------------------------------------------------------
def mut_gaussian_int(ind, sigma=2.0, indpb=0.20):
    for i in range(len(ind)):
        if random.random() < indpb:
            ind[i] = int(np.clip(round(ind[i] + random.gauss(0, sigma)), 0, N_CROPS - 1))
    return ind,

crossover_methods = [
    ("Одноточечное",  tools.cxOnePoint),
    ("Двуточечное",   tools.cxTwoPoint),
    ("Равномерное",   lambda a, b: tools.cxUniform(a, b, indpb=0.5)),
    ("Упорядоченное", tools.cxOrdered),
]

mutation_methods = [
    ("Случайная",    lambda ind: tools.mutUniformInt(ind, low=0, up=N_CROPS-1, indpb=0.15)),
    ("Перестановка", lambda ind: tools.mutShuffleIndexes(ind, indpb=0.20)),
    ("Инверсия",     lambda ind: tools.mutInversion(ind)),
    ("Гауссова",     lambda ind: mut_gaussian_int(ind)),
]

# -----------------------------------------------------------------------------------------------------------------------
# Запуск ГА
# -----------------------------------------------------------------------------------------------------------------------
def run_ga(cx_method, mut_method):
    toolbox.register("mate",   cx_method)
    toolbox.register("mutate", mut_method)

    pop  = toolbox.population(n=POPULATION_SIZE)
    hof  = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: -ind.fitness.values[0])
    stats.register("max", np.max)

    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=P_CROSS, mutpb=P_MUT,
        ngen=GEN_COUNT, stats=stats, halloffame=hof, verbose=False
    )
    toolbox.unregister("mate"); toolbox.unregister("mutate")
    return hof[0], logbook.select("max")

# -----------------------------------------------------------------------------------------------------------------------
# Эксперименты: все комбинации скрещивание × мутация
# -----------------------------------------------------------------------------------------------------------------------
results = []
for cx_name, cx_fun in crossover_methods:
    for mut_name, mut_fun in mutation_methods:
        name = f"{cx_name} + {mut_name}"
        best_ind, history = run_ga(cx_fun, mut_fun)
        best_profit = -evaluate(best_ind)[0]
        results.append({
            "name":    name,
            "history": history,
            "profit":  best_profit,
            "ind":     best_ind,
        })

results.sort(key=lambda x: -x["profit"])

# -----------------------------------------------------------------------------------------------------------------------
# График 1: кривые сходимости всех комбинаций
# -----------------------------------------------------------------------------------------------------------------------
plt.figure(figsize=(13, 6))
for res in results:
    plt.plot(range(len(res["history"])), [v / 1e6 for v in res["history"]],
             label=res["name"], linewidth=1.6, alpha=0.85)
plt.xlabel("Поколение", fontsize=12)
plt.ylabel("Лучшая прибыль (млн руб)", fontsize=12)
plt.title("Сходимость различных комбинаций операторов", fontsize=14, fontweight="bold")
plt.legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(1.01, 1))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ga_convergence.png", dpi=180, bbox_inches="tight")
plt.show()

# -----------------------------------------------------------------------------------------------------------------------
# График 2: итоговая прибыль
# -----------------------------------------------------------------------------------------------------------------------
names  = [r["name"]  for r in results]
values = [r["profit"] / 1e6 for r in results]
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(results)))

plt.figure(figsize=(10, 6))
bars = plt.barh(range(len(names)), values, color=colors, alpha=0.85)
plt.yticks(range(len(names)), names, fontsize=9)
plt.xlabel("Итоговая прибыль (млн руб)", fontsize=12)
plt.title("Сравнение эффективности операторов", fontsize=14, fontweight="bold")
plt.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars, values):
    plt.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
             f"{val:.2f} М", va="center", fontsize=8)
plt.tight_layout()
plt.savefig("ga_comparison.png", dpi=180, bbox_inches="tight")
plt.show()

# -----------------------------------------------------------------------------------------------------------------------
# Вывод лучшего результата
# -----------------------------------------------------------------------------------------------------------------------
best = results[0]
print(f"\nЛучшая комбинация: {best['name']}")
print(f"{'Поле':<10} {'Площадь':>7}  {'Культура':<22} {'Прибыль':>12}")
print("-" * 57)
for i, ci in enumerate(best["ind"]):
    c = crops[ci]; area = fields[i]["area"]; fert = fields[i]["fert"][ci]
    p = (area * c[2] * fert * c[1] - area * (c[3] + c[4] * WATER_PRICE + c[5] + HARVEST_COST)) * (1 - c[6])
    print(f"  {fields[i]['name']:<8} {area:>5} га  {c[0]:<22} {p:>10.0f} р")
print("-" * 57)
print(f"{'ИТОГО':>42} {best['profit']:>10.0f} р")
print(f"{'':>42} {best['profit']/1e6:>9.3f} М р")