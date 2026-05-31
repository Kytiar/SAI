"""
Система управления автоматизацией кормления животных на ферме
============================================================
Лабораторная работа: нечёткая логика + онтология (SQLite) + симулятор
"""

import sqlite3
import json
import math
import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Tuple, Optional


# ══════════════════════════════════════════════════════════════════════
#  НЕЧЁТКАЯ ЛОГИКА
# ══════════════════════════════════════════════════════════════════════

class FuzzySet:
    """Нечёткое множество с трапециевидной функцией принадлежности.

    Параметры:  a ──┐      d ──┐
                    b──────c
    При b == c вырождается в треугольник.
    При a == b и c == d вырождается в прямоугольник (плато).
    """

    def __init__(self, name: str, a: float, b: float, c: float, d: float):
        self.name = name
        self.a, self.b, self.c, self.d = a, b, c, d

    def membership(self, x: float) -> float:
        if x <= self.a or x >= self.d:
            return 0.0
        elif self.a < x <= self.b:
            return (x - self.a) / (self.b - self.a) if self.b != self.a else 1.0
        elif self.b <= x <= self.c:
            return 1.0
        else:  # c < x < d
            return (self.d - x) / (self.d - self.c) if self.d != self.c else 1.0

    def __repr__(self):
        return f"FuzzySet({self.name}, [{self.a},{self.b},{self.c},{self.d}])"


class FuzzyVariable:
    """Лингвистическая переменная с набором термов."""

    def __init__(self, name: str, min_val: float, max_val: float):
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.terms: Dict[str, FuzzySet] = {}

    def add_term(self, term_name: str, a: float, b: float, c: float, d: float):
        self.terms[term_name] = FuzzySet(term_name, a, b, c, d)

    def fuzzify(self, crisp: float) -> Dict[str, float]:
        """Фаззификация: возвращает степени принадлежности для каждого терма."""
        return {name: fs.membership(crisp) for name, fs in self.terms.items()}


class FuzzyRule:

    def __init__(self, rule_id: int, rule_text: str,
                 antecedent: Dict[str, str],
                 consequent: Dict[str, str],
                 priority: int):
        self.rule_id = rule_id
        self.rule_text = rule_text
        self.antecedent = antecedent
        self.consequent = consequent
        self.priority = priority
        self.firing_strength: float = 0.0

    def evaluate(self, fuzzified: Dict[str, Dict[str, float]],
                 max_priority: int) -> float:
        """Вычислить степень срабатывания с учётом приоритета"""
        degrees = []
        for var_name, term_name in self.antecedent.items():
            mu = fuzzified.get(var_name, {}).get(term_name, 0.0)
            degrees.append(mu)
        raw_strength = min(degrees) if degrees else 0.0
        # Масштабирование по приоритету
        self.firing_strength = raw_strength * (self.priority / max_priority)
        return self.firing_strength

    def __repr__(self):
        return (f"Rule#{self.rule_id}(p={self.priority}) "
                f"α={self.firing_strength:.3f}: {self.rule_text}")


# ══════════════════════════════════════════════════════════════════════
#  МАШИНА ВЫВОДА (МАМДАНИ)
# ══════════════════════════════════════════════════════════════════════

class MamdaniInference:
    """
    Механизм нечёткого вывода по методу Мамдани:
      1. Фаззификация входов
      2. Вычисление firing strength каждого правила (с приоритетами)
      3. Агрегация (max) выходных термов по всем правилам
      4. Дефаззификация центром тяжести (CoG) для каждого выхода
    """

    RESOLUTION = 300  # точек для интегрирования CoG

    def __init__(self,
                 input_vars: Dict[str, FuzzyVariable],
                 output_vars: Dict[str, FuzzyVariable],
                 rules: List[FuzzyRule]):
        self.input_vars = input_vars
        self.output_vars = output_vars
        self.rules = rules

    def infer(self, crisp_inputs: Dict[str, float],
              verbose: bool = False) -> Tuple[Dict[str, float], List[FuzzyRule]]:

        # 1. Фаззификация
        fuzzified: Dict[str, Dict[str, float]] = {}
        for name, var in self.input_vars.items():
            fuzzified[name] = var.fuzzify(crisp_inputs[name])

        # 2. Оценка правил
        max_priority = max((r.priority for r in self.rules), default=1)
        for rule in self.rules:
            rule.evaluate(fuzzified, max_priority)

        fired_rules = [r for r in self.rules if r.firing_strength > 1e-6]
        fired_rules.sort(key=lambda r: -r.firing_strength)

        if verbose:
            print("\n  [Активные правила]")
            for r in fired_rules:
                print(f"    {r}")

        # 3 & 4. Агрегация + дефаззификация для каждого выходного параметра
        crisp_outputs: Dict[str, float] = {}
        for out_name, out_var in self.output_vars.items():
            # Агрегация: максимальная степень активации каждого терма
            aggregated: Dict[str, float] = {t: 0.0 for t in out_var.terms}
            for rule in fired_rules:
                term = rule.consequent.get(out_name)
                if term and term in aggregated:
                    aggregated[term] = max(aggregated[term], rule.firing_strength)

            # Дефаззификация — центр тяжести (CoG)
            step = (out_var.max_val - out_var.min_val) / self.RESOLUTION
            numerator = 0.0
            denominator = 0.0
            x = out_var.min_val
            while x <= out_var.max_val + 1e-9:
                # Срезанный максимум (clipping)
                max_mu = 0.0
                for term_name, fs in out_var.terms.items():
                    mu = min(aggregated[term_name], fs.membership(x))
                    if mu > max_mu:
                        max_mu = mu
                numerator += x * max_mu
                denominator += max_mu
                x += step

            if denominator > 1e-9:
                crisp_outputs[out_name] = numerator / denominator
            else:
                # Нет активных правил → безопасное значение (минимум)
                crisp_outputs[out_name] = out_var.min_val

        return crisp_outputs, fired_rules


# ══════════════════════════════════════════════════════════════════════
#  БАЗА ЗНАНИЙ + ОНТОЛОГИЯ (SQLite)
# ══════════════════════════════════════════════════════════════════════

class KnowledgeBase:
    """
    Реляционная база знаний (SQLite) с двумя уровнями:

    Уровень 1 — Онтология предметной области:
      ontology_classes    – классы сущностей (Animal, FeedSession, …)
      ontology_properties – свойства классов
      ontology_relations  – отношения между классами
      ontology_instances  – конкретные экземпляры (конкретные животные)
      instance_properties – значения свойств экземпляров

    Уровень 2 — База знаний:
      fuzzy_variables     – лингвистические переменные
      fuzzy_terms         – термы переменных (трапеция: a,b,c,d)
      rules               – правила с приоритетами
    """

    def __init__(self, db_path: str = "farm_feeding.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        self._init_schema()

    # ── Инициализация схемы ───────────────────────────────────────────

    def _init_schema(self):
        self.cursor.executescript("""
        -- ========= ОНТОЛОГИЯ ПРЕДМЕТНОЙ ОБЛАСТИ =====================

        CREATE TABLE IF NOT EXISTS ontology_classes (
            class_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name  TEXT UNIQUE NOT NULL,
            description TEXT
        );

        CREATE TABLE IF NOT EXISTS ontology_properties (
            prop_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name  TEXT NOT NULL,
            prop_name   TEXT NOT NULL,
            data_type   TEXT NOT NULL,   -- int, float, text, bool
            description TEXT,
            FOREIGN KEY(class_name) REFERENCES ontology_classes(class_name),
            UNIQUE(class_name, prop_name)
        );

        CREATE TABLE IF NOT EXISTS ontology_relations (
            rel_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            from_class  TEXT NOT NULL,
            relation    TEXT NOT NULL,   -- hasA, partOf, dependsOn, …
            to_class    TEXT NOT NULL,
            description TEXT,
            FOREIGN KEY(from_class) REFERENCES ontology_classes(class_name),
            FOREIGN KEY(to_class)   REFERENCES ontology_classes(class_name)
        );

        CREATE TABLE IF NOT EXISTS ontology_instances (
            inst_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name  TEXT NOT NULL,
            inst_name   TEXT UNIQUE NOT NULL,
            FOREIGN KEY(class_name) REFERENCES ontology_classes(class_name)
        );

        CREATE TABLE IF NOT EXISTS instance_properties (
            inst_name   TEXT NOT NULL,
            prop_name   TEXT NOT NULL,
            prop_value  TEXT NOT NULL,
            PRIMARY KEY (inst_name, prop_name),
            FOREIGN KEY(inst_name) REFERENCES ontology_instances(inst_name)
        );

        -- ========= НЕЧЁТКАЯ СИСТЕМА УПРАВЛЕНИЯ =======================

        CREATE TABLE IF NOT EXISTS fuzzy_variables (
            var_name  TEXT PRIMARY KEY,
            var_type  TEXT CHECK(var_type IN ('input','output')),
            min_val   REAL NOT NULL,
            max_val   REAL NOT NULL,
            unit      TEXT DEFAULT '',
            description TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS fuzzy_terms (
            term_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            var_name  TEXT NOT NULL,
            term_name TEXT NOT NULL,
            a REAL NOT NULL,
            b REAL NOT NULL,
            c REAL NOT NULL,
            d REAL NOT NULL,
            FOREIGN KEY(var_name) REFERENCES fuzzy_variables(var_name),
            UNIQUE(var_name, term_name)
        );

        CREATE TABLE IF NOT EXISTS rules (
            rule_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_text       TEXT UNIQUE NOT NULL,
            antecedent_json TEXT NOT NULL,
            consequent_json TEXT NOT NULL,
            priority        INTEGER DEFAULT 1,
            description     TEXT DEFAULT ''
        );

        """)
        self.conn.commit()

    # ── Онтология ────────────────────────────────────────────────────

    def add_class(self, class_name: str, description: str = ""):
        self.cursor.execute(
            "INSERT OR IGNORE INTO ontology_classes(class_name, description) VALUES(?,?)",
            (class_name, description))
        self.conn.commit()

    def add_property(self, class_name: str, prop_name: str,
                     data_type: str, description: str = ""):
        self.cursor.execute(
            "INSERT OR IGNORE INTO ontology_properties"
            "(class_name, prop_name, data_type, description) VALUES(?,?,?,?)",
            (class_name, prop_name, data_type, description))
        self.conn.commit()

    def add_relation(self, from_class: str, relation: str,
                     to_class: str, description: str = ""):
        self.cursor.execute(
            "INSERT INTO ontology_relations"
            "(from_class, relation, to_class, description) VALUES(?,?,?,?)",
            (from_class, relation, to_class, description))
        self.conn.commit()

    def add_instance(self, class_name: str, inst_name: str,
                     props: Dict[str, str] = None):
        self.cursor.execute(
            "INSERT OR IGNORE INTO ontology_instances(class_name, inst_name) VALUES(?,?)",
            (class_name, inst_name))
        if props:
            for k, v in props.items():
                self.cursor.execute(
                    "INSERT OR REPLACE INTO instance_properties VALUES(?,?,?)",
                    (inst_name, k, str(v)))
        self.conn.commit()

    # ── Нечёткая система ─────────────────────────────────────────────

    def add_variable(self, name: str, vtype: str,
                     minv: float, maxv: float,
                     unit: str = "", description: str = ""):
        self.cursor.execute(
            "INSERT OR REPLACE INTO fuzzy_variables VALUES(?,?,?,?,?,?)",
            (name, vtype, minv, maxv, unit, description))
        self.conn.commit()

    def add_term(self, var_name: str, term_name: str,
                 a: float, b: float, c: float, d: float):
        self.cursor.execute(
            "INSERT OR REPLACE INTO fuzzy_terms(var_name,term_name,a,b,c,d) VALUES(?,?,?,?,?,?)",
            (var_name, term_name, a, b, c, d))
        self.conn.commit()

    def add_rule(self, rule_text: str, antecedent: Dict[str, str],
                 consequent: Dict[str, str], priority: int = 1,
                 description: str = ""):
        self.cursor.execute(
            "INSERT OR REPLACE INTO rules"
            "(rule_text, antecedent_json, consequent_json, priority, description)"
            " VALUES(?,?,?,?,?)",
            (rule_text, json.dumps(antecedent, ensure_ascii=False),
             json.dumps(consequent, ensure_ascii=False), priority, description))
        self.conn.commit()

    # ── Загрузка ─────────────────────────────────────────────────────

    def load_variables(self) -> Tuple[Dict[str, FuzzyVariable],
                                      Dict[str, FuzzyVariable]]:
        self.cursor.execute(
            "SELECT var_name, var_type, min_val, max_val FROM fuzzy_variables")
        inputs, outputs = {}, {}
        for row in self.cursor.fetchall():
            name, vtype, minv, maxv = row
            var = FuzzyVariable(name, minv, maxv)
            self.cursor.execute(
                "SELECT term_name, a, b, c, d FROM fuzzy_terms WHERE var_name=?",
                (name,))
            for t in self.cursor.fetchall():
                var.add_term(t[0], t[1], t[2], t[3], t[4])
            (inputs if vtype == 'input' else outputs)[name] = var
        return inputs, outputs

    def load_rules(self) -> List[FuzzyRule]:
        self.cursor.execute(
            "SELECT rule_id, rule_text, antecedent_json, consequent_json, priority"
            " FROM rules ORDER BY priority DESC")
        rules = []
        for row in self.cursor.fetchall():
            rid, text, ant_json, cons_json, prio = row
            rules.append(FuzzyRule(
                rid, text,
                json.loads(ant_json),
                json.loads(cons_json),
                prio))
        return rules

    def print_ontology_summary(self):
        print("\n" + "═" * 60)
        print("  ОНТОЛОГИЯ ПРЕДМЕТНОЙ ОБЛАСТИ")
        print("═" * 60)

        self.cursor.execute("SELECT class_name, description FROM ontology_classes")
        classes = self.cursor.fetchall()
        print(f"\n  Классы ({len(classes)}):")
        for cls in classes:
            print(f"    ▸ {cls[0]:20s} — {cls[1]}")

        self.cursor.execute(
            "SELECT from_class, relation, to_class, description"
            " FROM ontology_relations")
        rels = self.cursor.fetchall()
        print(f"\n  Отношения ({len(rels)}):")
        for r in rels:
            print(f"    ▸ {r[0]:15s} --[{r[1]}]--> {r[2]:15s}  {r[3]}")

        self.cursor.execute(
            "SELECT i.inst_name, i.class_name, GROUP_CONCAT(p.prop_name||'='||p.prop_value, ', ')"
            " FROM ontology_instances i"
            " LEFT JOIN instance_properties p ON i.inst_name = p.inst_name"
            " GROUP BY i.inst_name")
        instances = self.cursor.fetchall()
        print(f"\n  Экземпляры ({len(instances)}):")
        for inst in instances:
            print(f"    ▸ [{inst[1]}] {inst[0]:20s}  {inst[2] or ''}")
        print()

    def close(self):
        self.conn.close()


# ══════════════════════════════════════════════════════════════════════
#  ИНИЦИАЛИЗАЦИЯ БАЗЫ ЗНАНИЙ
# ══════════════════════════════════════════════════════════════════════

def init_ontology(kb: KnowledgeBase):
    """Создание онтологии предметной области: классы, свойства, отношения, экземпляры."""

    # --- Классы ---
    kb.add_class("Animal",         "Животное на ферме")
    kb.add_class("AnimalGroup",    "Группа животных одного вида")
    kb.add_class("FeedType",       "Тип корма")
    kb.add_class("FeedSession",    "Сеанс кормления")
    kb.add_class("Feeder",         "Кормушка / дозатор корма")
    kb.add_class("Environment",    "Условия окружающей среды")
    kb.add_class("TimeSlot",       "Временной диапазон суток")
    kb.add_class("FeedingRule",    "Правило кормления (нечёткое)")
    kb.add_class("ControlSystem",  "Система управления кормлением")

    # --- Свойства классов ---
    for prop in [("Animal", "weight_kg",     "float", "Текущий вес животного (кг)"),
                 ("Animal", "species",        "text",  "Вид животного"),
                 ("Animal", "age_months",     "int",   "Возраст в месяцах"),
                 ("Animal", "health_status",  "text",  "Состояние здоровья"),
                 ("AnimalGroup", "count",     "int",   "Количество животных в группе"),
                 ("AnimalGroup", "avg_weight","float", "Средний вес группы (кг)"),
                 ("FeedType", "caloric_density","float","Калорийность (ккал/кг)"),
                 ("FeedType", "feed_name",   "text",  "Название корма"),
                 ("FeedSession", "duration_min","int", "Длительность сеанса (мин)"),
                 ("FeedSession", "amount_kg", "float", "Количество выданного корма (кг)"),
                 ("FeedSession", "timestamp", "text",  "Метка времени сеанса"),
                 ("Feeder", "capacity_kg",   "float", "Ёмкость кормушки (кг)"),
                 ("Feeder", "fill_level_pct","float", "Уровень заполнения (%)"),
                 ("Environment", "temperature_c","float","Температура воздуха (°C)"),
                 ("Environment", "humidity_pct", "float","Влажность воздуха (%)"),
                 ("TimeSlot", "start_hour",  "int",   "Начало диапазона (часы)"),
                 ("TimeSlot", "end_hour",    "int",   "Конец диапазона (часы)"),
                 ("FeedingRule", "priority",  "int",   "Приоритет правила"),
                 ("FeedingRule", "rule_text", "text",  "Текст правила"),
                 ("ControlSystem", "mode",    "text",  "Режим: auto / manual")]:
        kb.add_property(*prop)

    # --- Отношения между классами ---
    kb.add_relation("Animal",       "belongsTo",   "AnimalGroup",   "Животное принадлежит группе")
    kb.add_relation("AnimalGroup",  "eatsFrom",    "Feeder",        "Группа питается из кормушки")
    kb.add_relation("Feeder",       "contains",    "FeedType",      "Кормушка содержит определённый корм")
    kb.add_relation("FeedSession",  "targetsGroup","AnimalGroup",   "Сеанс кормит группу животных")
    kb.add_relation("FeedSession",  "usesFeeder",  "Feeder",        "Сеанс использует кормушку")
    kb.add_relation("FeedSession",  "occursDuring","TimeSlot",      "Сеанс проходит в определённое время")
    kb.add_relation("ControlSystem","monitors",    "Environment",   "Система отслеживает окружающую среду")
    kb.add_relation("ControlSystem","appliesRule", "FeedingRule",   "Система применяет правило кормления")
    kb.add_relation("ControlSystem","controls",    "Feeder",        "Система управляет кормушкой")
    kb.add_relation("FeedingRule",  "dependsOn",   "Environment",   "Правило учитывает условия среды")
    kb.add_relation("FeedingRule",  "dependsOn",   "TimeSlot",      "Правило учитывает время суток")
    kb.add_relation("FeedingRule",  "dependsOn",   "AnimalGroup",   "Правило учитывает состояние группы")

    # --- Временные слоты (экземпляры TimeSlot) ---
    for name, start, end in [("night", 0, 5), ("morning", 6, 10),
                               ("day", 11, 17), ("evening", 18, 23)]:
        kb.add_instance("TimeSlot", f"slot_{name}",
                        {"start_hour": start, "end_hour": end})

    # --- Типы корма ---
    kb.add_instance("FeedType", "hay",
                    {"feed_name": "Сено", "caloric_density": "2000"})
    kb.add_instance("FeedType", "grain",
                    {"feed_name": "Зерновая смесь", "caloric_density": "3200"})
    kb.add_instance("FeedType", "silage",
                    {"feed_name": "Силос", "caloric_density": "1800"})

    # --- Кормушки ---
    kb.add_instance("Feeder", "feeder_A",
                    {"capacity_kg": "50", "fill_level_pct": "80"})
    kb.add_instance("Feeder", "feeder_B",
                    {"capacity_kg": "50", "fill_level_pct": "75"})

    # --- Группы животных ---
    kb.add_instance("AnimalGroup", "cows_group",
                    {"count": "12", "avg_weight": "450"})
    kb.add_instance("AnimalGroup", "sheep_group",
                    {"count": "30", "avg_weight": "70"})
    kb.add_instance("AnimalGroup", "pigs_group",
                    {"count": "20", "avg_weight": "90"})

    # --- Система управления ---
    kb.add_instance("ControlSystem", "main_controller",
                    {"mode": "auto"})


def init_fuzzy_system(kb: KnowledgeBase):
    """Нечёткие переменные (трапеция), термы и правила с приоритетами."""

    # ── Переменные ───────────────────────────────────────────────────
    kb.add_variable("time",        "input",   0.0,  23.0, "ч",  "Час суток")
    kb.add_variable("weight",      "input",   0.0, 150.0, "кг", "Средний вес животных группы")
    kb.add_variable("temperature", "input", -10.0,  45.0, "°C", "Температура воздуха")
    kb.add_variable("feed_amount", "output",  0.0,  15.0, "кг", "Порция корма на выход")

    # ── Термы: время (трапеции покрывают весь диапазон 0–23) ─────────
    # Ночь:   0–5  (полное плато 0–4, спад до 6)
    kb.add_term("time", "night",   -1,  0,  4,  6)
    # Утро:    5–11 (нарастание с 5, плато 7–9, спад до 11)
    kb.add_term("time", "morning",  5,  7,  9, 11)
    # День:   10–18 (нарастание с 10, плато 12–16, спад до 18)
    kb.add_term("time", "day",     10, 12, 16, 18)
    # Вечер:  17–23 (нарастание с 17, плато 19–22, спад до 24)
    kb.add_term("time", "evening", 17, 19, 22, 24)

    # ── Термы: вес животных ──────────────────────────────────────────
    kb.add_term("weight", "hungry",  0, 20, 45, 60)
    kb.add_term("weight", "normal", 45, 60, 80, 95)
    kb.add_term("weight", "full",   80,100,150,151)

    # ── Термы: температура ───────────────────────────────────────────
    kb.add_term("temperature", "cold",    -11,-10, 10, 18)
    kb.add_term("temperature", "comfort",  12, 18, 24, 30)
    kb.add_term("temperature", "hot",      26, 32, 45, 46)

    # ── Термы: количество корма ──────────────────────────────────────
    kb.add_term("feed_amount", "zero",   -1,  0,  0,  2)
    kb.add_term("feed_amount", "little",  1,  2,  4,  5)
    kb.add_term("feed_amount", "medium",  4,  6,  8, 10)
    kb.add_term("feed_amount", "much",    8, 10, 14, 15)

    # ── Правила ──────────────────────────────────────────────────────
    # Приоритеты: 10 — блокирующие, 9 — высокие, 8 — нормальные,
    #             7 — пониженные, 5 — фоновые
    rules = [
        # --- Блокирующие (запрет кормления) --------------------------
        ("Ночью не кормим",
         {"time": "night"}, {"feed_amount": "zero"}, 10,
         "Ночью (0–6ч) кормление запрещено независимо от остальных факторов"),

        ("Сытые не едят",
         {"weight": "full"}, {"feed_amount": "zero"}, 10,
         "Если животные перекормлены, корм не выдаётся"),

        # --- Утро: высокий приоритет ---------------------------------
        ("Утро + голодно + холодно → много",
         {"time": "morning", "weight": "hungry", "temperature": "cold"},
         {"feed_amount": "much"}, 9,
         "Зимним утром голодные животные требуют максимальной порции"),

        ("Утро + голодно + комфорт → средне",
         {"time": "morning", "weight": "hungry", "temperature": "comfort"},
         {"feed_amount": "medium"}, 9,
         "Обычное утреннее кормление при умеренной температуре"),

        ("Утро + голодно + жарко → мало",
         {"time": "morning", "weight": "hungry", "temperature": "hot"},
         {"feed_amount": "little"}, 9,
         "В жару аппетит снижен, порция уменьшается"),

        ("Утро + норма + холодно → средне",
         {"time": "morning", "weight": "normal", "temperature": "cold"},
         {"feed_amount": "medium"}, 8,
         "Утро, животные в норме, холодно — поддерживающая порция"),

        ("Утро + норма + комфорт → мало",
         {"time": "morning", "weight": "normal", "temperature": "comfort"},
         {"feed_amount": "little"}, 8,
         "Утро, норма веса, комфортная температура"),

        # --- День ----------------------------------------------------
        ("День + голодно + холодно → много",
         {"time": "day", "weight": "hungry", "temperature": "cold"},
         {"feed_amount": "much"}, 8,
         "Дневное кормление голодных животных при холоде"),

        ("День + голодно + комфорт → средне",
         {"time": "day", "weight": "hungry", "temperature": "comfort"},
         {"feed_amount": "medium"}, 8,
         "Дневное кормление голодных при нормальной температуре"),

        ("День + голодно + жарко → мало",
         {"time": "day", "weight": "hungry", "temperature": "hot"},
         {"feed_amount": "little"}, 7,
         "В жаркий день аппетит снижен"),

        ("День + норма + холодно → средне",
         {"time": "day", "weight": "normal", "temperature": "cold"},
         {"feed_amount": "medium"}, 8,
         "Дневная норма при холоде"),

        ("День + норма + комфорт → мало",
         {"time": "day", "weight": "normal", "temperature": "comfort"},
         {"feed_amount": "little"}, 8,
         "Лёгкий дневной перекус при норме"),

        ("День + норма + жарко → ноль",
         {"time": "day", "weight": "normal", "temperature": "hot"},
         {"feed_amount": "zero"}, 7,
         "В жару при нормальном весе дневное кормление отменяется"),

        # --- Вечер ---------------------------------------------------
        ("Вечер + голодно + холодно → много",
         {"time": "evening", "weight": "hungry", "temperature": "cold"},
         {"feed_amount": "much"}, 8,
         "Вечернее кормление голодных в холод"),

        ("Вечер + голодно + комфорт → средне",
         {"time": "evening", "weight": "hungry", "temperature": "comfort"},
         {"feed_amount": "medium"}, 8,
         "Вечернее кормление голодных при норме"),

        ("Вечер + голодно + жарко → мало",
         {"time": "evening", "weight": "hungry", "temperature": "hot"},
         {"feed_amount": "little"}, 7,
         "Жаркий вечер — минимальная порция"),

        ("Вечер + норма → мало",
         {"time": "evening", "weight": "normal"},
         {"feed_amount": "little"}, 7,
         "Вечером при нормальном весе — лёгкий ужин"),
    ]

    for text, ant, cons, prio, desc in rules:
        kb.add_rule(text, ant, cons, prio, desc)


# ══════════════════════════════════════════════════════════════════════
#  СИМУЛЯТОР
# ══════════════════════════════════════════════════════════════════════

class FarmSimulator:

    METABOLIC_RATE  = 0.0008   # кг потери веса / кг массы / час
    FEED_EFFICIENCY = 0.55     # коэффициент усвоения корма

    def __init__(self, engine: MamdaniInference,
                 scenario_name: str,
                 initial_weight: float = 70.0,
                 initial_temp: float   = 20.0,
                 initial_hour: float   = 6.0,
                 temp_amplitude: float = 10.0,
                 temp_base: float      = 15.0,
                 noise_sigma: float    = 2.0,
                 random_seed: int      = 42):
        self.engine    = engine
        self.scenario  = scenario_name
        self.weight    = initial_weight
        self.temp      = initial_temp
        self.hour      = initial_hour
        self.temp_amp  = temp_amplitude
        self.temp_base = temp_base
        self.noise_sig = noise_sigma
        rng = random.Random(random_seed)
        self._rng      = rng

        self.total_feed = 0.0
        self.history: Dict[str, List] = {
            "sim_hour": [], "clock_hour": [],
            "weight": [], "temperature": [], "feed": [],
            "rule_count": []
        }

    def _update_environment(self):
        self.hour = (self.hour + 1.0) % 24
        base = self.temp_base + self.temp_amp * math.sin(
            (self.hour - 14) * math.pi / 12)
        self.temp = max(-10.0, min(45.0, base + self._rng.gauss(0, self.noise_sig)))

    def step(self, sim_hour: int, verbose_rules: bool = False) -> float:
        self._update_environment()
        inputs = {
            "time":        self.hour,
            "weight":      self.weight,
            "temperature": self.temp
        }
        outputs, fired = self.engine.infer(inputs, verbose=verbose_rules)
        feed = max(0.0, outputs.get("feed_amount", 0.0))

        # Физика
        loss = self.weight * self.METABOLIC_RATE
        gain = feed * self.FEED_EFFICIENCY
        self.weight = max(5.0, min(200.0, self.weight - loss + gain))
        self.total_feed += feed

        # История для графиков
        self.history["sim_hour"].append(sim_hour)
        self.history["clock_hour"].append(self.hour)
        self.history["weight"].append(self.weight)
        self.history["temperature"].append(self.temp)
        self.history["feed"].append(feed)
        self.history["rule_count"].append(len(fired))

        return feed

    def run(self, hours: int = 72, verbose: bool = True,
            verbose_rules: bool = False) -> Dict[str, List]:
        print(f"\n{'═'*60}")
        print(f"  СЦЕНАРИЙ: {self.scenario}")
        print(f"  Начальный вес: {self.weight:.1f} кг  |  "
              f"Нач. температура: {self.temp:.1f} °C  |  "
              f"Нач. час: {self.hour:.0f}:00")
        print(f"  Продолжительность: {hours} ч")
        print("═" * 60)

        if verbose:
            print(f"  {'Час':>4} {'Время':>6} {'Вес,кг':>8} "
                  f"{'Темп,°C':>8} {'Корм,кг':>8} {'Правил':>7}")
            print("  " + "-" * 50)

        for h in range(1, hours + 1):
            feed = self.step(h, verbose_rules=verbose_rules)
            if verbose and (h % 6 == 0 or h == 1):
                print(f"  {h:4d}  {self.hour:5.1f}ч  {self.weight:8.2f}"
                      f"  {self.temp:8.1f}  {feed:8.3f}"
                      f"  {self.history['rule_count'][-1]:6d}")

        print(f"\n  ▸ Итоговый вес:  {self.weight:.2f} кг")
        print(f"  ▸ Всего корма:   {self.total_feed:.2f} кг")
        print(f"  ▸ Изменение веса: "
              f"{self.weight - self.history['weight'][0] + (self.history['weight'][0] - self.history['weight'][0]):.2f} кг")
        return self.history


# ══════════════════════════════════════════════════════════════════════
#  ТЕСТОВЫЕ СЦЕНАРИИ
# ══════════════════════════════════════════════════════════════════════

def run_scenarios(engine: MamdaniInference) -> Dict[str, Dict]:
    """
    Запуск нескольких тестовых сценариев для проверки системы управления.

    Сценарии:
      1. Нормальные условия     — стандартная летняя ферма
      2. Зимний сценарий        — низкие температуры, голодные животные
      3. Жаркое лето            — высокие температуры, умеренный вес
      4. Истощённые животные    — критически низкий вес
      5. Перекормленные         — животные с избыточным весом
    """
    scenarios_config = [
        {
            "name":           "Нормальные условия (лето)",
            "initial_weight": 70.0,
            "initial_temp":   20.0,
            "initial_hour":   6.0,
            "temp_base":      18.0,
            "temp_amplitude": 8.0,
            "noise_sigma":    1.5,
            "random_seed":    42,
        },
        {
            "name":           "Зимний сценарий (холод + голод)",
            "initial_weight": 45.0,
            "initial_temp":   -5.0,
            "initial_hour":   6.0,
            "temp_base":      2.0,
            "temp_amplitude": 6.0,
            "noise_sigma":    2.0,
            "random_seed":    7,
        },
        {
            "name":           "Жаркое лето (высокая температура)",
            "initial_weight": 72.0,
            "initial_temp":   35.0,
            "initial_hour":   8.0,
            "temp_base":      32.0,
            "temp_amplitude": 6.0,
            "noise_sigma":    2.0,
            "random_seed":    13,
        },
        {
            "name":           "Истощённые животные (критический вес)",
            "initial_weight": 25.0,
            "initial_temp":   15.0,
            "initial_hour":   7.0,
            "temp_base":      15.0,
            "temp_amplitude": 7.0,
            "noise_sigma":    1.0,
            "random_seed":    99,
        },
        {
            "name":           "Перекормленные животные (лишний вес)",
            "initial_weight": 120.0,
            "initial_temp":   18.0,
            "initial_hour":   6.0,
            "temp_base":      16.0,
            "temp_amplitude": 8.0,
            "noise_sigma":    1.5,
            "random_seed":    55,
        },
    ]

    all_histories = {}
    for cfg in scenarios_config:
        sim = FarmSimulator(
            engine,
            scenario_name    = cfg["name"],
            initial_weight   = cfg["initial_weight"],
            initial_temp     = cfg["initial_temp"],
            initial_hour     = cfg["initial_hour"],
            temp_base        = cfg["temp_base"],
            temp_amplitude   = cfg["temp_amplitude"],
            noise_sigma      = cfg["noise_sigma"],
            random_seed      = cfg["random_seed"],
        )
        history = sim.run(hours=72, verbose=True, verbose_rules=False)
        all_histories[cfg["name"]] = history

    return all_histories


# ══════════════════════════════════════════════════════════════════════
#  РУЧНАЯ ПРОВЕРКА ОТДЕЛЬНЫХ ВХОДОВ
# ══════════════════════════════════════════════════════════════════════

def test_single_inputs(engine: MamdaniInference):
    """
    Проверка системы на конкретных входных значениях.
    Показывает, какие правила срабатывают и какое решение принимается.
    """
    test_cases = [
        {"time": 3.0,  "weight": 65.0, "temperature": 15.0,
         "label": "Ночь (3:00), нормальный вес, прохладно"},
        {"time": 8.0,  "weight": 35.0, "temperature": 3.0,
         "label": "Утро (8:00), голодное животное, холод"},
        {"time": 14.0, "weight": 65.0, "temperature": 38.0,
         "label": "День (14:00), нормальный вес, жара"},
        {"time": 14.0, "weight": 30.0, "temperature": 5.0,
         "label": "День (14:00), голодное, холодно"},
        {"time": 20.0, "weight": 115.0, "temperature": 22.0,
         "label": "Вечер (20:00), перекормленное, комфортно"},
        {"time": 19.0, "weight": 40.0, "temperature": 20.0,
         "label": "Вечер (19:00), голодное, комфортно"},
    ]

    print("\n" + "═" * 60)
    print("  ТЕСТ ОДИНОЧНЫХ ВХОДОВ")
    print("═" * 60)
    for tc in test_cases:
        inputs = {k: v for k, v in tc.items() if k != "label"}
        print(f"\n  ▶ {tc['label']}")
        print(f"    Вход: время={inputs['time']}ч  "
              f"вес={inputs['weight']}кг  "
              f"темп={inputs['temperature']}°C")
        outputs, fired = engine.infer(inputs, verbose=True)
        feed = outputs.get("feed_amount", 0.0)
        print(f"    → Порция корма: {feed:.3f} кг")


# ══════════════════════════════════════════════════════════════════════
#  ВИЗУАЛИЗАЦИЯ
# ══════════════════════════════════════════════════════════════════════

def plot_membership_functions(input_vars: Dict[str, FuzzyVariable]):
    """Графики функций принадлежности для каждой входной переменной."""
    fig, axes = plt.subplots(1, len(input_vars), figsize=(16, 4))
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#9b59b6"]

    for ax, (var_name, var) in zip(axes, input_vars.items()):
        xs = [var.min_val + (var.max_val - var.min_val) * i / 500
              for i in range(501)]
        for (term_name, fs), color in zip(var.terms.items(), colors):
            ys = [fs.membership(x) for x in xs]
            ax.plot(xs, ys, label=term_name, color=color, linewidth=2)
            ax.fill_between(xs, ys, alpha=0.08, color=color)
        ax.set_title(f"Переменная: {var_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel(var_name)
        ax.set_ylabel("µ(x)")
        ax.set_ylim(-0.05, 1.1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Функции принадлежности входных переменных",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("membership_functions.png", dpi=120, bbox_inches="tight")
    plt.show()


def plot_scenarios(all_histories: Dict[str, Dict]):
    """Сводный график по всем сценариям: вес, температура, корм."""
    n = len(all_histories)
    fig = plt.figure(figsize=(18, 4 * n))
    gs  = gridspec.GridSpec(n, 3, figure=fig, hspace=0.45, wspace=0.35)

    palette = ["#27ae60", "#2980b9", "#e67e22", "#c0392b", "#8e44ad"]

    for row, (scenario, hist) in enumerate(all_histories.items()):
        color = palette[row % len(palette)]
        hours = hist["sim_hour"]

        ax_w = fig.add_subplot(gs[row, 0])
        ax_w.plot(hours, hist["weight"], color=color, linewidth=2)
        ax_w.set_ylabel("Вес (кг)")
        ax_w.set_title(f"Вес — {scenario}", fontsize=9, fontweight="bold")
        ax_w.grid(True, alpha=0.3)

        ax_t = fig.add_subplot(gs[row, 1])
        ax_t.plot(hours, hist["temperature"], color="#e74c3c", linewidth=1.5)
        ax_t.set_ylabel("Температура (°C)")
        ax_t.set_title(f"Температура — {scenario}", fontsize=9, fontweight="bold")
        ax_t.grid(True, alpha=0.3)

        ax_f = fig.add_subplot(gs[row, 2])
        ax_f.bar(hours, hist["feed"], color=color, alpha=0.7, width=0.8)
        ax_f.set_ylabel("Корм (кг)")
        ax_f.set_xlabel("Час симуляции")
        ax_f.set_title(f"Корм — {scenario}", fontsize=9, fontweight="bold")
        ax_f.grid(True, alpha=0.3)

    fig.suptitle("Результаты симуляции по сценариям",
                 fontsize=14, fontweight="bold")
    plt.savefig("simulation_scenarios.png", dpi=120, bbox_inches="tight")
    plt.show()


def plot_comparative_weight(all_histories: Dict[str, Dict]):
    """Сравнение динамики веса по всем сценариям на одном графике."""
    fig, ax = plt.subplots(figsize=(12, 5))
    palette = ["#27ae60", "#2980b9", "#e67e22", "#c0392b", "#8e44ad"]

    for (scenario, hist), color in zip(all_histories.items(), palette):
        ax.plot(hist["sim_hour"], hist["weight"],
                label=scenario, color=color, linewidth=2)

    ax.set_xlabel("Час симуляции")
    ax.set_ylabel("Вес животных (кг)")
    ax.set_title("Сравнение динамики веса по сценариям",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("weight_comparison.png", dpi=120, bbox_inches="tight")
    plt.show()


def plot_total_feed_comparison(all_histories: Dict[str, Dict]):
    """Столбчатая диаграмма суммарного расхода корма по сценариям."""
    scenarios = list(all_histories.keys())
    totals    = [sum(h["feed"]) for h in all_histories.values()]
    palette   = ["#27ae60", "#2980b9", "#e67e22", "#c0392b", "#8e44ad"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(scenarios)), totals, color=palette[:len(scenarios)],
                  edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, totals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f} кг", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(
        [s.split("(")[0].strip() for s in scenarios],
        rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Суммарный корм за 72 ч (кг)")
    ax.set_title("Расход корма по сценариям", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("feed_comparison.png", dpi=120, bbox_inches="tight")
    plt.show()


# ══════════════════════════════════════════════════════════════════════
#  ТОЧКА ВХОДА
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  СИСТЕМА УПРАВЛЕНИЯ КОРМЛЕНИЕМ ЖИВОТНЫХ НА ФЕРМЕ")
    print("  Нечёткая логика (Мамдани) + Онтология (SQLite)")
    print("=" * 60)

    # 1. База знаний
    kb = KnowledgeBase("farm_feeding.db")

    # Инициализируем только если БД пуста
    kb.cursor.execute("SELECT COUNT(*) FROM ontology_classes")
    if kb.cursor.fetchone()[0] == 0:
        print("\n  [1/3] Создание онтологии предметной области...")
        init_ontology(kb)
        print("  [2/3] Инициализация нечёткой системы...")
        init_fuzzy_system(kb)
        print("  [3/3] База знаний инициализирована.")
    else:
        print("\n  База знаний загружена из файла.")

    # Вывод онтологии
    kb.print_ontology_summary()

    # 2. Загрузка переменных и правил
    input_vars, output_vars = kb.load_variables()
    rules = kb.load_rules()

    print(f"  Входных переменных:  {len(input_vars)}")
    print(f"  Выходных переменных: {len(output_vars)}")
    print(f"  Правил:              {len(rules)}")
    print()

    # Показываем все правила
    print("  [БАЗА ПРАВИЛ]")
    for r in sorted(rules, key=lambda x: -x.priority):
        ant_str  = ", ".join(f"{k}={v}" for k, v in r.antecedent.items())
        cons_str = ", ".join(f"{k}={v}" for k, v in r.consequent.items())
        print(f"  P={r.priority:2d} | ЕСЛИ {ant_str:45s} → {cons_str}")

    # 3. Машина вывода
    engine = MamdaniInference(input_vars, output_vars, rules)

    # 4. Тест одиночных входов (с выводом активированных правил)
    test_single_inputs(engine)

    # 5. Графики функций принадлежности
    print("\n  Построение функций принадлежности...")
    plot_membership_functions(input_vars)

    # 6. Запуск всех сценариев
    print("\n" + "═" * 60)
    print("  ЗАПУСК ТЕСТОВЫХ СЦЕНАРИЕВ (72 часа каждый)")
    print("═" * 60)
    all_histories = run_scenarios(engine)

    # 7. Сводные графики
    print("\n  Построение графиков сценариев...")
    plot_scenarios(all_histories)
    plot_comparative_weight(all_histories)
    plot_total_feed_comparison(all_histories)

    kb.close()
    print("\n  Готово. Графики сохранены в PNG-файлы.")


if __name__ == "__main__":
    main()