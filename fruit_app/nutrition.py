"""USDA FoodData Central, SR Legacy (April 2018), съедобная часть на 100 г."""

# Строки содержат название, FDC ID, ккал, белки, жиры и углеводы в граммах.
FOODS = {
    "apple": [("Яблоко с кожурой", 171688, 52, .26, .17, 13.81),
              ("Яблоко без кожуры", 171689, 48, .27, .13, 12.76)],
    "banana": [("Банан без кожуры", 173944, 89, 1.09, .33, 22.84)],
    "pear": [("Груша сырая", 169118, 57, .36, .14, 15.23)],
    "orange": [("Апельсин без кожуры", 169097, 47, .94, .12, 11.75)],
}


def portion_choices(counts):
    bases = {label.removeprefix("sliced ") for label, amount in counts.items() if amount}
    return [row for name, rows in FOODS.items() if name in bases for row in rows]
