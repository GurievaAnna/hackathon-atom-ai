"""Оценка КБЖУ всех распознанных фруктов по съедобной массе."""

# USDA FoodData Central, SR Legacy. Ккал, белки, жиры, углеводы на 100 г.
APPLE = (52, .26, .17, 13.81)          # FDC 171688
PEELED_APPLE = (48, .27, .13, 12.76)   # FDC 171689
BANANA = (89, 1.09, .33, 22.84)        # FDC 173944
PEAR = (57, .36, .14, 15.23)           # FDC 169118
ORANGE = (47, .94, .12, 11.75)         # FDC 169097

# Граммы съедобной части на одну рамку. Целый плод — от малого до крупного
# по USDA. Для кусочков используем доли плода, описанные в README.
PORTIONS = {
    "apple": (149, 223, APPLE),
    "banana": (101, 136, BANANA),
    "pear": (148, 230, PEAR),
    "orange": (96, 184, ORANGE),
    "sliced apple": (17, 54, PEELED_APPLE),
    "sliced banana": (6, 17, BANANA),
    "sliced pear": (19, 58, PEAR),
    "sliced orange": (8, 23, ORANGE),
}


def estimate_nutrition(counts):
    totals = [[0., 0.] for _ in range(4)]
    for label, (small, large, nutrients) in PORTIONS.items():
        count = counts.get(label, 0)
        for bounds, amount in zip(totals, nutrients):
            bounds[0] += amount * small * count / 100
            bounds[1] += amount * large * count / 100
    names = ("energy_kcal", "protein_g", "fat_g", "carbs_g")
    return {name: [round(low, digits), round(high, digits)]
            for name, (low, high), digits in zip(names, totals, (0, 1, 1, 1))}
