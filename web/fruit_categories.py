from enum import Enum


class FruitCategories(Enum):
    UNRIPE = "Незрелый"
    FRESH = "Свежий"
    ROTTEN = "Гнилой"


def get_fruit_category_translation(category: str) -> str:
    return FruitCategories[category.upper()].value
