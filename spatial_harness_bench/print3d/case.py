from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    level: int
    name: str
    prompt: str
    reference: str
    mutant: str
    tolerance: float = 0.4

    def instructions(self) -> str:
        return (
            f"{self.name}\n\n{self.prompt}\n\n"
            "Сдай самостоятельную программу OpenSCAD в файле model.scad в текущем каталоге. "
            "Её верхний уровень должен построить одну замкнутую объёмную деталь в заданной системе "
            "координат, в миллиметрах. Ось Z направлена вверх. Не добавляй подписи, поддержки, "
            "фаски, зазоры или скругления сверх условия. Внешние файлы недоступны при проверке. "
            "Проверяется геометрия экспортированного STL. Допустимый объём лишнего и недостающего "
            f"материала — до {self.tolerance:g} мм³ для каждого по отдельности.\n"
        )
