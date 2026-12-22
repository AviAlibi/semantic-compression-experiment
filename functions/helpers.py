from pathlib import Path


def getModels(folder_path: str | Path) -> list[str]:
    return [
        entry.name
        for entry in sorted(Path(folder_path).iterdir())
        if entry.is_file()
    ]

def clearScreen():
    import os
    os.system('cls' if os.name == 'nt' else 'clear')


def modelSelectorLoop(folder_path: str | Path) -> str:
    models = getModels(folder_path)
    if not models:
        print("No models found in the selected folder.")
        raise SystemExit(0)

    clearScreen()
    for index, model in enumerate(models):
        print(f"{index + 1}. {model}")
    print(f"{len(models) + 1}. Quit")

    while True:
        choice = input("\nSelect a model by number: ").strip()
        if choice.isdecimal():
            number = int(choice)
            if 1 <= number <= len(models):
                return str(Path(folder_path).resolve() / models[number - 1])
            if number == len(models) + 1:
                print("Exiting...")
                raise SystemExit(0)
        print("Please enter a valid number.")