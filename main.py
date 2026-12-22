from functions.helpers import clearScreen, modelSelectorLoop
from functions.setParentFolder import setParentFolder
from functions.chatLoop import chatLoop, workingTimer
from classes.chat import Chat, CompressionMethod

def main():
    model_path = setParentFolder()

    print(f"Using models from: {model_path}")
    selectedModel = modelSelectorLoop(model_path)

    clearScreen()
    selectedCompression = input('Select compression method (none/semantic/summary): ')
    while selectedCompression.lower() not in ['none', 'semantic', 'summary']:
        selectedCompression = input('Invalid choice. Select compression method (none/semantic/summary): ')

    print(f"\nInitiating llama chat for: {selectedModel}")

    with workingTimer():
        chat = Chat(model_path=selectedModel, compression_method=CompressionMethod[selectedCompression.upper()])

    chatLoop(chat)

    # Model selection
    # Main menu
    # Benchmarking
    # Free chat


if __name__ == "__main__":
    main()