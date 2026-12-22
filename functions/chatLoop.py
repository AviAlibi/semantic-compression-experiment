
from classes.chat import Chat

def chatLoop(chat: Chat):
    chatting = True
    while chatting:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            chatting = False
            print("Exiting chat...")
        else:
            response = chat.send(user_input)
            print(f"Model: {response}")