"""Opens the chat window. Start here: python main.py"""
import tkinter as tk

from classes.chatWindow import ChatWindow


def main():
    root = tk.Tk()
    ChatWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
