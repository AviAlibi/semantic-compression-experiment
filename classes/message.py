from enum import Enum

class Sender(Enum):
    SYSTEM = "system"
    SUMMARY = "summary"
    USER = "user"
    MODEL = "assistant"

class Message:
    def __init__(self, rawText, sender=Sender.USER):
        self.rawText = rawText
        self.sender = sender
        
    def __str__(self):
        return self.rawText
