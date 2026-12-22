from enum import Enum

class Sender(Enum):
    SYSTEM = "system"
    USER = "user"
    MODEL = "model"
    SUMMARY = "summary"

class Message:
    def __init__(self, rawText, sender=Sender.USER):
        self.rawText = rawText
        self.sender = sender
        
    def __str__(self):
        return self.rawText
