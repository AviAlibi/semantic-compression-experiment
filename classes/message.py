from enum import Enum

class Sender(Enum):
    """Who a message is from. SUMMARY marks compressed memory of older messages."""
    SYSTEM = "system"
    USER = "user"
    MODEL = "model"
    SUMMARY = "summary"

class Message:
    """One entry in the conversation."""
    def __init__(self, rawText, sender=Sender.USER):
        self.rawText = rawText
        self.sender = sender
        
    def __str__(self):
        return self.rawText
