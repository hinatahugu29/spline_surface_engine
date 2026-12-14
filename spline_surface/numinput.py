"""Typing a distance during a drag, as with Blender's own G: digits, '.', Backspace,
'-' flips the sign. Used by Curve Points / Curve Pull and Soft Pull."""

KEYS = {'ZERO': "0", 'ONE': "1", 'TWO': "2", 'THREE': "3", 'FOUR': "4", 'FIVE': "5",
        'SIX': "6", 'SEVEN': "7", 'EIGHT': "8", 'NINE': "9",
        'NUMPAD_0': "0", 'NUMPAD_1': "1", 'NUMPAD_2': "2", 'NUMPAD_3': "3", 'NUMPAD_4': "4",
        'NUMPAD_5': "5", 'NUMPAD_6': "6", 'NUMPAD_7': "7", 'NUMPAD_8': "8", 'NUMPAD_9': "9",
        'PERIOD': ".", 'NUMPAD_PERIOD': ".", 'COMMA': "."}
SIGN = {'MINUS', 'NUMPAD_MINUS'}


def starts(event):
    """Does this key press start typing a value?"""
    return (event.value == 'PRESS' and not event.ctrl and not event.alt
            and (event.type in KEYS or event.type in SIGN))


class NumInput:
    def __init__(self):
        self.text = ""
        self.negative = False

    def key(self, event):
        """Take a key press; True if it was one of ours."""
        if event.value != 'PRESS' or event.ctrl or event.alt:
            return False
        if event.type in KEYS:
            ch = KEYS[event.type]
            if ch != "." or "." not in self.text:
                self.text += ch
        elif event.type in SIGN:
            self.negative = not self.negative
        elif event.type == 'BACK_SPACE':
            self.text = self.text[:-1]
        else:
            return False
        return True

    def value(self):
        try:
            v = float(self.text) if self.text.strip(".") else 0.0
        except ValueError:
            v = 0.0
        return -v if self.negative else v

    def shown(self):
        return "%s%s" % ("-" if self.negative else "", self.text or "0")
