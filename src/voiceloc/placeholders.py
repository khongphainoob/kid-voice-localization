"""Three ways to carry {placeholders} through a translation model."""
import re

PH = re.compile(r"\{(\w+)\}")
# Stand-ins the model can inflect around: a real name spelled the same in all target languages
# ("Anna" came back as "Ana" in Spanish), and a number that does not occur in the lines.
NAMES = {"child_name": "Emma", "count": "17"}

def find(text): return PH.findall(text)

def protect(text, how):
    """raw: leave {x}; tag: X0X; natural: a real name / number, swapped back afterwards."""
    if how == "raw": return text, []
    back = []
    def sub(m):
        token = f"X{len(back)}X" if how == "tag" else NAMES[m.group(1)]
        back.append((token, m.group(0))); return token
    return PH.sub(sub, text), back

def restore(text, back):
    for token, ph in back: text = re.sub(rf"(?<!\w){re.escape(token)}(?!\w)", ph, text, count=1)
    return text
