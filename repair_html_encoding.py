from pathlib import Path
import re

source = Path("web/index.html")
output = Path("web/index.repaired.html")

text = source.read_text(encoding="utf-8")

markers = ("Ø", "Ù", "Ã", "â", "ð")

converted = 0
unchanged = 0

def repair_token(match):
    global converted, unchanged
    token = match.group(0)

    if not any(marker in token for marker in markers):
        return token

    try:
        candidate = token.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        unchanged += 1
        return token

    old_markers = sum(token.count(m) for m in markers)
    new_markers = sum(candidate.count(m) for m in markers)

    old_arabic = len(re.findall(r"[\u0600-\u06ff]", token))
    new_arabic = len(re.findall(r"[\u0600-\u06ff]", candidate))

    if new_markers < old_markers and new_arabic >= old_arabic:
        converted += 1
        return candidate

    unchanged += 1
    return token

repaired = re.sub(r"\S+", repair_token, text)
output.write_text(repaired, encoding="utf-8")

print(f"Original: {source}")
print(f"Repaired copy: {output}")
print(f"Tokens converted: {converted}")
print(f"Tokens left unchanged: {unchanged}")
print("Original file was NOT modified.")
