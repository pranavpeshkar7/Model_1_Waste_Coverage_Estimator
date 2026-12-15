import zipfile
from pathlib import Path

src = Path("waste_resized")
files = sorted(src.glob("*.jpg"))
per = 250

for part in range(4):
    chunk = files[part * per:(part + 1) * per]
    with zipfile.ZipFile(f"waste_resized{part + 1}.zip", "w", zipfile.ZIP_STORED) as z:
        for f in chunk:
            z.write(f, f.name)
    print(f"waste_resized{part + 1}.zip -> {len(chunk)} images ({chunk[0].name} .. {chunk[-1].name})")