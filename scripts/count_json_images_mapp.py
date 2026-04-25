import os
from collections import defaultdict

# Ange sökvägen till din annotations-mapp
ANNOTATIONS_ROOT = "annotations"

# Dictionary för att hålla koll på antal filer per kategori (t.ex. 30, 50, regn, motorväg, osv.)
category_counts = defaultdict(int)

# Gå igenom alla undermappar och räkna .json-filer
for dirpath, dirnames, filenames in os.walk(ANNOTATIONS_ROOT):
    json_files = [f for f in filenames if f.endswith(".json")]
    if json_files:
        # Extrahera kategorin från mappnamnet
        category = os.path.basename(dirpath)

        # Summera antal JSON-filer
        category_counts[category] += len(json_files)

# Skriv ut sammanställningen
print("📊 Antal annoterade bilder per mapp:")
total = 0
for category, count in sorted(category_counts.items()):
    print(f"📁 {category:<30} : {count}")
    total += count

print(f"\n✅ Totalt antal annoterade bilder: {total}")
