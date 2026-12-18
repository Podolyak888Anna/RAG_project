import json

def create_corpus():
    with open("raw_text.txt", "r", encoding="utf-8") as f:
        blocks = f.read().split("---")

    corpus = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        lines = block.split("\n", 1)
        if len(lines) < 2:
            continue

        source = lines[0].strip()
        text = lines[1].strip()

        corpus.append({
            "id": f"CB{len(corpus)+1:03d}",
            "text": text,
            "source": source
        })

    with open("corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    print(f"Готово! Создано {len(corpus)} фрагментов в corpus.json")

if __name__ == "__main__":
    create_corpus() 