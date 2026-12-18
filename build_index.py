import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("EMB_BASE_URL")
)

def build_index():
    with open("corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    index = []
    total = len(corpus)
    print(f"Отправляем {total} текстов на эмбеддинг по одному...")

    for i, item in enumerate(corpus):
        response = client.embeddings.create(
            input=item["text"],
            model=os.getenv("EMB_DOC_MODEL"),
            encoding_format="float"
        )
        index.append({
            "id": item["id"],
            "text": item["text"],
            "source": item["source"],
            "embedding": response.data[0].embedding
        })
        print(f"  [{i+1}/{total}] {item['id']} — готово")

    with open("index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print("Индекс успешно сохранён в index.json")

if __name__ == "__main__":
    build_index()
 