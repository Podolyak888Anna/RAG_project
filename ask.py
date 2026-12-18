import json
import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Клиент для эмбеддингов (вопрос)
emb_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("EMB_BASE_URL")
)

# Клиент для языковой модели
llm_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL")
)

def cosine(a, b):
    # Косинусное сходство: чем ближе к 1, тем похожее смысл
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def main():
    # 1. Загружаем индекс
    with open("index.json", "r", encoding="utf-8") as f:
        index = json.load(f)

    # 2. Спрашиваем пользователя
    question = input("Введите вопрос: ")

    # 3. Получаем вектор вопроса (с encoding_format="float" для Яндекса!)
    q_vec = emb_client.embeddings.create(
        input=question,
        model=os.getenv("EMB_Q_MODEL"),
        encoding_format="float"
    ).data[0].embedding

    # 4. Считаем сходство с каждым фрагментом
    results = []
    for item in index:
        score = cosine(q_vec, item["embedding"])
        results.append((score, item))

    # 5. Сортируем по убыванию и берем 3 лучших
    results.sort(key=lambda x: x[0], reverse=True)
    top3 = results[:3]

    # 6. Выводим найденные фрагменты
    print("\n--- Топ-3 фрагмента ---")
    context = ""
    for score, item in top3:
        print(f"ID: {item['id']} | Оценка: {score:.3f}")
        print(f"Текст: {item['text']}\n")
        context += f"[{item['id']}] {item['text']}\n"

    # 7. Запрос к LLM С контекстом (RAG)
    answer_rag = llm_client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[
            {"role": "system", "content": "Отвечай только по фрагментам и ссылайся на ID."},
            {"role": "user", "content": f"Вопрос: {question}\n\nФрагменты:\n{context}"}
        ]
    ).choices[0].message.content
    print("\n--- ОТВЕТ С RAG ---")
    print(answer_rag)

    # 8. Запрос к LLM БЕЗ контекста (без RAG)
    answer_no_rag = llm_client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[
            {"role": "system", "content": "Отвечай по своим знаниям."},
            {"role": "user", "content": question}
        ]
    ).choices[0].message.content
    print("\n--- ОТВЕТ БЕЗ RAG ---")
    print(answer_no_rag)

if __name__ == "__main__":
    main() 