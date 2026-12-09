from rag_project.retrieval.pipeline import rag_chain

if __name__ == "__main__":
    while True:
        question = input("\n请输入你的问题：\n")
        if question.lower() in ("q","quit","exit"):
            break
        inputs = {"search_question": question, "question": question, "chat_history": []}
        for chunk in rag_chain.stream(inputs):
            print(chunk,end="",flush=True)
        print()
