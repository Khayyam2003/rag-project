"""
Minimal command-line interface, useful for quick testing and for the demo
if you don't want to run Streamlit.

    python cli.py
"""
from rag_pipeline import RAGPipeline


def main():
    print("RAG Assistant (CLI) — type 'exit' to quit\n")
    pipeline = RAGPipeline()
    if pipeline.store.count() == 0:
        print("[WARN] Your vector store is empty. Run `python ingest.py` first.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = pipeline.ask(question)
        print(f"\nAssistant: {result.answer}\n")
        if result.sources:
            print("Sources retrieved:")
            for s in result.sources:
                loc = s["source"] + (f", page {s['page']}" if s["page"] else "")
                print(f"  - {loc}  (similarity={s['score']:.3f})")
        print()


if __name__ == "__main__":
    main()
