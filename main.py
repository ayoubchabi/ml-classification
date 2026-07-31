Ýimport os
from indexer import InvertedIndex
from search_lab2 import BooleanSearchEngine
from search_lab3 import TFIDFSearchEngine

def run_lab2(docs_path):
    print("--- Running Lab 2 ---")
    # Lab 2: Index WITHOUT stopword removal (for phrase/proximity)
    index_lab2 = InvertedIndex()
    index_lab2.build_index(docs_path, remove_stops=False)
    
    searcher_lab2 = BooleanSearchEngine(index_lab2)
    
    queries = [
        "Scotland",
        "Window",
        "replacing",
        "condemning",
        "income OR taxes",
        "income AND NOT taxes",
        "\"income taxes\"",
        "#10(income, taxes)",
        "\"middle east\" AND peace"
    ]
    
    for i, q in enumerate(queries, 1):
        results = searcher_lab2.process_query(q)
        print(f"q{i}: {q}")
        print(f"Results: {results}")
        print("-" * 20)

def run_lab3(docs_path):
    print("--- Running Lab 3 ---")
    # Lab 3: Index WITH stopword removal
    index_lab3 = InvertedIndex()
    index_lab3.build_index(docs_path, remove_stops=True)
    
    searcher_lab3 = TFIDFSearchEngine(index_lab3)
    
    queries = [
        "income tax reduction",
        "peace in the Middle East",
        "unemployment rate in UK",
        "industry in scotland",
        "the industries of computers",
        "Microsoft Windows",
        "stock market in Japan",
        "the education with computers",
        "health industry",
        "campaigns of political parties"
    ]
    
    results_lines = []
    
    for i, q in enumerate(queries, 1):
        ranked_docs = searcher_lab3.rank_documents(q)
        # Format: qid,docid,score,0,0,0
        for doc_id, score in ranked_docs:
            line = f"{i},{doc_id},{score:.4f},0,0,0"
            results_lines.append(line)
            
    with open("tfidf.results", "w") as f:
        f.write("\n".join(results_lines))
        
    print("Lab 3 results saved to tfidf.results")

def main():
    docs_path = "docs"
    if not os.path.exists(docs_path):
        print("Error: docs/ directory not found. Please run generate_dummy_data.py first.")
        return

    run_lab2(docs_path)
    run_lab3(docs_path)

if __name__ == "__main__":
    main()
Ý2 file:///c:/Users/dell/gg/main.py