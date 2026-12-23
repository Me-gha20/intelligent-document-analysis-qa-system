
import pickle
import faiss

from retriever import retrieve_documents


# Load saved document chunks
with open("document_chunks.pkl", "rb") as file:
    data = pickle.load(file)

chunks = data["chunks"]
sources = data["sources"]


# Load FAISS database
index = faiss.read_index("faiss_index.bin")


# Test questions
test_cases = [

    {
        "question": "How does the company protect customer information?",
        "expected_source": "Company_Knowledge.pdf"
    },

    {
        "question": "What is the project completion timeline?",
        "expected_source": "RFP_Document_2.pdf"
    },

    {
        "question": "What is the capital of India?",
        "expected_source": None
    }

]


print("\n========== RAG EVALUATION ==========")

passed = 0
failed = 0


for test in test_cases:

    question = test["question"]
    expected_source = test["expected_source"]

    print("\nQuestion:", question)

    results = retrieve_documents(
        question,
        chunks,
        index,
        sources
    )

    retrieved_sources = [
        result["source"] for result in results
    ]

    if expected_source is None:

        success = len(results) == 0

    else:

        success = expected_source in retrieved_sources

    if success:

        print("Result: PASS")
        passed += 1

    else:

        print("Result: FAIL")
        print("Expected source:", expected_source)
        print("Retrieved sources:", retrieved_sources)
        failed += 1


print("\n========== FINAL RESULTS ==========")
print("Passed:", passed)
print("Failed:", failed)
print("Total:", len(test_cases))
