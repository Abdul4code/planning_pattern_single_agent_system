
import os
import sys

# Add the repository root to sys.path
sys.path.append(os.getcwd())

from planning_architectures.tools.memory_retriever import MemoryRetrieverTool, MemoryType

def populate_memory(persist_dir: str):
    print(f"Populating memory in {persist_dir}...")
    
    # Initialize tool with persistence
    retriever = MemoryRetrieverTool(persist_directory=persist_dir)
    
    # 1. Commonsense Knowledge
    commonsense_data = [
        ("CS001", "When handling floating point numbers, comparing for exact equality is dangerous due to precision issues. Use a tolerance (epsilon) or `math.isclose`."),
        ("CS002", "Recursive functions must always have a base case to prevent infinite recursion."),
        ("CS003", "When modifying a list while iterating over it, use a copy of the list or iterate backwards to avoid skipping elements."),
        ("CS004", "String concatenation in a loop is inefficient (O(n^2)). Use `list.append` and `''.join(list)` instead."),
        ("CS005", "Dictionaries lookups are O(1) on average, while list lookups are O(n). Use sets or dictionaries for membership testing."),
    ]
    
    for doc_id, text in commonsense_data:
        retriever.add_memory(
            memory_type=MemoryType.COMMONSENSE.value,
            doc_id=doc_id,
            text=text
        )

    # 2. Antipatterns
    antipatterns_data = [
        ("AP001", "Don't use mutable default arguments (e.g., `def func(a=[])`). It creates a shared object across calls."),
        ("AP002", "Avoid `except:` without specifying an exception type. It catches everything, including SystemExit and KeyboardInterrupt."),
        ("AP003", "Don't use `eval()` on untrusted input. It poses a severe security risk."),
        ("AP004", "Avoid using `is` for comparing literals or integers (e.g., `x is 5`). Use `==` instead."),
    ]
    
    for doc_id, text in antipatterns_data:
        retriever.add_memory(
            memory_type=MemoryType.ANTIPATTERNS.value,
            doc_id=doc_id,
            text=text
        )

    # 3. Examples (Generic Python Patterns)
    examples_data = [
        ("EX001", "BFS Implementation:\n```python\nfrom collections import deque\ndef bfs(graph, start):\n    visited = {start}\n    queue = deque([start])\n    while queue:\n        vertex = queue.popleft()\n        for neighbor in graph[vertex]:\n            if neighbor not in visited:\n                visited.add(neighbor)\n                queue.append(neighbor)\n```"),
        ("EX002", "DFS Implementation:\n```python\ndef dfs(graph, start, visited=None):\n    if visited is None:\n        visited = set()\n    visited.add(start)\n    for next in graph[start] - visited:\n        dfs(graph, next, visited)\n    return visited\n```"),
        ("EX003", "QuickSort Implementation:\n```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```"),
    ]
    
    for doc_id, text in examples_data:
        retriever.add_memory(
            memory_type=MemoryType.EXAMPLES.value,
            doc_id=doc_id,
            text=text
        )

    print("Memory population complete.")

if __name__ == "__main__":
    persist_dir = os.path.join(os.getcwd(), "chroma_db")
    populate_memory(persist_dir)
