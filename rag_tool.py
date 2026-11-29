"""Console assistant over the NovaOps employee handbook (Bedrock converse + FAISS tool)."""
from bedrock_client import converse
from tools import handbook, submit_answer
from chunkers.chunker_factory import ChunkType
import json
from pathlib import Path
MAX_ITERATIONS = 5

NOT_SET_UP_MSG = (
    "Error: the data for answering NovaOps employee handbook questions has not been set up yet. "
    "Run `python rag_data_populate.py first`"
)
NOT_FOUND_MSG = "no-content-found"

SYSTEM_PROMPT = f"""You are a retrieval router for the NovaOps employee handbook.
You do NOT answer questions. You only classify them and return a label.

call submit_answer with result set to ONE of these:
  1. content-not-relevant  -> the question is not about NovaOps (chit-chat, general knowledge).
  2. <file-name>.md        -> the single handbook file whose passage answers the question, e.g. benefits-and-perks.md
  3. no-content-found      -> it IS a NovaOps question, but after searching no passage answers it.

Rules:
- For ANY NovaOps question you MUST call the `handbook` tool before calling submit_answer tool. Never decide
  "no-content-found" without searching.
- The tool returns the top {handbook.TOP_K} passages with source file and cosine score. A passage only
  counts if its content actually answers the question, whatever its score.
- If the passages don't answer it, search again with a rephrased query. At most {MAX_ITERATIONS - 1} searches.
- Copy the file name exactly as it appears after "source:" (file name only, no folders).

Examples:
Q: How's the weather today?            -> content-not-relevant
Q: How much is the learning budget?    -> benefits-and-perks.md
Q: What is NovaOps' policy on pets?    -> no-content-found
"""

TOOL_CONFIG = {"tools": [handbook.TOOL_SPEC, submit_answer.TOOL_SPEC]}
# Tool name -> search function; the tool name doubles as the index name under data/
TOOLS = {"handbook": handbook.search}

class ShortCircuit(Exception):
    """Ends the turn with a fixed reply instead of continuing the agent loop."""

def run_tool(name, index_type, tool_input):
    if name not in TOOLS:
        return f"Unknown tool: {name}"
    try:
        results = TOOLS[name](name, tool_input["query"], index_type)
    except handbook.DataNotReadyError:
        raise ShortCircuit(NOT_SET_UP_MSG)
    return handbook.format_results(results)

def answer(history, index_type, question):
    """Run the agent loop for one question; mutates history and returns the reply text."""
    turn_start = len(history)
    history.append({"role": "user", "content": [{"text": question}]})

    try:
        for _ in range(MAX_ITERATIONS):
            response = converse(history, SYSTEM_PROMPT, TOOL_CONFIG, {"any": {}})
            message = response["output"]["message"]
            history.append(message)

            if response["stopReason"] != "tool_use":
                text = " ".join(block.get("text", "") for block in message["content"]).strip()
                raise ShortCircuit(submit_answer.normalize(text))

            tool_results = []
            for block in message["content"]:
                if "toolUse" not in block:
                    continue
                use = block["toolUse"]
                if use["name"] == "submit_answer":
                    raise ShortCircuit(submit_answer.normalize(use["input"].get("result", "")))
                text = run_tool(use["name"],index_type, use["input"])
                tool_results.append({
                    "toolResult": {
                        "toolUseId": use["toolUseId"],
                        "content": [{"text": text or "No passages returned."}]
                    }
                })
            history.append({"role": "user", "content": tool_results})

        raise ShortCircuit(NOT_FOUND_MSG)
    except ShortCircuit as stop:
        reply = str(stop)
    except Exception:
        del history[turn_start:]
        raise

    # Drop the unfinished tool exchange: Converse rejects a toolUse without a matching toolResult 
    del history[turn_start:]
    history.append({"role": "user", "content": [{"text": question}]})
    history.append({"role": "assistant", "content": [{"text": reply}]})
    return reply

def main():
    data = json.loads(Path("rubrics/rubrics.json").read_text(encoding="utf-8"))
    print("NovaOps handbook assistant.")
    for chunk_type in ChunkType:
        answers = []
        for rubric in data:
            history = []
            question = rubric["question"]
            try:
                answer_from_llm = answer(history, chunk_type, question)
                print(f"Assistant: {answer_from_llm}\n")
                answers.append({"actual_answer": answer_from_llm, "answer": rubric["answer"], "question": rubric["question"]})
            except Exception as exc:
                print(f"Assistant: [error] {exc}\n")
        file_path = Path("data") / "answers" / f"{chunk_type}" / "answers.json"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Done processing a chunk type!")

if __name__ == "__main__":
    main()