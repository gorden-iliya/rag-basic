"""Final-answer tool: forces the model to return one of the allowed labels or a handbook file name."""

NOT_FOUND = "no-content-found"
NOT_RELEVANT = "content-not-relevant"

HANDBOOK_FILES = [
    "benefits-and-perks.md",
    "getting-started.md",
    "how-we-work.md",
    "making-a-career.md",
    "managing-work-devices.md",
    "moonlighting.md",
    "our-internal-systems.md",
    "our-rituals.md",
    "severance.md",
    "stateFMLA.md",
    "titles-for-designers.md",
    "titles-for-ops.md",
    "titles-for-programmers.md",
    "titles-for-QA.md",
    "titles-for-support.md",
]

ALLOWED_RESULTS = [NOT_FOUND, NOT_RELEVANT, *HANDBOOK_FILES]

TOOL_SPEC = {
    "toolSpec": {
        "name": "submit_answer",
        "description": (
            "Submit the final result. Call exactly once, when done. Use 'content-not-relevant' for "
            "questions not about NovaOps, 'no-content-found' if no handbook passage answers the "
            "question, otherwise the single source file name of the passage that answers it."
        ),
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "result": {"type": "string", "enum": ALLOWED_RESULTS}
                },
                "required": ["result"]
            }
        }
    }
}


def normalize(result):
    """Guard against the model ignoring the enum: anything unknown becomes no-content-found."""
    return result if result in ALLOWED_RESULTS else NOT_FOUND
