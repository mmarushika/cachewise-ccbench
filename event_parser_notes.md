
Classes
- UsageInfo
- TextContent
- ToolUseContent
- ToolResultContent
- ThinkingContent
- UserMessage
- AssistantMessage

- BaseTranscriptEntry
- UserTranscriptEntry
- AssistantTranscriptEntry
- SummaryTranscriptEntry
- SystemTranscriptEntry
- FunctionTranscriptEntry

TranscriptEntry = Union[
    UserTranscriptEntry,
    AssistantTranscriptEntry
    SystemTranscriptEntry
    FunctionTranscriptEntry
]

- LLMCall
