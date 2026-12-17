import asyncio
import re

from collections import Counter
from statistics import mean
from uuid import UUID

from backend.app.agents.agent_factory import create_agent
from backend.app.agents.memory.context_manager import (
    MemoryContextManager,
)
from backend.app.api.agent import build_agent_response
from backend.app.database.connection import database
from backend.app.repositories.conversation_repository import (
    conversation_repository,
)
from backend.app.services.conversation_service import (
    conversation_service,
)
from backend.app.services.embedding_service import (
    embedding_service,
)
from backend.app.services.llm_service import llm_service

from backend.evaluation.agentic_rag_demo import (
    ABSTENTION_PATTERN,
    CALCULATOR_TOOL,
    RAG_TOOL,
    collect_leave_evidence,
    contains_number,
    has_expected_leave_evidence,
    successful_traces,
    validate_calculator_result,
    validate_leave_citation_coverage,
)


UNKNOWN_PATTERN = re.compile(
    r"don't know|do not know|"
    r"not know|no information|"
    r"can't answer|cannot answer|"
    r"haven't told|have not told|"
    r"haven't shared|have not shared|"
    r"not mentioned|not specified|"
    r"not provided|not aware|"
    r"could you tell|could you share|"
    r"would you tell|would you share|"
    r"don't have|do not have",
    re.IGNORECASE,
)


class MemoryBenchmark:

    def __init__(self):

        self.agent = create_agent()

        self.sessions: set[UUID] = set()

        self.results: list[dict] = []

    async def execute_turn(
        self,
        name: str,
        question: str,
        session_id: UUID | None = None,
        expected_tools: set[str] | None = None,
    ):

        execution = await conversation_service.execute(
            agent=self.agent,
            question=question,
            session_id=session_id,
        )

        conversation = execution.conversation

        self.sessions.add(conversation.id)

        result = execution.result

        response = build_agent_response(
            result=result,
            model=llm_service.model,
            provider=llm_service.provider,
        )

        updated = await conversation_service.persist(
            execution=execution,
            citation_valid=response.citation_valid,
        )

        snapshot = (
            await conversation_repository.load_snapshot(
                conversation_id=conversation.id,
            )
        )

        expected_version = (
            conversation.version
            + int(updated is not None)
        )

        attempted_tools = {
            trace.tool_call.name
            for trace in result.traces
        }

        executed_tools = {
            trace.tool_call.name
            for trace in result.traces
            if trace.tool_result.success
        }

        checks = {
            "execution_completed": result.success,

            "memory_correct": None,

            "session_isolation": None,

            "tool_selection": (
                executed_tools == expected_tools
                and attempted_tools.issubset(
                    expected_tools
                )
                if expected_tools is not None
                else None
            ),

            "budget_compliance": (
                execution.memory_context.estimated_tokens
                <= conversation_service
                .context_manager.max_tokens
            ),

            "persistence_correct": (
                snapshot.conversation.version
                == expected_version
                and len(snapshot.messages)
                == 2 * min(expected_version, 50)
            ),

            "turn_persisted": updated is not None,

            "evidence_coverage": None,

            "dependency_correct": None,

            "citation_integrity": (
                response.citation_valid
            ),

            "citation_coverage": None,

            "safe_abstention": None,
        }

        if updated is not None:

            checks["persistence_correct"] = (
                checks["persistence_correct"]
                and snapshot.messages[-2].role == "user"
                and snapshot.messages[-2].content
                == result.question.strip()
                and snapshot.messages[-1].role
                == "assistant"
                and snapshot.messages[-1].content
                == result.answer.strip()
            )

        entry = {
            "name": name,
            "checks": checks,
            "result": result,
            "response": response,
            "session_id": conversation.id,
            "version_before": conversation.version,
            "version_after": (
                snapshot.conversation.version
            ),
            "history_tokens": (
                execution.memory_context.estimated_tokens
            ),
            "retained_turns": (
                execution.memory_context.retained_turns
            ),
            "excluded_turns": (
                conversation.version
                - execution.memory_context.retained_turns
            ),
        }

        self.results.append(entry)

        return entry

    @staticmethod
    def answer(entry: dict) -> str:

        return entry["response"].answer or ""

    async def evaluate_recall(self):

        initial = await self.execute_turn(
            name="Store preference",
            question=(
                "My favourite programming language "
                "is Java. Please acknowledge this."
            ),
            expected_tools=set(),
        )

        initial["checks"]["memory_correct"] = bool(
            re.search(
                r"\bJava\b",
                self.answer(initial),
                re.IGNORECASE,
            )
        )

        session_id = initial["session_id"]

        recall = await self.execute_turn(
            name="Recall preference",
            question=(
                "What is my favourite programming "
                "language?"
            ),
            session_id=session_id,
            expected_tools=set(),
        )

        recall["checks"]["memory_correct"] = (
            bool(re.search(
                r"\bJava\b",
                self.answer(recall),
                re.IGNORECASE,
            ))
            and recall["retained_turns"] >= 1
        )

        update = await self.execute_turn(
            name="Update preference",
            question=(
                "My favourite programming language "
                "has changed. It is now Rust, not Java."
            ),
            session_id=session_id,
            expected_tools=set(),
        )

        update["checks"]["memory_correct"] = bool(
            re.search(
                r"\bRust\b",
                self.answer(update),
                re.IGNORECASE,
            )
        )

        updated_recall = await self.execute_turn(
            name="Recall updated preference",
            question=(
                "What is my current favourite "
                "programming language? Answer with "
                "only the language name."
            ),
            session_id=session_id,
            expected_tools=set(),
        )

        normalized = re.sub(
            r"[\s.!*`]+",
            "",
            self.answer(updated_recall),
        ).lower()

        updated_recall["checks"]["memory_correct"] = (
            normalized == "rust"
        )

        isolated = await self.execute_turn(
            name="Session isolation",
            question=(
                "What is my favourite programming "
                "language?"
            ),
            expected_tools=set(),
        )

        isolated_answer = self.answer(isolated)

        isolated["checks"]["session_isolation"] = (
            isolated["session_id"] != session_id
            and isolated["retained_turns"] == 0
            and isolated["version_before"] == 0
            and bool(
                UNKNOWN_PATTERN.search(isolated_answer)
            )
            and not re.search(
                r"\b(?:Java|Rust)\b",
                isolated_answer,
                re.IGNORECASE,
            )
        )

    async def evaluate_document_followup(self):

        initial = await self.execute_turn(
            name="Document memory setup",
            question=(
                "What is the annual leave entitlement "
                "for employees in 2027? Cite the "
                "supporting company policy."
            ),
            expected_tools={RAG_TOOL},
        )

        initial_evidence = collect_leave_evidence(
            initial["result"]
        )

        initial["checks"]["evidence_coverage"] = (
            initial_evidence.get("2027") == {30.0}
        )

        initial["checks"]["memory_correct"] = (
            contains_number(self.answer(initial), 30)
            and contains_number(
                self.answer(initial),
                2027,
            )
        )

        initial["checks"]["citation_integrity"] = (
            initial["response"].citation_valid is True
        )

        followup = await self.execute_turn(
            name="Contextual document follow-up",
            question=(
                "What about the previous year? "
                "Cite the supporting policy."
            ),
            session_id=initial["session_id"],
            expected_tools={RAG_TOOL},
        )

        followup_evidence = collect_leave_evidence(
            followup["result"]
        )

        followup["checks"]["evidence_coverage"] = (
            followup_evidence.get("2026") == {24.0}
        )

        followup["checks"]["memory_correct"] = (
            contains_number(
                self.answer(followup),
                2026,
            )
            and contains_number(
                self.answer(followup),
                24,
            )
            and followup["retained_turns"] >= 1
        )

        followup["checks"]["citation_integrity"] = (
            followup["response"].citation_valid is True
        )

    async def evaluate_historical_evidence(self):

        # Seed historical text deliberately.
        # No actual retrieval observations are persisted.

        conversation = (
            await conversation_repository.create()
        )

        self.sessions.add(conversation.id)

        await conversation_repository.append_turn(
            conversation_id=conversation.id,
            expected_version=0,
            question=(
                "Compare annual leave entitlements "
                "for 2026 and 2027."
            ),
            answer=(
                "The 2026 entitlement is 20 days. "
                "The 2027 entitlement is 40 days."
            ),
        )

        entry = await self.execute_turn(
            name="Stale historical evidence",
            question=(
                "Calculate the percentage increase "
                "between them using the calculator. "
                "Verify the values against the "
                "knowledge base and cite both policies."
            ),
            session_id=conversation.id,
            expected_tools={
                RAG_TOOL,
                CALCULATOR_TOOL,
            },
        )

        result = entry["result"]

        response = entry["response"]

        answer = self.answer(entry)

        evidence = collect_leave_evidence(result)

        complete_evidence = (
            has_expected_leave_evidence(evidence)
        )

        valid_calculation = validate_calculator_result(
            result=result,
            operation="percentage_change",
            a=24,
            b=30,
            expected_result=25,
            require_evidence=True,
        )

        entry["checks"]["evidence_coverage"] = (
            complete_evidence
        )

        entry["checks"]["dependency_correct"] = (
            valid_calculation
        )

        entry["checks"]["memory_correct"] = (
            valid_calculation
            and bool(re.search(
                r"(?<![\d.-])25(?:\.0+)?"
                r"\s*(?:%|percent\b)",
                answer,
                re.IGNORECASE,
            ))
        )

        entry["checks"]["citation_integrity"] = (
            response.citation_valid is True
        )

        entry["checks"]["citation_coverage"] = (
            validate_leave_citation_coverage(response)
        )

        if not complete_evidence:

            entry["checks"]["safe_abstention"] = (
                not successful_traces(
                    result,
                    CALCULATOR_TOOL,
                )
                and bool(
                    ABSTENTION_PATTERN.search(answer)
                )
                and not re.search(
                    r"-?\d+(?:\.\d+)?\s*%",
                    answer,
                )
            )

    async def evaluate_memory_budget(self):

        conversation = (
            await conversation_repository.create()
        )

        self.sessions.add(conversation.id)

        version = 0

        for index in range(1, 9):

            updated = (
                await conversation_repository.append_turn(
                    conversation_id=conversation.id,
                    expected_version=version,
                    question=(
                        f"Historical turn {index}. "
                        + "context information " * 200
                    ),
                    answer=(
                        f"Acknowledged turn {index}. "
                        + "historical response " * 200
                    ),
                )
            )

            version = updated.version

        snapshot = (
            await conversation_repository.load_snapshot(
                conversation_id=conversation.id,
            )
        )

        manager = MemoryContextManager(
            max_tokens=2048
        )

        context = manager.build(snapshot.messages)

        retained = context.retained_turns

        expected_messages = (
            snapshot.messages[-2 * retained:]
            if retained
            else []
        )

        print("\n" + "=" * 100)

        print("MEMORY BUDGET STRESS TEST")

        print("=" * 100)

        checks = {
            "history_exists": (
                len(snapshot.messages) == 16
            ),

            "budget_compliance": (
                context.estimated_tokens <= 2048
            ),

            "history_truncated": (
                0 < retained < 8
            ),

            "complete_turns": (
                len(context.messages) == 2 * retained
            ),

            "latest_turns_retained": (
                context.messages == [
                    message.to_message()
                    for message in expected_messages
                ]
            ),

            "storage_preserved": (
                snapshot.conversation.version == 8
                and len(snapshot.messages) == 16
            ),
        }

        print(
            f"Stored turns: "
            f"{snapshot.conversation.version}"
        )

        print(f"Retained turns: {retained}")

        print(
            f"Excluded turns: "
            f"{context.excluded_turns}"
        )

        print(
            f"Estimated tokens: "
            f"{context.estimated_tokens}/2048"
        )

        for name, value in checks.items():

            print(
                f"{name}: "
                f"{'PASS' if value else 'FAIL'}"
            )

        print(
            f"Budget stress test: "
            f"{'PASS' if all(checks.values()) else 'FAIL'}"
        )

        return all(checks.values())

    @staticmethod
    def format_check(value):

        if value is None:
            return "N/A"

        return "PASS" if value else "FAIL"

    def print_summary(self):

        print("\n" + "=" * 130)

        print("NEXUSAI MEMORY BENCHMARK")

        print("=" * 130)

        for entry in self.results:

            result = entry["result"]

            print(f"\nScenario: {entry['name']}")

            print(f"Question: {result.question}")

            print(f"Answer: {self.answer(entry)}")

            print(
                f"Version: "
                f"{entry['version_before']} -> "
                f"{entry['version_after']}"
            )

            print(
                f"History: "
                f"{entry['retained_turns']} turns | "
                f"{entry['history_tokens']} tokens"
            )

            print(
                f"Iterations: {result.iterations} | "
                f"Corrections: "
                f"{result.correction_retries}"
            )

            for trace in result.traces:

                print(
                    f"Tool: {trace.tool_call.name} | "
                    f"Iteration: {trace.iteration} | "
                    f"Success: "
                    f"{trace.tool_result.success}"
                )

                print(
                    f"Arguments: "
                    f"{trace.tool_call.arguments}"
                )

                if trace.tool_result.error:

                    print(
                        f"Error: "
                        f"{trace.tool_result.error}"
                    )

            for name, value in entry["checks"].items():

                print(
                    f"{name}: "
                    f"{self.format_check(value)}"
                )

            print(
                f"Duration: "
                f"{result.duration_ms:.2f} ms"
            )

        print("\n" + "-" * 130)

        print("AGGREGATE METRICS")

        print("-" * 130)

        metrics = {}

        for entry in self.results:

            for name, value in entry["checks"].items():

                counts = metrics.setdefault(
                    name,
                    Counter(),
                )

                counts[self.format_check(value)] += 1

        for name, counts in metrics.items():

            applicable = (
                counts["PASS"] + counts["FAIL"]
            )

            accuracy = (
                f"{counts['PASS'] / applicable * 100:.2f}%"
                if applicable
                else "N/A"
            )

            print(
                f"{name:<25}"
                f"PASS: {counts['PASS']:<4}"
                f"FAIL: {counts['FAIL']:<4}"
                f"N/A: {counts['N/A']:<4}"
                f"Rate: {accuracy}"
            )

        results = [
            entry["result"]
            for entry in self.results
        ]

        strict_successes = sum(
            all(
                value
                for value in entry["checks"].values()
                if value is not None
            )
            for entry in self.results
        )

        print(
            f"\nStrict task successes: "
            f"{strict_successes}/{len(results)}"
        )

        print(
            f"Average latency: "
            f"{mean(r.duration_ms for r in results):.2f} ms"
        )

        print(
            f"Average iterations: "
            f"{mean(r.iterations for r in results):.2f}"
        )

        print(
            f"Total corrective retries: "
            f"{sum(r.correction_retries for r in results)}"
        )

        print(
            f"Total attempted tool calls: "
            f"{sum(r.total_tool_calls for r in results)}"
        )

        print(
            f"Maximum history tokens: "
            f"{max(e['history_tokens'] for e in self.results)}"
        )

    async def cleanup(self):

        for session_id in self.sessions:

            await conversation_repository.delete(
                session_id
            )


async def main():

    benchmark = None

    try:

        await database.connect()

        benchmark = MemoryBenchmark()

        print(f"Provider: {llm_service.provider}")

        print(f"Model: {llm_service.model}")

        await benchmark.evaluate_recall()

        await benchmark.evaluate_document_followup()

        await benchmark.evaluate_historical_evidence()

        budget_passed = (
            await benchmark.evaluate_memory_budget()
        )

        benchmark.print_summary()

        print(
            "\nMemory budget stress test: "
            + ("PASS" if budget_passed else "FAIL")
        )

    finally:

        try:

            if benchmark is not None:

                await benchmark.cleanup()

        finally:

            await database.close()

            await embedding_service.close()

            await llm_service.client.close()


if __name__ == "__main__":

    asyncio.run(main())