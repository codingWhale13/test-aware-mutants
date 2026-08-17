"""
Iterative mutant generator.

Runs a multi-turn conversation with the LLM, feeding back concrete execution
results after each attempt so the model can self-correct:

  REJECTED   → show which base-test inputs failed (mutant output vs expected)
  UNDETECTED → tell the model the mutation was too weak, ask for a different approach
  INVALID    → show the error, ask for a syntax fix
  SUCCESS    → stop, record attempt count

Clients that natively support multi-turn (OpenAI-compatible, Anthropic) use their
messages API. GeminiClient is wrapped to convert the shared message format.
"""

import os
import re
import time

from clients import AnthropicVertexClient, GeminiClient, OpenAICompatibleClient
from dotenv import load_dotenv
from prompts import PROMPT_REGISTRY

from helpers import (
    BaseArgumentParser,
    ExperimentLogger,
    get_base_tests_str,
    get_prompt_and_canonical_solution,
    load_dataset,
    resolve_target_ids,
    run_tests,
)
from helpers.mutant_generator_pipeline import determine_status

load_dotenv()

MAX_FEEDBACK_EXAMPLES = 3  # Number of failing test cases to show in feedback


def _gemini_generate_turn(
    client: GeminiClient, messages: list[dict], system: str
) -> tuple[str, dict]:
    """Call Gemini with a full conversation history."""
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
    ]
    response = client.client.models.generate_content(
        model=client.model_name,
        contents=contents,
        config={
            "system_instruction": system,
            "temperature": client.temperature,
            "max_output_tokens": client.max_output_tokens,
            "thinking_config": {"include_thoughts": True, "thinking_level": "low"},
        },
    )
    response_text = response.text or "ERROR"
    meta = response.usage_metadata
    metadata = {
        "input_tokens": meta.prompt_token_count,
        "output_tokens": meta.candidates_token_count,
        "total_tokens": meta.total_token_count,
        "thinking_tokens": getattr(meta, "thoughts_token_count", 0),
    }
    return response_text, metadata


def _openai_generate_turn(
    client: OpenAICompatibleClient, messages: list[dict], system: str
) -> tuple[str, dict]:
    api_messages = [{"role": "system", "content": system}] + messages
    response = client.client.chat.completions.create(
        model=client.model_name,
        messages=api_messages,
        temperature=client.temperature,
        max_tokens=client.max_output_tokens,
    )
    usage = response.usage
    metadata = {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
    msg = response.choices[0].message
    response_text = msg.content or getattr(msg, "reasoning", None) or ""
    return response_text, metadata


def _anthropic_generate_turn(
    client: AnthropicVertexClient, messages: list[dict], system: str
) -> tuple[str, dict]:
    response = client.client.messages.create(
        model=client.model_name,
        max_tokens=client.max_output_tokens,
        temperature=client.temperature,
        system=system,
        messages=messages,
    )
    usage = response.usage
    metadata = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }
    return response.content[0].text, metadata


def generate_turn(client, messages: list[dict], system: str) -> tuple[str, dict]:
    if isinstance(client, GeminiClient):
        return _gemini_generate_turn(client, messages, system)
    elif isinstance(client, OpenAICompatibleClient):
        return _openai_generate_turn(client, messages, system)
    elif isinstance(client, AnthropicVertexClient):
        return _anthropic_generate_turn(client, messages, system)
    raise ValueError(f"Unsupported client type: {type(client)}")


def _build_rejected_feedback(
    base_inputs: list,
    base_outputs_mutant: list,
    base_outputs_true: list,
) -> str:
    failures = []
    for inp, got, expected in zip(base_inputs, base_outputs_mutant, base_outputs_true):
        if got != expected:
            failures.append(
                f"  Input: {inp}\n  Expected: {expected}\n  Got:      {got}"
            )
        if len(failures) >= MAX_FEEDBACK_EXAMPLES:
            break

    lines = [
        "Your mutant was REJECTED: it failed the following base test(s):\n",
        *failures,
        "\nRevise the mutant so it passes ALL base tests while still introducing a subtle bug.",
        "Return the updated code inside <mutant> and </mutant> tags.",
    ]
    return "\n".join(lines)


def _build_undetected_feedback() -> str:
    return (
        "Your mutant was UNDETECTED: it passed all tests (base and oracle), "
        "which means the mutation was functionally equivalent to the original or too trivial to expose.\n\n"
        "Try a qualitatively different mutation strategy. Consider:\n"
        "- A different operator or boundary (e.g. < vs <=, + vs -, wrong index)\n"
        "- A different part of the function than your previous attempt\n"
        "- A structural change (wrong loop bound, swapped arguments, missing negation)\n\n"
        "Return the new mutant inside <mutant> and </mutant> tags."
    )


def _build_invalid_feedback(error: str) -> str:
    return (
        f"Your mutant could not be executed (error: {error}).\n\n"
        "Fix the issue and return a corrected mutant inside <mutant> and </mutant> tags."
    )


def extract_code(response_text: str | None, original_code: str) -> str:
    if not response_text:
        return ""
    match = re.search(r"<mutant>(.*?)</mutant>", response_text, re.DOTALL)
    if not match:
        return ""
    mutant = match.group(1).strip()
    original_imports = [
        line
        for line in original_code.split("\n")
        if line.startswith("import ") or line.startswith("from ")
    ]
    if original_imports and original_imports[0] not in mutant:
        mutant = "\n".join(original_imports) + "\n\n" + mutant
    return mutant


def iterative_generate(
    client,
    prompt_config: dict,
    problem_statement: str,
    canonical_solution: str,
    base_tests_str: str,
    base_inputs: list,
    plus_inputs: list,
    base_outputs_true: list,
    plus_outputs_true: list,
    entry_point: str,
    args,
) -> list[dict]:
    """
    Run up to args.max_attempts turns, stopping early on first SUCCESS.
    Returns a list containing one record (the final/best attempt), with
    extra fields: attempt_count and attempt_history.
    """
    system = prompt_config["system"]
    prompt_kwargs = {
        "problem_statement": problem_statement,
        "canonical_solution": canonical_solution,
    }
    if prompt_config["requires_tests"]:
        prompt_kwargs["base_tests"] = base_tests_str
    initial_user_msg = prompt_config["user"].format(**prompt_kwargs)

    messages: list[dict] = [{"role": "user", "content": initial_user_msg}]

    attempt_history = []
    best_record = None  # track best outcome if we never reach SUCCESS
    STATUS_RANK = {"SUCCESS": 4, "UNDETECTED": 3, "REJECTED": 2, "INVALID": 1}

    total_input_tokens = 0
    total_output_tokens = 0
    total_thinking_tokens = 0

    for attempt in range(1, args.max_attempts + 1):
        response_text, metadata = generate_turn(client, messages, system)

        # Cleanup to avoid TypeError: unsupported operand type(s) for +=: 'int' and 'NoneType'
        for key in [
            "thinking_tokens",
            "input_tokens",
            "output_tokens",
            "avg_output_tokens",
            "elapsed_seconds",
        ]:
            if metadata.get(key, None) is None:
                metadata[key] = 0

        total_input_tokens += metadata.get("input_tokens", 0)
        total_output_tokens += metadata.get("output_tokens", 0)
        total_thinking_tokens += metadata.get("thinking_tokens", 0)

        mutated_code = extract_code(response_text, canonical_solution)

        # Build a temporary record to evaluate
        temp_record = {
            "mutated_code": mutated_code,
            "raw_response": response_text,
        }
        temp_record = determine_status(
            mutant=temp_record,
            base_inputs=base_inputs,
            plus_inputs=plus_inputs,
            base_outputs_true=base_outputs_true,
            plus_outputs_true=plus_outputs_true,
            entry_point=entry_point,
        )
        status = temp_record["status"]

        attempt_history.append(
            {
                "attempt": attempt,
                "status": status,
                "mutated_code": mutated_code,
                "raw_response": response_text,
            }
        )
        print(f"    attempt {attempt}/{args.max_attempts}: {status}")

        # Track best so far
        if (
            best_record is None
            or STATUS_RANK[status] > STATUS_RANK[best_record["status"]]
        ):
            best_record = temp_record

        if status == "SUCCESS":
            break

        if attempt == args.max_attempts:
            break

        # Build feedback and continue conversation
        messages.append({"role": "assistant", "content": response_text})

        if status == "REJECTED":
            base_outputs_mutant = run_tests(
                code=mutated_code, entry_point=entry_point, test_inputs=base_inputs
            )
            if isinstance(base_outputs_mutant, str):
                feedback = _build_invalid_feedback(base_outputs_mutant)
            else:
                feedback = _build_rejected_feedback(
                    base_inputs, base_outputs_mutant, base_outputs_true
                )
        elif status == "UNDETECTED":
            feedback = _build_undetected_feedback()
        else:  # INVALID
            feedback = _build_invalid_feedback(temp_record.get("error_type", "unknown"))

        messages.append({"role": "user", "content": feedback})

    final_record = {
        "prompt_id": args.prompt_id,
        "prompt_mode": prompt_config["mode"],
        "attempt_count": len(attempt_history),
        "max_attempts": args.max_attempts,
        "attempt_history": attempt_history,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "thinking_tokens": total_thinking_tokens,
        **best_record,
    }
    return [final_record]


def get_args():
    return (
        BaseArgumentParser("Iterative test-aware mutant generation pipeline.")
        .add_argument(
            "--provider",
            type=str,
            choices=["gemini", "groq", "openai", "openrouter", "vertex"],
            default="gemini",
        )
        .add_argument("--model", type=str, default="gemini-2.5-flash")
        .add_argument("--temperature", type=float, default=0.7)
        .add_argument("--max-output-tokens", type=int, default=65536)
        .add_argument(
            "--prompt-id",
            type=str,
            choices=list(PROMPT_REGISTRY.keys()),
            default="P1",
        )
        .add_argument(
            "--max-attempts",
            type=int,
            default=3,
            help="Maximum refinement iterations per problem.",
        )
        .parse()
    )


def build_client(args):
    if args.provider == "gemini":
        return GeminiClient(
            model_name=args.model,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
    elif args.provider == "groq":
        return OpenAICompatibleClient(
            model_name=args.model,
            base_url="https://api.groq.com/openai/v1",
            env_key="GROQ_API_KEY",
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
    elif args.provider == "openai":
        return OpenAICompatibleClient(
            model_name=args.model,
            base_url="https://api.openai.com/v1",
            env_key="OPENAI_API_KEY",
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
    elif args.provider == "openrouter":
        return OpenAICompatibleClient(
            model_name=args.model,
            base_url="https://openrouter.ai/api/v1",
            env_key="OPENROUTER_API_KEY",
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
    elif args.provider == "vertex":
        return AnthropicVertexClient(
            model_name=args.model,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )


def main():
    args = get_args()
    args.prompt_template = PROMPT_REGISTRY[args.prompt_id]
    args.author = os.path.basename(os.path.dirname(__file__)) + "_iterative"
    logger = ExperimentLogger(args=args)

    dataset, dataset_name = load_dataset(args.dataset)
    client = build_client(args)
    prompt_config = PROMPT_REGISTRY[args.prompt_id]

    target_ids = resolve_target_ids(args, dataset)
    stats = {
        "INVALID": 0,
        "REJECTED": 0,
        "SUCCESS": 0,
        "UNDETECTED": 0,
        "mutants_generated": 0,
        "problems_attempted": 0,
        "total_attempts": 0,
    }

    for task_id_int in target_ids:
        task_id = f"{dataset_name}/{task_id_int}"
        if task_id not in dataset:
            print(f"[-] Warning: {task_id} not found in dataset.")
            continue

        problem = dataset[task_id]
        print(f"[.] Attempting {task_id=}...")
        stats["problems_attempted"] += 1

        prompt, canonical_solution = get_prompt_and_canonical_solution(
            problem, args.dataset
        )

        base_inputs = problem["base_input"]
        plus_inputs = problem["plus_input"]
        entry_point = problem["entry_point"]

        base_outputs_true = run_tests(
            code=canonical_solution, entry_point=entry_point, test_inputs=base_inputs
        )
        assert isinstance(
            base_outputs_true, list
        ), f"Error running canonical solution on base tests: {base_outputs_true}"
        plus_outputs_true = run_tests(
            code=canonical_solution, entry_point=entry_point, test_inputs=plus_inputs
        )
        assert isinstance(
            plus_outputs_true, list
        ), f"Error running canonical solution on plus tests: {plus_outputs_true}"

        base_tests_str = get_base_tests_str(problem, dataset_name=dataset_name)

        t_start = time.perf_counter()
        mutants = iterative_generate(
            client=client,
            prompt_config=prompt_config,
            problem_statement=prompt,
            canonical_solution=canonical_solution,
            base_tests_str=base_tests_str,
            base_inputs=base_inputs,
            plus_inputs=plus_inputs,
            base_outputs_true=base_outputs_true,
            plus_outputs_true=plus_outputs_true,
            entry_point=entry_point,
            args=args,
        )
        elapsed = time.perf_counter() - t_start

        for mutant in mutants:
            mutant["elapsed_seconds"] = round(elapsed, 3)
            logger.log_single_mutant({"task_id": task_id, **mutant})
            stats[mutant["status"]] += 1
            stats["total_attempts"] += mutant["attempt_count"]

        stats["mutants_generated"] += len(mutants)
        print(
            f"  -> Final status: {mutants[0]['status']} (after {mutants[0]['attempt_count']} attempt(s))"
        )

    print("\n=== FINAL STATS ===")
    print("-" * 20)
    print(f"Attempted problems:   {stats['problems_attempted']}")
    print(f"Generated mutants:    {stats['mutants_generated']}")
    print(f"  -> INVALID:         {stats['INVALID']}")
    print(f"  -> REJECTED:        {stats['REJECTED']}")
    print(f"  -> SUCCESS:         {stats['SUCCESS']}")
    print(f"  -> UNDETECTED:      {stats['UNDETECTED']}")
    if stats["mutants_generated"] > 0:
        avg_attempts = stats["total_attempts"] / stats["mutants_generated"]
        print(f"Avg attempts/problem: {avg_attempts:.2f}")
    print("-" * 20)


if __name__ == "__main__":
    main()
