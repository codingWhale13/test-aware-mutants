import os
import re
from typing import Any

from clients import AnthropicVertexClient, GeminiClient, OpenAICompatibleClient
from dotenv import load_dotenv
from prompts import PROMPT_REGISTRY

from helpers import BaseArgumentParser, ExperimentLogger, load_dataset, run_pipeline

load_dotenv()


def get_args():
    return (
        BaseArgumentParser("Test-aware/test-blind mutant generation pipeline.")
        .add_argument(
            "--provider",
            type=str,
            choices=["gemini", "groq", "openai", "openrouter", "vertex"],
            default="gemini",
        )
        .add_argument("--model", type=str, default="gemini-2.5-flash")
        .add_argument("--temperature", type=float, default=0.0)
        .add_argument("--max-output-tokens", type=int, default=65536)
        .add_argument(
            "--prompt-id",
            type=str,
            choices=list(PROMPT_REGISTRY.keys()),
            default="PROMPT_A",
        )
        .parse()
    )


def build_prompt(
    prompt_config: dict[str, Any],
    problem_statement: str,
    canonical_solution: str,
    base_tests: str,
) -> str:
    prompt_kwargs = {
        "problem_statement": problem_statement,
        "canonical_solution": canonical_solution,
    }
    if prompt_config["requires_tests"]:
        prompt_kwargs["base_tests"] = base_tests

    return prompt_config["user"].format(**prompt_kwargs)


def extract_code(response_text: str | None, original_code: str) -> str:
    if not response_text:
        return ""
    match = re.search(r"<mutant>(.*?)</mutant>", response_text, re.DOTALL)
    if not match:
        return ""

    mutant = match.group(1).strip()

    # For robustness, force inject original imports if the LLM dropped them
    original_imports = [
        line
        for line in original_code.split("\n")
        if line.startswith("import ") or line.startswith("from ")
    ]

    # If the original had imports, but the mutant doesn't have the first one, staple them on
    if original_imports and original_imports[0] not in mutant:
        mutant = "\n".join(original_imports) + "\n\n" + mutant

    return mutant


def make_mutant_generator_fn(client, prompt_config):
    def mutant_generator_fn(problem_statement, canonical_solution, base_tests, args):
        prompt = build_prompt(
            prompt_config=prompt_config,
            problem_statement=problem_statement,
            canonical_solution=canonical_solution,
            base_tests=base_tests,
        )
        response_text, metadata = client.generate(prompt, prompt_config["system"])
        mutated_code = extract_code(response_text, canonical_solution)

        record = {
            "prompt_id": args.prompt_id,
            "prompt_mode": prompt_config["mode"],
            "raw_response": response_text,
            "mutated_code": mutated_code,
            **metadata,
        }
        return [record]

    return mutant_generator_fn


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
    args.author = os.path.basename(os.path.dirname(__file__))
    logger = ExperimentLogger(args=args)

    dataset, dataset_name = load_dataset(args.dataset)
    client = build_client(args)
    prompt_config = PROMPT_REGISTRY[args.prompt_id]

    run_pipeline(
        args=args,
        logger=logger,
        dataset_name=dataset_name,
        dataset=dataset,
        mutant_generator_fn=make_mutant_generator_fn(client, prompt_config),
    )


if __name__ == "__main__":
    main()
