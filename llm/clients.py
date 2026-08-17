import os


class FMClient:
    def generate(self, prompt: str, system_prompt: str) -> tuple[str, dict[str, int]]:
        raise NotImplementedError


class GeminiClient(FMClient):
    def __init__(
        self,
        model_name: str = "gemini-3.1-flash-preview",
        temperature: float = 0.0,
        max_output_tokens: int = 65536,
    ):
        from google import genai

        self.client = genai.Client(
            vertexai=True,
            project=os.getenv("GCP_PROJECT_ID"),
            location=os.getenv("GCP_REGION", "global"),
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(
        self, prompt: str, system_instruction: str
    ) -> tuple[str, dict[str, int]]:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "system_instruction": system_instruction,
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
                "thinking_config": {
                    "include_thoughts": True,
                    "thinking_level": "low",  # Options: minimal, low, medium, high
                },
            },
        )

        response_text = response.text
        if response.text is None:
            response_text = "ERROR"
            print(
                "ERROR!!!: Model returned no text. This is likely due to safety filters. Check the safety settings and model choice."
            )

        meta = response.usage_metadata
        metadata = {
            "input_tokens": meta.prompt_token_count,
            "output_tokens": meta.candidates_token_count,
            "total_tokens": meta.total_token_count,
            "thinking_tokens": getattr(meta, "thoughts_token_count", 0),
        }
        return response_text, metadata


class OpenAICompatibleClient(FMClient):
    def __init__(
        self,
        model_name: str,
        base_url: str,
        env_key: str,
        temperature: float,
        max_output_tokens: int,
    ):
        from openai import OpenAI

        api_key = os.environ.get(env_key)
        if not api_key:
            raise ValueError(f"Set {env_key} environment variable.")
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=600)

    def generate(self, prompt: str, system_prompt: str) -> tuple[str, dict[str, int]]:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )

        usage = response.usage
        metadata = {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
        msg = response.choices[0].message
        return msg.content or getattr(msg, "reasoning", None) or "", metadata


class AnthropicVertexClient(FMClient):
    def __init__(self, model_name: str, temperature: float, max_output_tokens: int):
        from anthropic import AnthropicVertex

        self.client = AnthropicVertex(
            project_id=os.getenv("GCP_PROJECT_ID"),
            region=os.getenv("GCP_REGION", "global"),
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, prompt: str, system: str) -> tuple[str, dict[str, int]]:
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_output_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )

        usage = response.usage
        metadata = {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
        }
        return response.content[0].text, metadata
