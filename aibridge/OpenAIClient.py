import os
import time
from openai import OpenAI

from aibridge.llm import LLM
# Standard-tier prices in USD per 1M tokens, from
# https://developers.openai.com/api/docs/pricing (checked 2026-12-06).
# Batch tier is half of Standard, Fast tier is roughly double, and models with a
# >272K-token prompt bill at higher long-context rates; none of those are listed here.
# Models without a published cached-input rate don't offer prompt caching.
openai_models = {
    # --- GPT-6.2 family ---
    "gpt-6.2-astra": {
        "model_name": "gpt-6.2-astra",
        "cost_structure": {"cost_per_1M_tokens_input": 8.00, "cost_per_1M_tokens_output": 40.00, "cost_per_1M_tokens_cached_input": 0.40},
    },
    "gpt-6.2-sol": {
        "model_name": "gpt-6.2-sol",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.10},
    },

    # --- GPT-6.1 family ---
    "gpt-6.1-sol": {
        "model_name": "gpt-6.1-sol",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.10},
    },
    "gpt-6.1-terra": {
        "model_name": "gpt-6.1-terra",
        "cost_structure": {"cost_per_1M_tokens_input": 1.00, "cost_per_1M_tokens_output": 5.00, "cost_per_1M_tokens_cached_input": 0.05},
    },

    # --- GPT-6 family ---
    "gpt-6-astra": {
        "model_name": "gpt-6-astra",
        "cost_structure": {"cost_per_1M_tokens_input": 10.00, "cost_per_1M_tokens_output": 50.00, "cost_per_1M_tokens_cached_input": 1.00},
    },
    "gpt-6-sol": {
        "model_name": "gpt-6-sol",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.20},
    },
    "gpt-6-luna": {
        "model_name": "gpt-6-luna",
        "cost_structure": {"cost_per_1M_tokens_input": 0.10, "cost_per_1M_tokens_output": 0.50, "cost_per_1M_tokens_cached_input": 0.01},
    },

    # --- GPT-5.6 family ---
    "gpt-5.6-sol": {
        "model_name": "gpt-5.6-sol",
        "cost_structure": {"cost_per_1M_tokens_input": 5.00, "cost_per_1M_tokens_output": 30.00, "cost_per_1M_tokens_cached_input": 0.50},
    },
    "gpt-5.6-terra": {
        "model_name": "gpt-5.6-terra",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 12.00, "cost_per_1M_tokens_cached_input": 0.20},
    },
    "gpt-5.6-luna": {
        "model_name": "gpt-5.6-luna",
        "cost_structure": {"cost_per_1M_tokens_input": 0.20, "cost_per_1M_tokens_output": 1.20, "cost_per_1M_tokens_cached_input": 0.02},
    },

    # --- GPT-5.5 family ---
    "gpt-5.5": {
        "model_name": "gpt-5.5",
        "cost_structure": {"cost_per_1M_tokens_input": 5.00, "cost_per_1M_tokens_output": 30.00, "cost_per_1M_tokens_cached_input": 0.50},
    },
    "gpt-5.5-pro": {
        "model_name": "gpt-5.5-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 30.00, "cost_per_1M_tokens_output": 180.00},
    },

    # --- GPT-5.4 family ---
    "gpt-5.4": {
        "model_name": "gpt-5.4",
        "cost_structure": {"cost_per_1M_tokens_input": 2.50, "cost_per_1M_tokens_output": 15.00, "cost_per_1M_tokens_cached_input": 0.25},
    },
    "gpt-5.4-pro": {
        "model_name": "gpt-5.4-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 30.00, "cost_per_1M_tokens_output": 180.00},
    },
    "gpt-5.4-mini": {
        "model_name": "gpt-5.4-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 0.75, "cost_per_1M_tokens_output": 4.50, "cost_per_1M_tokens_cached_input": 0.075},
    },
    "gpt-5.4-nano": {
        "model_name": "gpt-5.4-nano",
        "cost_structure": {"cost_per_1M_tokens_input": 0.20, "cost_per_1M_tokens_output": 1.25, "cost_per_1M_tokens_cached_input": 0.02},
    },

    # --- GPT-5.2 family ---
    "gpt-5.2": {
        "model_name": "gpt-5.2",
        "cost_structure": {"cost_per_1M_tokens_input": 1.75, "cost_per_1M_tokens_output": 14.00, "cost_per_1M_tokens_cached_input": 0.175},
    },
    "gpt-5.2-pro": {
        "model_name": "gpt-5.2-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 21.00, "cost_per_1M_tokens_output": 168.00},
    },

    # --- GPT-5.1 family ---
    "gpt-5.1": {
        "model_name": "gpt-5.1",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.125},
    },

    # --- GPT-5 family ---
    "gpt-5": {
        "model_name": "gpt-5",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.125},
    },
    "gpt-5-pro": {
        "model_name": "gpt-5-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 15.00, "cost_per_1M_tokens_output": 120.00},
    },
    "gpt-5-mini": {
        "model_name": "gpt-5-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 0.25, "cost_per_1M_tokens_output": 2.00, "cost_per_1M_tokens_cached_input": 0.025},
    },
    "gpt-5-nano": {
        "model_name": "gpt-5-nano",
        "cost_structure": {"cost_per_1M_tokens_input": 0.05, "cost_per_1M_tokens_output": 0.40, "cost_per_1M_tokens_cached_input": 0.005},
    },
    "gpt-5-search-api": {
        "model_name": "gpt-5-search-api",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 0.125},
    },

    # --- Codex ---
    "gpt-5.3-codex": {
        "model_name": "gpt-5.3-codex",
        "cost_structure": {"cost_per_1M_tokens_input": 1.75, "cost_per_1M_tokens_output": 14.00, "cost_per_1M_tokens_cached_input": 0.175},
    },

    # --- ChatGPT ---
    "chat-latest": {
        "model_name": "chat-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 5.00, "cost_per_1M_tokens_output": 30.00, "cost_per_1M_tokens_cached_input": 0.50},
    },

    # --- GPT-4.1 family ---
    "gpt-4.1": {
        "model_name": "gpt-4.1",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 8.00, "cost_per_1M_tokens_cached_input": 0.50},
    },
    "gpt-4.1-mini": {
        "model_name": "gpt-4.1-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 0.40, "cost_per_1M_tokens_output": 1.60, "cost_per_1M_tokens_cached_input": 0.10},
    },

    # --- GPT-4o family ---
    "gpt-4o": {
        "model_name": "gpt-4o",
        "cost_structure": {"cost_per_1M_tokens_input": 2.50, "cost_per_1M_tokens_output": 10.00, "cost_per_1M_tokens_cached_input": 1.25},
    },
    "gpt-4o-mini": {
        "model_name": "gpt-4o-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 0.15, "cost_per_1M_tokens_output": 0.60, "cost_per_1M_tokens_cached_input": 0.075},
    },

    # --- O-series reasoning models ---
    "o3": {
        "model_name": "o3",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 8.00, "cost_per_1M_tokens_cached_input": 0.50},
    },
    "o3-pro": {
        "model_name": "o3-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 20.00, "cost_per_1M_tokens_output": 80.00},
    },

    # --- No longer on OpenAI's pricing page as of 2026-12-06 ---
    # Retired or superseded. Prices are the last ones this catalog recorded and
    # are no longer verifiable; calls against these models may also fail.
    "gpt-5.3-chat-latest": {
        "model_name": "gpt-5.3-chat-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 1.75, "cost_per_1M_tokens_output": 14.00},
    },
    "gpt-5.2-chat-latest": {
        "model_name": "gpt-5.2-chat-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 0.88, "cost_per_1M_tokens_output": 7.00},
    },
    "gpt-5.1-chat-latest": {
        "model_name": "gpt-5.1-chat-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 0.63, "cost_per_1M_tokens_output": 5.00},
    },
    "gpt-5-chat-latest": {
        "model_name": "gpt-5-chat-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00},
    },
    "gpt-5.2-codex": {
        "model_name": "gpt-5.2-codex",
        "cost_structure": {"cost_per_1M_tokens_input": 1.75, "cost_per_1M_tokens_output": 14.00},
    },
    "gpt-5.1-codex-max": {
        "model_name": "gpt-5.1-codex-max",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00},
    },
    "gpt-5.1-codex": {
        "model_name": "gpt-5.1-codex",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00},
    },
    "gpt-5-codex": {
        "model_name": "gpt-5-codex",
        "cost_structure": {"cost_per_1M_tokens_input": 1.25, "cost_per_1M_tokens_output": 10.00},
    },
    "gpt-5.1-codex-mini": {
        "model_name": "gpt-5.1-codex-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 0.25, "cost_per_1M_tokens_output": 2.00},
    },
    "codex-mini-latest": {
        "model_name": "codex-mini-latest",
        "cost_structure": {"cost_per_1M_tokens_input": 0.75, "cost_per_1M_tokens_output": 3.00},
    },
    "gpt-4.1-nano": {
        "model_name": "gpt-4.1-nano",
        "cost_structure": {"cost_per_1M_tokens_input": 0.10, "cost_per_1M_tokens_output": 0.40},
    },
    "gpt-4o-2024-05-13": {
        "model_name": "gpt-4o-2024-05-13",
        "cost_structure": {"cost_per_1M_tokens_input": 5.00, "cost_per_1M_tokens_output": 15.00},
    },
    "o1": {
        "model_name": "o1",
        "cost_structure": {"cost_per_1M_tokens_input": 15.00, "cost_per_1M_tokens_output": 60.00},
    },
    "o1-pro": {
        "model_name": "o1-pro",
        "cost_structure": {"cost_per_1M_tokens_input": 150.00, "cost_per_1M_tokens_output": 600.00},
    },
    "o1-mini": {
        "model_name": "o1-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 1.10, "cost_per_1M_tokens_output": 4.40},
    },
    "o3-mini": {
        "model_name": "o3-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 1.10, "cost_per_1M_tokens_output": 4.40},
    },
    "o4-mini": {
        "model_name": "o4-mini",
        "cost_structure": {"cost_per_1M_tokens_input": 1.10, "cost_per_1M_tokens_output": 4.40},
    },
    "o3-deep-research": {
        "model_name": "o3-deep-research",
        "cost_structure": {"cost_per_1M_tokens_input": 10.00, "cost_per_1M_tokens_output": 40.00},
    },
    "o4-mini-deep-research": {
        "model_name": "o4-mini-deep-research",
        "cost_structure": {"cost_per_1M_tokens_input": 2.00, "cost_per_1M_tokens_output": 8.00},
    },
    "computer-use-preview": {
        "model_name": "computer-use-preview",
        "cost_structure": {"cost_per_1M_tokens_input": 3.00, "cost_per_1M_tokens_output": 12.00},
    },
    "gpt-3.5-turbo": {
        "model_name": "gpt-3.5-turbo",
        "cost_structure": {"cost_per_1M_tokens_input": 0.50, "cost_per_1M_tokens_output": 1.50},
    },
    "gpt-4.5-preview": {
        "model_name": "gpt-4.5-preview",
        "cost_structure": {"cost_per_1M_tokens_input": 75.00, "cost_per_1M_tokens_output": 150.00},
    },
}



class OpenAIClient(LLM):

    def __init__(self, api_key: str, model_name: str, cost_structure: dict = None, openai_args: dict = None,
                 system_prompt: str = "You are a helpful AI assistant.", custom_url: str = None,
                 reasoning_effort: str = None, max_retries: int = 3, wait_time: int = 1):
        """
        Initialize the OpenAIClient with the API key, model name, optional cost structure, and OpenAI API arguments.

        Args:
            api_key (str): OpenAI API key.
            model_name (str): The name of the OpenAI model to use.
            cost_structure (dict, optional): The cost structure of the model.
            openai_args (dict, optional): Additional arguments for the OpenAI API call.
            system_prompt (str, optional): The system prompt to use. Defaults to "You are a helpful AI assistant."
            custom_url (str, optional): Custom URL for the OpenAI API.
            reasoning_effort (str, optional): Reasoning effort level for O-series models.
            max_retries (int, optional): Maximum number of retries for API calls. Defaults to 3.
            wait_time (int, optional): Time to wait between retries in seconds. Defaults to 1.

        Example:
            openai_args = {
                "temperature": 0.7,
                "top_k": 40,
                "top_n": 1
            }
        """
        # Initialize superclass with cost structure
        super().__init__(cost_structure)
        # Store model name and OpenAI API arguments
        self.model_name = model_name
        self.openai_args = openai_args if openai_args else {}
        self.openai_args["model"] = model_name
        # Store system prompt
        self.system_prompt = system_prompt
        # Store retry settings
        self.max_retries = max_retries
        self.wait_time = wait_time
        # Initialize OpenAI client
        os.environ["OPENAI_API_KEY"] = api_key
        # initialize OpenAI client
        if custom_url:
            self.client = OpenAI(base_url=custom_url)
        else:
            self.client = OpenAI()

        # removed reasoning effort validation... we're relying on the OpenAI API to validate it
        
        # # if reasoning effort is given, this must be a model starting with "o"
        # if reasoning_effort and not (model_name.startswith("o") or model_name.startswith("gpt-5")):
        #     raise ValueError("Reasoning effort is only supported for models starting with 'o'")
        # # but specifically, it cannot be given for "o1-mini"
        # if reasoning_effort and model_name == "o1-mini":
        #     raise ValueError("Reasoning effort is not supported for 'o1-mini'")
        # # if reasoning effort is given, validate based on model type
        # if reasoning_effort:
        #     if model_name.startswith("gpt-5"):
        #         # For GPT-5 models, allow "minimal" in addition to standard options
        #         if reasoning_effort not in ["low", "medium", "high", "minimal"]:
        #             raise ValueError("Reasoning effort for GPT-5 models must be 'low', 'medium', 'high', or 'minimal'")
        #     else:
        #         # For O-series models, only allow standard options
        #         if reasoning_effort not in ["low", "medium", "high"]:
        #             raise ValueError("Reasoning effort for O-series models must be 'low', 'medium', or 'high'")
        # # if it is an "o" model EXCEPT "o1-mini", a reasoning effort MUST be given
        # if model_name.startswith("o") and model_name != "o1-mini" and not reasoning_effort:
        #     raise ValueError("Reasoning effort must be given for models starting with 'o', except 'o1-mini'")
        
        # Only used for cost structures that don't state a cached-input rate:
        # 0.1x matches every current GPT-5/5.6/6.x model. Older families differ
        # (GPT-4.1 and o3 are 0.25x, GPT-4o is 0.5x), so entries in openai_models
        # carry their own cost_per_1M_tokens_cached_input.
        self._cached_input_cost_multiplier = 0.1

        if reasoning_effort:
            self.openai_args["reasoning_effort"] = reasoning_effort

    def get_completion(self, prompt):
        """
        Get a completion from the OpenAI API.

        Args:
            prompt (str): The prompt to send to the OpenAI API.

        Returns:
            str: The completion text from the OpenAI API.
        """
        # build messages dict
        # if this is one of the "o1..." models, then we cannot give a system role
        if self.model_name.startswith("o1"):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]

        # Retry loop
        for i in range(self.max_retries):
            try:
                # Run prompt with OpenAI API
                response = self.client.chat.completions.create(
                    messages=messages, **self.openai_args
                )
                # Extract thinking and cached token breakdowns
                usage = response.usage
                reasoning_tokens = 0
                cached_tokens = 0
                details = getattr(usage, 'completion_tokens_details', None)
                if details is not None:
                    reasoning_tokens = getattr(details, 'reasoning_tokens', 0) or 0
                prompt_details = getattr(usage, 'prompt_tokens_details', None)
                if prompt_details is not None:
                    cached_tokens = getattr(prompt_details, 'cached_tokens', 0) or 0
                self.update_token_counters(
                    usage.prompt_tokens, usage.completion_tokens,
                    thinking_tokens=reasoning_tokens,
                    cached_input_tokens=cached_tokens,
                )
                # Extract and return message text
                text = response.choices[0].message.content
                return text

            except Exception as e:
                print("  OpenAI error: " + str(e))
                print("  Retrying...")
                time.sleep(self.wait_time)

        # Raise exception after max retries
        raise Exception("Failed to get response from OpenAI after " + str(self.max_retries) + " retries")

    def identify(self):
        if "reasoning_effort" in self.openai_args:
            return f"{self.__class__.__name__}({self.model_name} || reasoning={self.openai_args['reasoning_effort']})"
        else:
            return f"{self.__class__.__name__}({self.model_name})"